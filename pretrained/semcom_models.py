import torch 
import torch.nn as nn
from config import ModelConfig, RunConfig

from wireless_utils import ComplexWirelessChannel
from base_models import ImageClassificationHead, ImageReconstructionHead, TextClassificationHead, TextReconstructionHead, VQAHead, VideoSentimentHead

from base_models import MoHAttention, ExpertFFN, ModalityBlock, MSoE, CrossModalExpert, MoEFFN, HMoESC_Block, SharedSNRTaskRouter
from base_models import Attention, HeteroMoEFFN, Block

from utils import loss_parser, build_channel_expert

class SimpleChannelEncoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.hidden_dim = self.d_model * 4  # Example hidden dimension
        self.output_dim = self.d_model // 2  # Example output dimension
        
        self.encoder = nn.Sequential(
            nn.Linear(self.d_model, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )

    def forward(self, x):
        return self.encoder(x)
    
class SimpleChannelDecoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.hidden_dim = self.d_model * 4  # Example hidden dimension
        self.input_dim = self.d_model // 2  # Example input dimension
        
        self.decoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.d_model)
        )

    def forward(self, x):
        return self.decoder(x)

class HMoESC_SemanticEncoder(nn.Module):
    def __init__(self, cfg, run_cfg, vision_embedder, text_embedder, audio_embedder):
        super().__init__()
        self.cfg = cfg
        self.run_cfg = run_cfg 
        self.active_tasks = run_cfg.task_selection
        self.task_output_dims = cfg.task_output_dims

        self.embedders = nn.ModuleDict()

        for modality in self.cfg.active_modalities:
            if modality == 'vision':
                self.embedders[modality] = vision_embedder
            elif modality == 'text':
                self.embedders[modality] = text_embedder
            elif modality == 'audio':
                self.embedders[modality] = audio_embedder
            else:
                raise ValueError(f"Unknown or unsupported modality: {modality}")

        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.task_emb = nn.Embedding(cfg.n_tasks, cfg.d_model)
        self.modality_emb = nn.Embedding(cfg.n_modalities, cfg.d_model)

        self.blocks = nn.ModuleList([HMoESC_Block(cfg) for _ in range(cfg.n_layers)])

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.fusion_ln = nn.LayerNorm(cfg.d_model)


    def forward(self, vision_tokens, text_tokens, audio_tokens, task_name, attn_mask=None):
        B = len(vision_tokens) if vision_tokens is not None else len(text_tokens)

        device = next(self.parameters()).device

        if task_name != 'vid_cls':
            input_dict = {}
            for modality in self.cfg.active_modalities:
                if modality == 'vision' and vision_tokens is not None:
                    input_dict['vision'] = vision_tokens
                elif modality == 'text' and text_tokens is not None:
                    input_dict['text'] = text_tokens
                # elif modality == 'audio' and audio_tokens is not None:
                #     input_dict['audio'] = audio_tokens

            parts = []
            modality_bounds = {}

            current_len = 0
            for mod_name, raw_data in input_dict.items():
                emb = self.embedders[mod_name](raw_data, task_name)
                parts.append(emb)
                T_mod = emb.size(1)
                modality_bounds[mod_name] = (current_len, current_len + T_mod)
                    
                current_len += T_mod

            total_len = current_len

            modality_masks_dict = {}
            pad_mask = torch.zeros((B, total_len), device=device) 
            for mod_name, (start, end) in modality_bounds.items():
                mask = torch.zeros((B, total_len), device=device, dtype=torch.bool)
                mask[:, start:end] = True
                modality_masks_dict[mod_name] = mask

                if mod_name == 'vision':
                    pad_mask[:, start:end] = 1
                elif mod_name == 'text':
                    text_mask = (text_tokens != 0).long() 
                    pad_mask[:, start:end] = text_mask # line 114
                else:
                    raise ValueError(f"Unknown modality: {mod_name}")

            x = torch.cat(parts, dim=1)
                
        elif task_name == 'vid_cls':
            mosei_embedder = self.embedders['audio']  # Assuming 'audio' is the key for the MOSEI embedder

            raw_tokens_map = {
                'text': text_tokens,
                'vision': vision_tokens,
                'audio': audio_tokens
            }

            seq_emb = mosei_embedder(
                vision_feats=vision_tokens,
                audio_feats=audio_tokens,
                text_feats=text_tokens,
                order=self.cfg.active_modalities
            )            

            x = seq_emb
            total_len = x.size(1)

            # 3. Build modality bounds and padding masks
            modality_bounds = {}
            pad_mask_list = [] 
            
            curr_pos = 0 
            for mod in self.cfg.active_modalities:
                if mod in raw_tokens_map and raw_tokens_map[mod] is not None:
                    tok = raw_tokens_map[mod]
                    T_mod = tok.size(1)
                    modality_bounds[mod] = (curr_pos, curr_pos + T_mod)
                    
                    # In continuous GloVe/FACET/COVAREP features, all-zero vectors represent padding
                    mod_valid_mask = (tok.abs().sum(dim=-1) > 0).long()
                    pad_mask_list.append(mod_valid_mask)
                    curr_pos += T_mod

            # 4. Construct boolean modality masks dictionary
            modality_masks_dict = {}
            for mod_name, (start, end) in modality_bounds.items():
                mask = torch.zeros((B, total_len), device=device, dtype=torch.bool)
                mask[:, start:end] = True
                modality_masks_dict[mod_name] = mask

            pad_mask = torch.cat(pad_mask_list, dim=1)  # [B, total_len]

        else:
            raise ValueError(f"Unknown task: {task_name}")

 
        x = self.fusion_ln(x)
        T = x.size(1)

        pos_emb_tensor = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        modality_ids = torch.zeros((B, T), device=device, dtype=torch.long) # 1 for text, 0 for vision

        for mod_name, mask in modality_masks_dict.items():
            mod_idx = self.cfg.active_modalities.index(mod_name)
            modality_ids[mask] = mod_idx
        
        task_emb_tensor = self.task_emb(
            torch.tensor(self.run_cfg.task_selection.index(task_name), device=device)
        ).view(1, 1, -1).expand(B, T, -1)  

        x = x + self.pos_emb(pos_emb_tensor) + self.modality_emb(modality_ids) + task_emb_tensor
        # x = x + self.pos_emb(pos_emb_tensor) + self.modality_emb(modality_ids)

        # 3. Transformer Blocks
        attn_mask = (1.0 - pad_mask) * torch.finfo(x.dtype).min
        attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)

        aux_loss_list = []        
        for blk in self.blocks:
            x, aux_blk = blk(x, pad_mask, modality_masks_dict, attn_mask)
            aux_loss_list.append(aux_blk)

        x = self.ln_f(x)
        # features = x

        # if task_name in ['img_cls', 'txt_cls',]: # 'vqa'
        #     features = x[:, 0, :]
        # elif task_name in ['vqa', 'vid_cls']:
        #     features = x     
        # else:
        #     features = x[:, 1:, :]

        return {
            'features': x,
            'sem_encd_loss': aux_loss_list,
            'pad_mask': pad_mask,
        }


class SemanticEncoder(nn.Module):
    """Semantic encoder built from `Block` (vanilla pre-norm MHSA -> heterogeneous FFN MoE).

    Same inputs as HMoESC_SemanticEncoder. Returns:
        'features':      [B, T, D]
        'sem_encd_loss': list (one per block) of {'attn': {}, 'ffn': {'lb': ...}}
        'router_logits': [n_layers, B, T, E] FFN-MoE router logits from every block
        'pad_mask':      [B, T], 1 = valid, 0 = pad
    """
    def __init__(self, cfg, run_cfg, vision_embedder, text_embedder, audio_embedder):
        super().__init__()
        self.cfg = cfg
        self.run_cfg = run_cfg
        self.active_tasks = run_cfg.task_selection
        self.task_output_dims = cfg.task_output_dims

        self.embedders = nn.ModuleDict()
        for modality in self.cfg.active_modalities:
            if modality == 'vision':
                self.embedders[modality] = vision_embedder
            elif modality == 'text':
                self.embedders[modality] = text_embedder
            elif modality == 'audio':
                self.embedders[modality] = audio_embedder
            else:
                raise ValueError(f"Unknown or unsupported modality: {modality}")

        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.task_emb = nn.Embedding(cfg.n_tasks, cfg.d_model)
        self.modality_emb = nn.Embedding(cfg.n_modalities, cfg.d_model)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.fusion_ln = nn.LayerNorm(cfg.d_model)

    def _embed(self, vision_tokens, text_tokens, audio_tokens, task_name, B, device):
        """Embed each modality and concatenate. Returns x [B, T, D], pad_mask [B, T] (1 = valid),
        and {modality: bool mask [B, T]}."""
        if task_name != 'vid_cls':
            input_dict = {}
            for modality in self.cfg.active_modalities:
                if modality == 'vision' and vision_tokens is not None:
                    input_dict['vision'] = vision_tokens
                elif modality == 'text' and text_tokens is not None:
                    input_dict['text'] = text_tokens

            parts, modality_bounds, current_len = [], {}, 0
            for mod_name, raw_data in input_dict.items():
                emb = self.embedders[mod_name](raw_data, task_name)
                parts.append(emb)
                modality_bounds[mod_name] = (current_len, current_len + emb.size(1))
                current_len += emb.size(1)

            x = torch.cat(parts, dim=1)
            total_len = current_len

            modality_masks_dict = {}
            pad_mask = torch.zeros((B, total_len), device=device)
            for mod_name, (start, end) in modality_bounds.items():
                mask = torch.zeros((B, total_len), device=device, dtype=torch.bool)
                mask[:, start:end] = True
                modality_masks_dict[mod_name] = mask

                if mod_name == 'vision':
                    pad_mask[:, start:end] = 1
                elif mod_name == 'text':
                    pad_mask[:, start:end] = (text_tokens != 0).float()
                else:
                    raise ValueError(f"Unknown modality: {mod_name}")

        elif task_name == 'vid_cls':
            raw_tokens_map = {'text': text_tokens, 'vision': vision_tokens, 'audio': audio_tokens}

            x = self.embedders['audio'](  # 'audio' slot holds the MOSEI embedder
                vision_feats=vision_tokens,
                audio_feats=audio_tokens,
                text_feats=text_tokens,
                order=self.cfg.active_modalities,
            )
            total_len = x.size(1)

            modality_bounds, pad_mask_list, curr_pos = {}, [], 0
            for mod in self.cfg.active_modalities:
                tok = raw_tokens_map.get(mod)
                if tok is not None:
                    T_mod = tok.size(1)
                    modality_bounds[mod] = (curr_pos, curr_pos + T_mod)
                    # all-zero feature vectors are padding in GloVe/FACET/COVAREP
                    pad_mask_list.append((tok.abs().sum(dim=-1) > 0).float())
                    curr_pos += T_mod

            modality_masks_dict = {}
            for mod_name, (start, end) in modality_bounds.items():
                mask = torch.zeros((B, total_len), device=device, dtype=torch.bool)
                mask[:, start:end] = True
                modality_masks_dict[mod_name] = mask

            pad_mask = torch.cat(pad_mask_list, dim=1)

        else:
            raise ValueError(f"Unknown task: {task_name}")

        return x, pad_mask, modality_masks_dict

    def forward(self, vision_tokens, text_tokens, audio_tokens, task_name, attn_mask=None):
        B = len(vision_tokens) if vision_tokens is not None else len(text_tokens)
        device = next(self.parameters()).device

        x, pad_mask, modality_masks_dict = self._embed(
            vision_tokens, text_tokens, audio_tokens, task_name, B, device
        )

        x = self.fusion_ln(x)
        T = x.size(1)

        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        modality_ids = torch.zeros((B, T), device=device, dtype=torch.long)
        for mod_name, mask in modality_masks_dict.items():
            modality_ids[mask] = self.cfg.active_modalities.index(mod_name)

        task_idx = torch.tensor(self.run_cfg.task_selection.index(task_name), device=device)
        task_emb = self.task_emb(task_idx).view(1, 1, -1).expand(B, T, -1)

        x = x + self.pos_emb(pos_ids) + self.modality_emb(modality_ids) + task_emb

        # Attention uses a keep-mask (1 = attend, 0 = blocked). With attn_mask=None,
        # Block builds the key-padding mask from pad_mask itself.
        aux_loss_list, router_logits_list = [], []
        for blk in self.blocks:
            x, aux_blk, router_logits = blk(x, pad_mask, modality_masks_dict, attn_mask)
            aux_loss_list.append(aux_blk)
            router_logits_list.append(router_logits)

        x = self.ln_f(x)

        return {
            'features': x,
            'sem_encd_loss': aux_loss_list,
            'router_logits': torch.stack(router_logits_list, dim=0),  # [n_layers, B, T, E]
            'pad_mask': pad_mask,
        }


class ChannelEncoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        self.d_model = cfg.d_model
        
        self.expert_dims = cfg.channel_router_dims 
        
        self.experts = build_channel_expert(
            d_model=cfg.d_model, 
            expert_dims=self.expert_dims, 
            is_decoder=False,
            param_multiply=cfg.channel_para_multiply,
        )
        
    def forward(self, x, route_weights):
        # out = None
        # for i in range(len(self.experts)):
        #     if route_weights[0, i] == 1.0:
        #         out = self.experts[i](x) * route_weights[0, i]
        #         break
        expert_idx = torch.argmax(route_weights, dim=-1)[0].item()
        out = self.experts[expert_idx](x) * route_weights[0, expert_idx]

        return out

    
class ChannelDecoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        self.d_model = cfg.d_model
        
        self.expert_dims = cfg.channel_router_dims
        
        self.experts = build_channel_expert(
            d_model=cfg.d_model, 
            expert_dims=self.expert_dims, 
            is_decoder=True,
            param_multiply=cfg.channel_para_multiply,
        )
        
    def forward(self, x, route_weights):
        # out = None
        # for i in range(len(self.experts)):
        #     if route_weights[0, i] == 1.0:
        #         out = self.experts[i](x) * route_weights[0, i]
        #         break
        expert_idx = torch.argmax(route_weights, dim=-1)[0].item()
        out = self.experts[expert_idx](x) * route_weights[0, expert_idx]
        return out



# #to-do: temporary, including task heads only for tasks
class SimpleSemanticDecoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        
        self.cfg = cfg
        self.run_cfg = run_cfg
        
        self.task_output_dims = cfg.task_output_dims
        head_builders = {
            'img_cls': lambda: ImageClassificationHead(cfg.d_model, self.task_output_dims['img_cls']),
            'img_rec': lambda: ImageReconstructionHead(d_model=cfg.d_model, img_size=cfg.img_size, patch_size=cfg.patch_size,
                                                       hidden=getattr(cfg, 'img_rec_head_hidden', 0)),
            'txt_cls': lambda: TextClassificationHead(cfg.d_model, self.task_output_dims['txt_cls']),
            'txt_rec': lambda: TextReconstructionHead(cfg.d_model, self.task_output_dims['txt_rec']),
            'vqa':     lambda: VQAHead(cfg.d_model, self.task_output_dims['vqa']),
            'vid_cls': lambda: VideoSentimentHead(cfg.d_model, self.task_output_dims['vid_cls']),
        }
        # Only build heads for the tasks being trained (unused heads never get gradients)
        self.task_heads = nn.ModuleDict({t: head_builders[t]() for t in run_cfg.task_selection})

    def forward(self, features, task_name, pad_mask=None):
        # if task_name in self.task_heads:
        #     if task_name in ['vqa']:
        #         return self.task_heads[task_name](features, pad_mask=pad_mask)
        #     else:
        #         return self.task_heads[task_name](features)
        # else:
        #     raise ValueError(f"Task {task_name} not found in task heads.")

        return self.task_heads[task_name](features, pad_mask=pad_mask)


class SemanticDecoder(nn.Module):
    def __init__(self, cfg, run_cfg):
        super().__init__()
        
        self.cfg = cfg
        self.run_cfg = run_cfg
        
        # 1. The Shared Unmasked Decoder (Non-Autoregressive)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=getattr(cfg, 'n_heads_decoder', 8),
            dim_feedforward=cfg.d_model * 4,
            dropout=getattr(cfg, 'dropout', 0.1),
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        
        self.num_layers = getattr(cfg, 'n_layers_decoder', 4)
        self.shared_decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.num_layers)

        self.task_query_lens = cfg.task_query_lens
        self.task_queries = nn.ModuleDict({
            task: nn.Embedding(num_queries, cfg.d_model)
            for task, num_queries in self.task_query_lens.items()
        })
        for emb in self.task_queries.values():
            nn.init.trunc_normal_(emb.weight, std=0.02)

        # 2. Task Heads
        self.task_output_dims = cfg.task_output_dims  

        self.task_heads = nn.ModuleDict({
            'img_cls': ImageClassificationHead(cfg.d_model, self.task_output_dims['img_cls']),
            'img_rec': ImageReconstructionHead(d_model=cfg.d_model, img_size=cfg.img_size, patch_size=cfg.patch_size),
            'txt_cls': TextClassificationHead(cfg.d_model, self.task_output_dims['txt_cls']),
            'txt_rec': TextReconstructionHead(cfg.d_model, self.task_output_dims['txt_rec']),
            'vqa': VQAHead(cfg.d_model, self.task_output_dims['vqa']),
            'vid_cls': VideoSentimentHead(cfg.d_model, self.task_output_dims['vid_cls']),
        })

    def forward(self, features, task_name, pad_mask=None):
        # 1. Handle Padding Mask and Dynamic Alignment
        if pad_mask is not None:
            key_padding_mask = (pad_mask == 0).bool()
            
            seq_len_feat = features.shape[1]
            seq_len_mask = key_padding_mask.shape[1]
            
            if seq_len_mask > seq_len_feat:
                diff = seq_len_mask - seq_len_feat
                key_padding_mask = key_padding_mask[:, diff:]
                
                pad_mask = pad_mask[:, diff:] 
        else:
            key_padding_mask = None
            
        # 2. Shared Semantic Refinement
        memory = features

        batch_size = memory.shape[0]
        tgt = self.task_queries[task_name].weight.unsqueeze(0).expand(batch_size, -1, -1)

        refined_features = self.shared_decoder(
            tgt=tgt,
            memory=memory,
            # tgt_key_padding_mask=key_padding_mask,
            memory_key_padding_mask=key_padding_mask,
        )

        features = refined_features

        # 3. Route to the Specific Task Head
        return self.task_heads[task_name](features, pad_mask=pad_mask)
    

class UniformRandomChannelRouter(nn.Module):
    """Picks one channel encoder/decoder expert pair uniformly at random per forward pass.

    No parameters and no loss. Returns a one-hot [1, E] route vector, the format
    ChannelEncoder / ChannelDecoder expect (they select argmax(route_weights)[0]).
    Pass expert_idx to force a specific width (e.g. to evaluate each width separately).
    """
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = len(cfg.channel_router_dims)

    def forward(self, device, expert_idx=None):
        if expert_idx is None:
            expert_idx = int(torch.randint(self.num_experts, (1,)).item())
        route_weights = torch.zeros(1, self.num_experts, device=device)
        route_weights[0, expert_idx] = 1.0
        return route_weights


class MoE_SemCom(nn.Module):
    def __init__(self, cfg, run_cfg, vision_embedder, text_embedder, mosei_embedder, snr_aware=True):
        super().__init__()
        self.cfg = cfg
        self.run_cfg = run_cfg

        self.semantic_encoder = SemanticEncoder(cfg, run_cfg, vision_embedder, text_embedder, mosei_embedder)
        
        self.channel_encoder = ChannelEncoder(cfg, run_cfg)
        self.channel_decoder = ChannelDecoder(cfg, run_cfg)

        self.channel_router = UniformRandomChannelRouter(cfg)
        
        self.semantic_decoder = SimpleSemanticDecoder(cfg, run_cfg)
        
        self.physical_channel = ComplexWirelessChannel(snr_dB=run_cfg.snr_dB, fading=run_cfg.fading, rician_k=run_cfg.rician_k)

        # self.tx_norm = nn.LayerNorm(cfg.d_model, elementwise_affine=False)

    def forward(self, vision_tokens, text_tokens, audio_tokens, task_name=None, attn_mask=None, channel_router_temp=1.0, snr=15.0, fading='none', rician_k=3.0, channel_expert_idx=None):
        # channel_router_temp is unused (kept so train_step/eval_step call signatures still work).
        # channel_expert_idx: force a channel width index; None -> uniform random pick.
        device = next(self.parameters()).device

        aux_loss_dict = {}

        # 1. Semantic Encoding (vanilla MHSA + heterogeneous FFN MoE)
        # attn_mask: optional keep-mask (1 = attend, 0 = blocked); None -> built from pad_mask in Block
        semantic_out = self.semantic_encoder(vision_tokens, text_tokens, audio_tokens, task_name=task_name, attn_mask=attn_mask)

        semantic_encoded = semantic_out['features']
        aux_loss_dict['semantic_encoder'] = semantic_out['sem_encd_loss']
        pad_mask = semantic_out['pad_mask']

        # 2. Uniform random channel encoder/decoder pair (no learned router, no loss)
        route_weights = self.channel_router(device, expert_idx=channel_expert_idx)

        # 3. Variable-dimension channel encoding
        channel_encoded = self.channel_encoder(semantic_encoded, route_weights)

        # 4. Analog transmission
        rx_signal = self.physical_channel(
            channel_encoded,
            snr=snr,
            fading=fading,
            rician_k=rician_k,
        )['rcvd_signal']

        # 5. Channel + semantic decoding
        channel_decoded = self.channel_decoder(rx_signal, route_weights)
        semantic_decoded = self.semantic_decoder(channel_decoded, task_name, pad_mask=pad_mask)

        # single-level dict
        parsed_loss = loss_parser(aux_loss_dict, device=device)

        B = rx_signal.shape[0]
        total_real = channel_encoded.numel() // B

        symbol_counts = {
            "seq_len": channel_encoded.shape[1],
            "channel_dim": channel_encoded.shape[-1],
            "total_real_symbols": total_real,
            "total_complex_symbols": total_real // 2,
        }

        return {
            "logits": semantic_decoded,
            "aux_losses": parsed_loss,
            "router_logits": semantic_out['router_logits'],  # [n_layers, B, T, E], semantic-encoder FFN MoE
            'symbol_counts': symbol_counts,
        }


# --- previous advanced semcom models
class MoAMoH_SemCom(nn.Module):
    def __init__(self, cfg, run_cfg, vision_embedder, text_embedder, mosei_embedder, snr_aware=True):
        super().__init__()
        self.cfg = cfg
        self.run_cfg = run_cfg

        self.semantic_encoder = HMoESC_SemanticEncoder(cfg, run_cfg, vision_embedder, text_embedder, mosei_embedder)
        
        self.channel_encoder = ChannelEncoder(cfg, run_cfg)
        self.channel_decoder = ChannelDecoder(cfg, run_cfg)

        # self.channel_encoder = SimpleChannelEncoder(cfg, run_cfg)
        # self.channel_decoder = SimpleChannelDecoder(cfg, run_cfg)

        self.channel_router = SharedSNRTaskRouter(cfg)
        
        self.semantic_decoder = SimpleSemanticDecoder(cfg, run_cfg)
        self.physical_channel = ComplexWirelessChannel(snr_dB=run_cfg.snr_dB, fading=run_cfg.fading, rician_k=run_cfg.rician_k)

        # self.tx_norm = nn.LayerNorm(cfg.d_model, elementwise_affine=False)

    def forward(self, vision_tokens, text_tokens, audio_tokens, task_name=None, attn_mask=None, channel_router_temp=1.0, snr=15.0, fading='none', rician_k=3.0):
        device = next(self.parameters()).device

        aux_loss_dict = {}

        # 1. Semantic Encoding
        semantic_out = self.semantic_encoder(vision_tokens, text_tokens, audio_tokens, task_name=task_name)
        # semantic_encoded = self.tx_norm(semantic_out['features'])

        semantic_encoded = semantic_out['features']
        aux_loss_dict['semantic_encoder'] = semantic_out['sem_encd_loss']
        pad_mask = semantic_out['pad_mask']

        task_idx = self.run_cfg.task_selection.index(task_name)
        task_emb = self.semantic_encoder.task_emb(torch.tensor([task_idx], device=device))

        route_weights, expected_bw_cost = self.channel_router(
            snr=snr, 
            task_emb=task_emb, 
            temperature=channel_router_temp,
        )
        aux_loss_dict['channel_encoder'] = {'router_lb': expected_bw_cost}

        # 2. Variable-Dimension Channel Encoding (Adaptive SNR-Task Router)
        channel_encoded = self.channel_encoder(semantic_encoded, route_weights)
        
        # 3. Analog Transmission
        rx_signal = self.physical_channel(
            channel_encoded, 
            snr=snr, 
            fading=fading, 
            rician_k=rician_k,
        )['rcvd_signal'] 


        channel_decoded = self.channel_decoder(rx_signal, route_weights)

        semantic_decoded = self.semantic_decoder(channel_decoded, task_name, pad_mask=pad_mask)

        # this step should return single-level dict 
        parsed_loss = loss_parser(aux_loss_dict, device=device)

        B = rx_signal.shape[0]
        total_real = channel_encoded.numel() // B

        symbol_counts = {
            "seq_len": channel_encoded.shape[1],           
            "channel_dim": channel_encoded.shape[-1],       
            "total_real_symbols": total_real,               
            "total_complex_symbols": total_real // 2,    
        }

        return {
            "logits": semantic_decoded,
            "aux_losses": parsed_loss,
            # "x_complex": x_complex,
            # "y_noisy": y_noisy,
            'symbol_counts': symbol_counts,
        }