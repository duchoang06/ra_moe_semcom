import torch
import torch.nn as nn
import numpy as np 
import math
from transformers import BertModel, BertTokenizer, ViTImageProcessor, ViTModel, Wav2Vec2Model, Wav2Vec2Processor
from typing import List, Optional, Tuple, Dict
from torch.nn import functional as F
from utils import attn_load_balance, loss_parser
from config import ModelConfig, RunConfig


class TextEmbedder(nn.Module):
    def __init__(self, output_dim=768, bert_model_name='bert-base-uncased', freeze_all=False):
        super().__init__()
        self.bert_model = BertModel.from_pretrained(bert_model_name)
        self.freeze_all = freeze_all

        # for param in self.bert_model.parameters():
        #     param.requires_grad = False

        for name, param in self.bert_model.named_parameters():
            # Unfreeze the last 2 layers and the pooler
            if freeze_all:
                param.requires_grad = False
            elif "encoder.layer.10" in name or "encoder.layer.11" in name or "pooler" in name:
            # if any(f"encoder.layer.{i}." in name for i in range(8, 12)) or "pooler" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.projection = nn.Linear(self.bert_model.config.hidden_size, output_dim)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_all:
            self.bert_model.eval()  # frozen backbone: no dropout
        return self

    def forward(self, text_list, task_name=None):
        device = next(self.parameters()).device
        # with torch.no_grad():
        outputs = self.bert_model(text_list)
        projected = self.projection(outputs.last_hidden_state) 
        return projected

class VisionEmbedder(nn.Module):
    def __init__(self, output_dim=768, vit_model_name="google/vit-base-patch16-224-in21k", freeze_all=False, rec_layer=0):
        super().__init__()
        self.vit_model = ViTModel.from_pretrained(vit_model_name)
        self.freeze_all = freeze_all
        self.rec_layer = rec_layer   # > 0: img_rec uses the output of ViT block rec_layer
        self.processor = ViTImageProcessor.from_pretrained(vit_model_name)

        # for p in self.vit_model.parameters():
        #     p.requires_grad = False

        for name, param in self.vit_model.named_parameters():
            # Unfreeze the last 2 layers and layernorms
            if freeze_all:
                param.requires_grad = False
            elif "encoder.layer.10" in name or "encoder.layer.11" in name or "layernorm" in name:
            # if any(f"encoder.layer.{i}." in name for i in range(8, 12)) or "layernorm" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.projection = nn.Linear(self.vit_model.config.hidden_size, output_dim)
        if rec_layer > 0:
            self.rec_projection = nn.Linear(self.vit_model.config.hidden_size, output_dim)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_all:
            self.vit_model.eval()  # frozen backbone: no dropout
        return self

    def forward(self, images, task_name=None):
        device = next(self.parameters()).device
        if isinstance(images, (list, tuple)):
            encoded = self.processor(images=images, return_tensors="pt")
            pixel_values = encoded["pixel_values"].to(device)
        elif torch.is_tensor(images):
            pixel_values = images.to(device).float()
        else:
            raise TypeError("Images must be list of PIL or Tensor.")

        if self.rec_layer > 0 and task_name == 'img_rec':
            # intermediate features keep the pixel detail that the last layer drops; run blocks 1..rec_layer only
            dtype = self.vit_model.embeddings.patch_embeddings.projection.weight.dtype
            h = self.vit_model.embeddings(pixel_values.to(dtype))
            for blk in self.vit_model.encoder.layer[:self.rec_layer]:
                h = blk(h)
                h = h[0] if isinstance(h, tuple) else h
            return self.rec_projection(h[:, 1:, :])  # removing the CLS token

        # with torch.no_grad():
        outputs = self.vit_model(pixel_values=pixel_values)
        projected = self.projection(outputs.last_hidden_state[:, 1:, :]) # removing the CLS token
        return projected


class FeatureProjector(nn.Module):
    def __init__(self, in_dim: int, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim), # Normalizes raw scales (356.0 F0, -21.0 FACET, 1.0 GloVe)
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        # self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim]
        # T = x.size(1)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return self.proj(x) 

class MoseiEmbedder(nn.Module):
    def __init__(self, output_dim: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.facet_proj = FeatureProjector(in_dim=35, d_model=output_dim, max_len=50, dropout=dropout)     # Visual FACET
        self.covarep_proj = FeatureProjector(in_dim=74, d_model=output_dim, max_len=50, dropout=dropout)  # Acoustic COVAREP
        self.text_proj = FeatureProjector(in_dim=300, d_model=output_dim, max_len=50, dropout=dropout)    # Text GloVe    

    def forward(self, vision_feats, audio_feats, text_feats, order):
        feat_map = {
            'vision': self.facet_proj(vision_feats),
            'audio':  self.covarep_proj(audio_feats),
            'text':   self.text_proj(text_feats)
        }
        seq_emb = torch.cat([feat_map[mod] for mod in order if mod in feat_map], dim=1)
        return seq_emb

# ----------------------------
# Task heads
# ----------------------------
class ImageClassificationHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int, pool_type: str = "attn",  dropout: float = 0.1):
        super().__init__()
        self.pool_type = pool_type

        if pool_type == "attn":
            self.attn_pool = nn.Linear(d_model, 1)

        self.fc = nn.Linear(d_model, num_classes)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, patch_tokens: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        patch_tokens: (B, 196, D)
        returns:      (B, num_classes) -> [64, 10]
        """
        # Collapse sequence dimension [B, 196, D] -> [B, D]
        pooled = patch_tokens.mean(dim=1)

        if self.pool_type == "attn":
            attn_scores = self.attn_pool(patch_tokens).squeeze(-1)  # [B, N_query]
            attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
            pooled = torch.sum(patch_tokens * attn_weights, dim=1)
        else:
            pooled = patch_tokens.mean(dim=1)

        return self.classifier(pooled)

    
class ImageReconstructionHead(nn.Module):
    def __init__(self, d_model: int, img_size: int = 224, patch_size: int = 16, hidden: int = 0):
        super().__init__()
        self.d_model = d_model
        self.img_size = img_size
        self.patch_size = patch_size

        self.num_patches_per_side = img_size // patch_size  # 14 for 224/16
        self.num_patches = self.num_patches_per_side ** 2    # 196
        self.patch_dim = 3 * patch_size * patch_size         # 3*16*16 = 768

        # Map each token (D) → flattened patch pixels (3 * P * P); hidden > 0: 2-layer MLP
        if hidden > 0:
            self.proj = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, self.patch_dim))
        else:
            self.proj = nn.Linear(d_model, self.patch_dim)

    def forward(self, patch_tokens: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        patch_tokens: (B, L, D), where L = num_patches (=196 for 224/16)
        returns:      (B, 3, img_size, img_size)
        """
        B, L, D = patch_tokens.shape
        assert L == self.num_patches, f"Expected {self.num_patches} patch tokens, got {L}"

        # (B, L, D) -> (B, L, patch_dim)
        patches = self.proj(patch_tokens)  # (B, L, 3*P*P)

        # (B, L, 3*P*P) -> (B, L, 3, P, P)
        patches = patches.view(B, L, 3, self.patch_size, self.patch_size)

        # (B, L, 3, P, P) -> (B, H_p, W_p, 3, P, P)
        H_p = W_p = self.num_patches_per_side
        patches = patches.view(B, H_p, W_p, 3, self.patch_size, self.patch_size)

        # rearrange into full image: (B, 3, H_p*P, W_p*P) = (B, 3, img_size, img_size)
        recon = (
            patches
            .permute(0, 3, 1, 4, 2, 5)    # (B, 3, H_p, P, W_p, P)
            .contiguous()
            .view(B, 3, self.img_size, self.img_size)
        )

        return recon
    
class TextClassificationHead(nn.Module):
    """
    CLS-Free Text Classification Head.
    Uses Masked Mean Pooling or Masked Attention Pooling over word tokens.
    """
    def __init__(self, d_model: int, num_classes: int, pool_type: str = "attn", dropout: float = 0.1):
        super().__init__()
        self.pool_type = pool_type
        
        if pool_type == "attn":
            self.attn_pool = nn.Linear(d_model, 1)
            
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, token_features: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        token_features: (B, L, D) -> all word tokens in the sequence
        pad_mask:       (B, L)    -> 1 for valid tokens, 0 for <PAD>
        returns:        (B, num_classes)
        """
        # if self.pool_type == "attn":
        #     attn_scores = self.attn_pool(token_features).squeeze(-1)  # [B, L]
        #     if pad_mask is not None:
        #         attn_scores = attn_scores.masked_fill(pad_mask == 0, -1e4)
            
        #     attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        #     attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        #     pooled = torch.sum(token_features * attn_weights, dim=1)      # [B, D]
        # else:
        #     # Masked Mean Pooling
        #     if pad_mask is not None:
        #         mask = pad_mask.unsqueeze(-1).float()
        #         pooled = (token_features * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        #     else:
        #         pooled = token_features.mean(dim=1)

        if self.pool_type == "attn":
            attn_scores = self.attn_pool(token_features).squeeze(-1)  # [B, N_query]
            attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
            pooled = torch.sum(token_features * attn_weights, dim=1)
        else:
            pooled = token_features.mean(dim=1)

                
        return self.classifier(pooled)
    
class TextReconstructionHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, token_features: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        token_features: (B, L, D) -- all non-CLS tokens
        returns: (B, L, vocab_size)
        """
        return self.proj(token_features)
    
class VQAHead(nn.Module):
    def __init__(self, d_model: int, num_answers: int, pool_type: str = "attn", dropout: float = 0.1):
        super().__init__()
        self.pool_type = pool_type
        self.dropout = dropout
        
        # --- NEW: Attention Pooling Layer ---
        if pool_type == "attn":         
            self.attn_pool = nn.Linear(d_model, 1) 
        
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, num_answers),
        )

    def forward(self, token_features: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Calculate raw importance scores
        # attn_scores = self.attn_pool(token_features) # (B, L, 1)
        
        # # 2. Mask out padding tokens!
        # if pad_mask is not None:
        #     # pad_mask is 1 for valid, 0 for pad.
        #     attn_scores = attn_scores.squeeze(-1) # (B, L)
        #     attn_scores = attn_scores.masked_fill(pad_mask == 0, torch.finfo(attn_scores.dtype).min)
        #     attn_scores = attn_scores.unsqueeze(-1) # (B, L, 1)

            
        # # 3. Softmax and Pool
        # attn_weights = F.softmax(attn_scores, dim=1) 
        # pooled = (token_features * attn_weights).sum(dim=1)  # (B, D)

        if self.pool_type == "attn":
            attn_scores = self.attn_pool(token_features).squeeze(-1)  # [B, N_query]
            attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
            pooled = torch.sum(token_features * attn_weights, dim=1)
        else:
            pooled = token_features.mean(dim=1)
        
        return self.proj(pooled)

class VideoSentimentHead(nn.Module):
    """
    Task head using Masked Attention Pooling over all valid multi-modal tokens.
    """
    def __init__(self, d_model: int, num_classes: int = 2, pool_type: str = "attn", dropout: float = 0.2):
        super().__init__()
        # Dynamic attention scoring across valid multi-modal sequence tokens
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )
        
        # Downstream classification MLP
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

        self.pool_type = pool_type # Options: "attn" or "mean"

    def forward(self, token_features: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        features: [B, T_seq, d_model]
        pad_mask: [B, T_seq] where 1/True is valid, 0/False is padding
        """
        # if pad_mask is None:
        #     # Fallback to [CLS] token if no mask provided
        #     pooled = features[:, 0, :]
        # else:
        #     # 1. Compute token relevance scores: [B, T_seq, 1]
        #     attn_scores = self.attn_pool(features).squeeze(-1)  # [B, T_seq]
            
        #     # 2. Mask padding tokens using -1e4 to avoid NaN underflow
        #     attn_scores = attn_scores.masked_fill(pad_mask == 0, -1e4)
        #     attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [B, T_seq, 1]
        #     attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
            
        #     # 3. Weighted aggregation of valid multi-modal tokens
        #     pooled = torch.sum(features * attn_weights, dim=1)  # [B, d_model]

        if self.pool_type == "attn":
            attn_scores = self.attn_pool(token_features).squeeze(-1)  # [B, N_query]
            attn_weights = F.softmax(attn_scores, dim=-1).unsqueeze(-1)
            pooled = torch.sum(token_features * attn_weights, dim=1)
        else:
            pooled = token_features.mean(dim=1)

        logits = self.classifier(pooled)
        return logits    


# ----------------------------
# Mixture-of-Head Attention (MoH)
# ----------------------------
class MoHAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

        self.hs = cfg.attn_shared_heads
        self.hr = cfg.attn_n_heads - self.hs

        self.Ws = nn.Linear(cfg.d_model, self.hs, bias=False) if self.hs > 0 else None
        self.Wr = nn.Linear(cfg.d_model, self.hr, bias=False) if self.hr > 0 else None
        self.Wh = nn.Linear(cfg.d_model, 2, bias=False) if self.hr > 0 and self.hs > 0 else None

    def forward(
            self, x: torch.Tensor,
            pad_mask: Optional[torch.Tensor] = None,
            modality_ids: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        
        B, T, D = x.shape
        H, Dh = self.cfg.attn_n_heads, self.cfg.attn_head_dim
        _x = x.reshape(B * T, D)

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, H, Dh).transpose(1, 2)
        k = k.view(B, T, H, Dh).transpose(1, 2)
        v = v.view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
            # scores = scores.masked_fill(attn_mask == False, -1e4)

            
        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        
        # Calculate mean attention matrix across all heads to pass to FFN
        avg_attn_matrix = attn.mean(dim=1) # [B, T, T]
        
        attn_drop = self.dropout(attn)
        head_out = torch.matmul(attn_drop, v).transpose(1, 2)

        aux_loss = {}

        # shared head gates
        if self.hs > 1:
            shared_gates = F.softmax(self.Ws(_x), dim=-1).reshape(B, T, self.hs) * self.hs
        elif self.hs == 1:
            # Single shared head always gets weight 1.0
            shared_gates = torch.ones(B, T, self.hs, device=x.device, dtype=x.dtype)
        else:
            shared_gates = None
        
        # routed head gates 
        if self.hr > 0:
            logits = self.Wr(_x)
            gates = F.softmax(logits, dim=-1)

            _, indices = torch.topk(gates, k=self.cfg.attn_topk, dim=-1)
            mask = F.one_hot(indices, num_classes=self.hr).sum(dim=1).float()

            # ---> NEW: Only compute load-balancing loss during training <---
            if self.training and modality_ids is not None:
                flat_pad = pad_mask.reshape(-1) if pad_mask is not None else None
                flat_mod_ids = modality_ids.reshape(-1)
                unique_mods = torch.unique(flat_mod_ids)
                
                total_lb_loss = 0.0
                for mod_id in unique_mods:
                    mod_mask = (flat_mod_ids == mod_id)
                    total_lb_loss = total_lb_loss + attn_load_balance(
                        gates, 
                        mask, 
                        modality_mask=mod_mask, 
                        pad_mask=flat_pad
                    )
                aux_loss['lb'] = total_lb_loss / len(unique_mods)
            else:
                aux_loss['lb'] = torch.tensor(0.0, device=x.device, dtype=x.dtype)

            # Renormalize within selected heads, then scale by topk
            routed_gates = gates * mask
            denom = routed_gates.sum(dim=-1, keepdim=True).clamp(min=torch.finfo(routed_gates.dtype).eps)
            routed_gates = (routed_gates / denom) * self.cfg.attn_topk  # [B*T, hr]
            routed_gates = routed_gates.reshape(B, T, self.hr)

        # --- Two-stage alpha balancing (only when both groups exist) ---
        if self.hr > 0 and self.hs > 0:
            alphas = F.softmax(self.Wh(_x), dim=-1).reshape(B, T, 2) * 2
            shared_gates = shared_gates * alphas[..., 0:1]
            routed_gates = routed_gates * alphas[..., 1:2]
            masked_gates = torch.cat([shared_gates, routed_gates], dim=-1)
        elif self.hr > 0:
            masked_gates = routed_gates
        else:
            masked_gates = shared_gates

        gated = torch.einsum("bte,bted->bted", masked_gates, head_out).reshape(B, T, H * Dh)
        y = self.out(gated)
        
        return y, aux_loss, avg_attn_matrix


# ----------------------------
# Vanilla Multi-Head Self-Attention (pre-norm)
# ----------------------------
class Attention(nn.Module):
    """Pre-norm MHSA sublayer: x + Dropout(Out(MHSA(LayerNorm(x)))).

    Same call signature and return tuple as MoHAttention so it can be swapped in,
    but LayerNorm and the residual are applied here (do not wrap with an extra LN).
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.attn_n_heads
        self.head_dim = cfg.attn_head_dim
        assert self.n_heads * self.head_dim == cfg.d_model, "d_model must equal n_heads * head_dim"

        self.norm = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
            self, x: torch.Tensor,
            pad_mask: Optional[torch.Tensor] = None,      # unused; kept for interface parity
            modality_ids: Optional[torch.Tensor] = None,  # unused; kept for interface parity
            attn_mask: Optional[torch.Tensor] = None,     # broadcastable to [B, H, T, T], 0 = blocked
    ):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, H, Dh).transpose(1, 2)
        k = k.view(B, T, H, Dh).transpose(1, 2)
        v = v.view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        # avg_attn_matrix = attn.mean(dim=1)  # [B, T, T]

        y = torch.matmul(self.attn_dropout(attn), v)          # [B, H, T, Dh]
        y = y.transpose(1, 2).reshape(B, T, D)
        y = self.out(y)

        x = x + self.resid_dropout(y)
        return x, {}, None


# ----------------------------
# FFN Experts & Modality Blocks
# ----------------------------
class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class ModalityBlock(nn.Module):
    def __init__(self, d_model, hidden, dropout, n_experts, topk):
        super().__init__()
        self.topk = topk
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, hidden, dropout) for _ in range(n_experts)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        if x.numel() == 0:
            return x, 0.0
        B, T, D = x.shape
        probs = F.softmax(self.router(x), dim=-1)

        topk_idx = torch.topk(probs, k=self.topk, dim=-1).indices
        # mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, topk_idx, True)
        mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, topk_idx, 1)


        probs_sel = probs * mask.float()
        weights = probs_sel / probs_sel.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        lb_loss = (probs.mean(dim=(0, 1)) * mask.float().mean(dim=(0, 1))).sum() * probs.size(-1)

        y = x.new_zeros(B, T, D)
        for e, expert in enumerate(self.experts):
            token_mask = mask[..., e]  # [B, T] boolean mask for expert e
            if not token_mask.any():
                continue

            if self.training:
                # Dense execution during training for smooth autograd
                y += weights[..., e].unsqueeze(-1) * expert(x)
            else:
                active_x = x[token_mask]  # [N_routed, D]
                active_w = weights[..., e][token_mask].unsqueeze(-1)  # [N_routed, 1]
                y[token_mask] += active_w * expert(active_x)

        return self.dropout(y), lb_loss


class HeteroMoEFFN(nn.Module):
    """Pre-norm mixture of heterogeneous FFN experts: x + Dropout(MoE(LayerNorm(x))).

    Experts differ in hidden size (cfg.hmoe_expert_hiddens). Each token is routed to
    its top-k experts; selected gate probs are renormalized to sum to 1.
    Meant to follow `Attention` (which also applies its own LN + residual).

    Returns:
        x_out:          [B, T, D]
        aux_loss:       {'lb': Switch-style load-balancing loss (pad tokens excluded)}
        router_logits:  [B, T, E] raw router logits
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.hiddens = list(cfg.hmoe_expert_hiddens)
        self.n_experts = len(self.hiddens)
        self.topk = cfg.hmoe_topk
        assert 1 <= self.topk <= self.n_experts, "hmoe_topk must be in [1, n_experts]"

        self.norm = nn.LayerNorm(cfg.d_model)
        self.router = nn.Linear(cfg.d_model, self.n_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(cfg.d_model, h, cfg.dropout) for h in self.hiddens])
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
        # pad_mask: [B, T], 1 = valid token, 0 = padding
        B, T, D = x.shape
        E, K = self.n_experts, self.topk

        h = self.norm(x).reshape(B * T, D)
        router_logits = self.router(h)                              # [N, E]
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)

        topk_probs, topk_idx = torch.topk(probs, k=K, dim=-1)       # [N, K]
        topk_w = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        dispatch = F.one_hot(topk_idx, num_classes=E).sum(dim=1).float()  # [N, E]

        # --- load balancing: E * sum_e f_e * P_e over valid tokens ---
        valid = pad_mask.reshape(-1).float() if pad_mask is not None else probs.new_ones(B * T)
        n_valid = valid.sum().clamp_min(1.0)
        f = (dispatch * valid[:, None]).sum(dim=0) / (n_valid * K)  # fraction of assignments per expert
        P = (probs * valid[:, None]).sum(dim=0) / n_valid           # mean router prob per expert
        lb_loss = E * torch.sum(f * P)

        # --- sparse dispatch: each expert only sees its routed tokens ---
        y = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            tok_idx, slot = torch.nonzero(topk_idx == e, as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            w = topk_w[tok_idx, slot].unsqueeze(-1).to(h.dtype)
            y.index_add_(0, tok_idx, w * expert(h[tok_idx]))

        x = x + self.resid_dropout(y.reshape(B, T, D))
        return x, {'lb': lb_loss}, router_logits.reshape(B, T, E)


class MSoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleDict({
            modality: ModalityBlock(
                cfg.d_model, cfg.msoe_modality_blk_hidden, cfg.dropout, 
                cfg.msoe_n_experts, cfg.msoe_topk
            ) for modality in cfg.active_modalities
        })

    def forward(self, x, modality_masks):
        y = torch.zeros_like(x)
        # aux_loss = {}
        aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        for mod_name, mask in modality_masks.items():
            if mod_name in self.blocks and mask.any():
                idx = torch.nonzero(mask, as_tuple=True)
                if len(idx[0]) == 0: continue
                
                # Extract specific modality tokens
                x_sub = x[idx[0], idx[1]].unsqueeze(1) # [N, 1, D]
                y_sub, l_sub = self.blocks[mod_name](x_sub)
                
                y[idx[0], idx[1]] += y_sub.squeeze(1)
                # aux_loss[mod_name] = l_sub
                aux_loss += l_sub

        return y, {'mod_lb': aux_loss}

class CrossModalExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tau = cfg.crossmodal_threshold  # 0.5 by default
        self.router = nn.Linear(cfg.d_model, 1)  # Outputs P(Collision)

        # Heavyweight Expert
        self.collision_expert = ExpertFFN(cfg.d_model, cfg.mtoe_expert_hidden, cfg.dropout)

    def forward(self, x, a_cross):
        # 1. Independent Routing Probability
        p_collision = torch.sigmoid(self.router(x)).squeeze(-1)  # [B, T]

        # 2. FLOP-Weighted Sparsity Loss (No-Op = 0, Collision = 4 FLOP units)
        l_compute = (p_collision * 4.0).mean()

        # 3. Attention-Guided Alignment Loss
        l_align = F.mse_loss(p_collision, a_cross)

        # 4. Thresholding & Execution
        bool_mask = (p_collision > self.tau)  # [B, T] boolean

        if self.training:
            w = p_collision * bool_mask.float()
            y = self.collision_expert(x) * w.unsqueeze(-1)
        else:
            # INFERENCE / FVCORE MODE: Physical No-Op bypass (0 FLOPs for tokens <= tau!)
            y = torch.zeros_like(x)
            if bool_mask.any():
                active_x = x[bool_mask]  # [N_active, D]
                active_w = p_collision[bool_mask].unsqueeze(-1)  # [N_active, 1]
                y[bool_mask] = self.collision_expert(active_x) * active_w

        return y, {'compute': l_compute, 'align': l_align}

class MoEFFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.msoe = MSoE(cfg)
        self.cross_modal = CrossModalExpert(cfg)
        self.linear_proj = nn.Linear(cfg.d_model * 2, cfg.d_model)

    def forward(self, x, modality_masks, a_cross):
        msoe_out, msoe_loss = self.msoe(x, modality_masks) # single modality experts specific to each modality  
        cm_out, cm_loss = self.cross_modal(x, a_cross) # compute cross modal token complexity
        
        y = self.linear_proj(torch.cat([msoe_out, cm_out], dim=-1))
        return y, {**msoe_loss, **cm_loss}

# ----------------------------
# Transformer Block
# ----------------------------
class HMoESC_Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MoHAttention(cfg)
        self.drop1 = nn.Dropout(cfg.dropout)
        
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = MoEFFN(cfg)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x, pad_mask, modality_masks_dict, attn_mask=None):
        # vision = 0, text = 1, etc.
        B, T, D = x.shape
        mod_ids = torch.full((B, T), -1, device=x.device, dtype=torch.long)
        for i, (mod_name, mask) in enumerate(modality_masks_dict.items()):
            mod_ids[mask] = i

        # 1. Attention
        a, attn_loss, avg_attn_matrix = self.attn(self.ln1(x), pad_mask=pad_mask, modality_ids=mod_ids, attn_mask=attn_mask)
        x = x + self.drop1(a)
        
        # Calculate A_{i -> cross}
        cross_modality_mask = mod_ids.unsqueeze(2) != mod_ids.unsqueeze(1)
        a_cross = (avg_attn_matrix * cross_modality_mask).sum(dim=-1)

        # 2. FFN
        f, ffn_loss = self.ffn(self.ln2(x), modality_masks_dict, a_cross)
        x = x + self.drop2(f)
        
        return x, {'attn': attn_loss, 'ffn': ffn_loss}


class Block(nn.Module):
    """Pre-norm transformer block: vanilla MHSA -> heterogeneous FFN MoE.

    LayerNorm + residual live inside `Attention` and `HeteroMoEFFN`, so none are added here.
    Call: x, aux_loss, router_logits = blk(x, pad_mask, modality_masks_dict, attn_mask=None)
        aux_loss:      {'attn': {}, 'ffn': {'lb': ...}}   (losses only)
        router_logits: [B, T, E] FFN-MoE router logits
    """
    def __init__(self, cfg):
        super().__init__()
        self.attn = Attention(cfg)
        self.ffn = HeteroMoEFFN(cfg)

    def forward(self, x, pad_mask=None, modality_masks_dict=None, attn_mask=None):
        # pad_mask: [B, T], 1 = valid, 0 = pad. modality_masks_dict unused (interface parity).
        # If no attn_mask is given, mask padded keys so no token attends to padding.
        if attn_mask is None and pad_mask is not None:
            attn_mask = pad_mask[:, None, None, :]  # [B, 1, 1, T] -> broadcasts to [B, H, T, T]

        x, attn_loss, avg_attn_matrix = self.attn(x, pad_mask=pad_mask, attn_mask=attn_mask)
        x, ffn_loss, router_logits = self.ffn(x, pad_mask=pad_mask)

        return x, {'attn': attn_loss, 'ffn': ffn_loss}, router_logits

# ----------------------------
# Scalable Master Model
# ----------------------------
class MultiModalMultiTaskMoHMoE(nn.Module):
    def __init__(self,
                cfg: ModelConfig,
                run_cfg: RunConfig,
                vision_embedder: nn.Module,
                text_embedder: nn.Module,
                speech_embedder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.run_cfg = run_cfg
        self.active_tasks = run_cfg.task_selection
        task_output_dims = cfg.task_output_dims 
        
        self.embedders = nn.ModuleDict()

        for modality in self.cfg.active_modalities:
            if modality == 'vision':
                self.embedders[modality] = vision_embedder
            elif modality == 'text':
                self.embedders[modality] = text_embedder
            elif modality == 'speech' and speech_embedder is not None:
                self.embedders[modality] = speech_embedder
            else:
                raise ValueError(f"Unknown or unsupported modality: {modality}")

        self.task_heads = nn.ModuleDict({
            'txt_cls': ImageClassificationHead(cfg.d_model, task_output_dims['txt_cls']),
            'txt_rec': TextReconstructionHead(cfg.d_model, task_output_dims['txt_rec']),
            'img_cls': ImageClassificationHead(cfg.d_model, task_output_dims['img_cls']),
            'img_rec': ImageReconstructionHead(cfg.d_model, cfg.img_size, cfg.patch_size),
            'vqa': VQAHead(cfg.d_model, task_output_dims['vqa'])
        })


        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.task_emb = nn.Embedding(cfg.n_tasks, cfg.d_model)
        self.modality_emb = nn.Embedding(cfg.n_modalities, cfg.d_model)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.fusion_ln = nn.LayerNorm(cfg.d_model)

    def forward(
            self,
            vision_tokens,
            text_tokens,
            speech_tokens,
            task_name: str,
            attn_mask: Optional[torch.Tensor] = None,
        ):
 
        device = next(self.parameters()).device
        B = len(vision_tokens) if vision_tokens is not None else len(text_tokens)

        input_dict = {}
        for modality in self.cfg.active_modalities:
            if modality == 'vision' and vision_tokens is not None:
                input_dict['vision'] = vision_tokens
            elif modality == 'text' and text_tokens is not None:
                input_dict['text'] = text_tokens
            elif modality == 'speech' and speech_tokens is not None:
                input_dict['speech'] = speech_tokens
        
        parts = []
        modality_bounds = {}

        current_len = 0
        for mod_name, raw_data in input_dict.items():
            emb = self.embedders[mod_name](raw_data, task_name=task_name)
            parts.append(emb)
            T_mod = emb.size(1)
            modality_bounds[mod_name] = (current_len, current_len + T_mod)
                
            current_len += T_mod

        total_len = current_len

        # Building required masks based on modality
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
                pad_mask[:, start:end] = text_mask
            else:
                raise ValueError(f"Unknown modality: {mod_name}")

        x = torch.cat(parts, dim=1)
        x = self.fusion_ln(x)
        T = x.size(1)

        pos_emb_tensor = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        modality_ids = torch.zeros((B, T), device=device, dtype=torch.long) # 1 for vision, 0 for text

        for mod_name, mask in modality_masks_dict.items():
            mod_idx = self.cfg.active_modalities.index(mod_name)
            modality_ids[mask] = mod_idx
        
        task_emb_tensor = self.task_emb(
            torch.tensor(self.run_cfg.task_selection.index(task_name), device=device)
        ).view(1, 1, -1).expand(B, T, -1)  

        x = x + self.pos_emb(pos_emb_tensor) + self.modality_emb(modality_ids) + task_emb_tensor

        # 3. Transformer Blocks
        aux_loss_list = []        
        for blk in self.blocks:
            x, aux_blk, _ = blk(x, pad_mask, modality_masks_dict)
            aux_loss_list.append(aux_blk)

        x = self.ln_f(x)
        
        # 4. Task Head Routing
        head = self.task_heads[task_name]
        
        # Determine if task requires pooling (just task token) or full sequence, eg: classification uses task token (x[:, 0, :]), Reconstruction uses data (x[:, 1:, :])
        if "cls" in task_name or 'vqa' in task_name:
            features = x[:, 0, :]
        else:
            features = x[:, 1:, :]
            
        logits = head(features)
        parsed_loss_dict = loss_parser(aux_loss_list, device=device)


        return {"logits": logits, "aux_losses": parsed_loss_dict}

class SharedSNRTaskRouter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        
        self.expert_dims = torch.tensor(cfg.channel_router_dims, dtype=torch.float32) 
        self.num_experts = len(self.expert_dims)    
        self.expert_dims = torch.log(self.expert_dims)
        
        self.snr_proj = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, 64)
        )
        
        self.router_mlp = nn.Sequential(
            nn.Linear(64 + cfg.d_model, 64),
            nn.GELU(),
            nn.Linear(64, self.num_experts)
        )

        self.router_entropy_weight = cfg.router_entropy_weight
        
    def forward(self, snr, task_emb, temperature=1.0, hard=True):
            device = task_emb.device
            self.expert_dims = self.expert_dims.to(device)
            
            # 1. SNR
            snr_tensor = torch.tensor([[snr]], dtype=torch.float32, device=device)
            snr_emb = self.snr_proj(snr_tensor) 

            # 2. Complexity Prior (The "Hint")
            # Shape matches [Batch, 1] assuming task_emb is [Batch, d_model]
            # batch_size = task_emb.shape[0] if task_emb.dim() > 1 else 1
            # prior_tensor = torch.full((batch_size, 1), task_prior, dtype=torch.float32, device=device)
            
            if task_emb.dim() == 1:
                task_emb = task_emb.unsqueeze(0) # Ensure 2D for concatenation

            # 3. Concatenate all three macro-signals
            router_input = torch.cat([snr_emb, task_emb], dim=-1)            
            
            logits = self.router_mlp(router_input)
            if self.training:
                soft_gumbel_probs = F.gumbel_softmax(logits, tau=temperature, hard=False)
                entropy = -torch.sum(soft_gumbel_probs * torch.log(soft_gumbel_probs + 1e-8), dim=-1).mean()
                expected_bw_cost = torch.sum(soft_gumbel_probs * self.expert_dims, dim=-1).mean()
                
                if hard:
                    idx = soft_gumbel_probs.argmax(dim=-1, keepdim=True)
                    y_hard = torch.zeros_like(logits).scatter_(-1, idx, 1.0)
                    route_weights = y_hard - soft_gumbel_probs.detach() + soft_gumbel_probs
                else:
                    route_weights = soft_gumbel_probs
                    
            else:
                idx = logits.argmax(dim=-1)
                route_weights = F.one_hot(idx, num_classes=self.num_experts).float()
                expected_bw_cost = self.expert_dims[idx].mean() 
                entropy = 0.0

            return route_weights, expected_bw_cost - (self.router_entropy_weight * entropy)