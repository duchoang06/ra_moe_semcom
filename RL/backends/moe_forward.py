"""Forward pieces of the MoE SemCom model with per-sample prices and per-sample SNR.

Shared by the RL environment (backends/moe.py, no grad) and the stage-1 fine-tune (RL/finetune.py,
with grad). They use the weights of the pretrained modules; pretrained/ itself is not modified.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..routing import price_topk


# The pretrained/ code is imported from this repo checkout (next to RL/), so code and RL always match;
# pdir is only where data/ and checkpoints/ live (it may be another checkout of the same repo).
CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "pretrained"))


def import_pretrained(pdir: str):
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    return os.path.abspath(pdir)


def channel_dims_from_state_dict(sd: dict) -> list[int]:
    """Real dims d_j of each channel expert: input width of the decoder expert's first Linear."""
    dims, i = [], 0
    while f"channel_decoder.experts.{i}.0.weight" in sd:
        dims.append(int(sd[f"channel_decoder.experts.{i}.0.weight"].shape[1]))
        i += 1
    return dims


def build_model(pdir: str, checkpoint: str | None, channel_dims: list[int] | None = None, with_embedders=True):
    """Build MoE_SemCom as in pretrained/main.py; the channel widths come from the checkpoint if given."""
    pdir = import_pretrained(pdir)
    from base_models import MoseiEmbedder, TextEmbedder, VisionEmbedder
    from config import ModelConfig, RunConfig
    from semcom_models import MoE_SemCom
    mcfg, rcfg = ModelConfig(), RunConfig()
    sd = None
    if checkpoint is not None:
        ck = checkpoint if os.path.isabs(checkpoint) else os.path.join(pdir, checkpoint)
        side = ck[:-len(".pth")] + ".config.json" if ck.endswith(".pth") else None
        if side and os.path.exists(side):
            # configs saved by pretrained/main.py next to the checkpoint (task list, n_tasks, channel dims, ...)
            import dataclasses, json
            with open(side) as fh:
                saved = json.load(fh)
            known = lambda cls, d: {k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}}
            mcfg, rcfg = ModelConfig(**known(ModelConfig, saved["model"])), RunConfig(**known(RunConfig, saved["run"]))
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        channel_dims = channel_dims or channel_dims_from_state_dict(sd)
    if channel_dims:
        mcfg.channel_router_dims = list(channel_dims)
    ts = set(rcfg.task_selection)
    vis = VisionEmbedder(output_dim=mcfg.d_model, rec_layer=getattr(mcfg, "img_rec_vit_layer", 0)) if with_embedders and {"img_rec", "img_cls", "vqa"} & ts else None
    txt = TextEmbedder(output_dim=mcfg.d_model) if with_embedders and {"txt_rec", "txt_cls", "vqa"} & ts else None
    mos = MoseiEmbedder(output_dim=mcfg.d_model) if with_embedders and "vid_cls" in ts else None
    model = MoE_SemCom(mcfg, rcfg, vis, txt, mos)
    return model, mcfg, rcfg, sd


def channel_macs_per_token(model) -> tuple[list[int], list[int]]:
    """MACs per token of each compression expert C_j and decompression expert D_j (Linear weights)."""
    count = lambda e: sum(m.weight.numel() for m in e.modules() if isinstance(m, nn.Linear))
    return [count(e) for e in model.channel_encoder.experts], [count(e) for e in model.channel_decoder.experts]


def ffn_forward(ffn, x, pad, lam_l, h, h_tilde, d, dense=False):
    """HeteroMoEFFN with cost-penalized top-K routing at per-sample price lam_l [B].

    dense=True runs every expert on every token and weights it by its gate (0 when not selected): the same
    output, more FLOPs, but no data-dependent indexing, which avoids GPU syncs (faster on a shared GPU).
    The FFN MACs are computed from the routing z either way.

    Returns x_out, FFN MACs per sample [B] (valid tokens only), and the Switch load-balancing loss
    computed with the price-free top-K dispatch (as in pretraining).
    """
    B, T, D = x.shape
    hn = ffn.norm(x).reshape(B * T, D)
    probs = F.softmax(ffn.router(hn), dim=-1, dtype=torch.float32)
    _, z, gate = price_topk(probs, lam_l.float().repeat_interleave(T), h_tilde, ffn.topk)
    y = torch.zeros_like(hn)
    for e, expert in enumerate(ffn.experts):
        if dense:
            y = y + gate[:, e:e + 1].to(hn.dtype) * expert(hn)
            continue
        tok = torch.nonzero(z[:, e] > 0).squeeze(-1)
        if tok.numel() == 0:
            continue
        y.index_add_(0, tok, gate[tok, e].unsqueeze(-1).to(hn.dtype) * expert(hn[tok]))
    valid = pad.reshape(-1).float()
    macs = ((z * (2 * d * h)).sum(-1) * valid).view(B, T).sum(-1).double()
    E, K = probs.shape[-1], ffn.topk
    disp0 = F.one_hot(torch.topk(probs, K, dim=-1).indices, E).sum(1).float()
    n_valid = valid.sum().clamp_min(1.0)
    f = (disp0 * valid[:, None]).sum(0) / (n_valid * K)
    P = (probs * valid[:, None]).sum(0) / n_valid
    lb = E * torch.sum(f * P)
    return x + ffn.resid_dropout(y.reshape(B, T, D)), macs, lb


def encode(model, rcfg, t: str, x, pad, mod, lam, h, h_tilde, d, dense=False):
    """Semantic encoder from the embedder output X^(0) (before fusion_ln). lam [B, L].

    Returns features [B, T, D], FFN MACs [B], mean load-balancing loss over layers.
    """
    enc = model.semantic_encoder
    B, T, _ = x.shape
    dev = x.device
    x = enc.fusion_ln(x)
    pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
    task_idx = torch.tensor(rcfg.task_selection.index(t), device=dev)
    x = x + enc.pos_emb(pos) + enc.modality_emb(mod) + enc.task_emb(task_idx).view(1, 1, -1)
    attn_mask = pad[:, None, None, :]
    macs = torch.zeros(B, device=dev, dtype=torch.float64)
    lb = 0.0
    for l, blk in enumerate(enc.blocks):
        x, _, _ = blk.attn(x, pad_mask=pad, attn_mask=attn_mask)
        x, m, lb_l = ffn_forward(blk.ffn, x, pad, lam[:, l], h, h_tilde, d, dense=dense)
        macs = macs + m
        lb = lb + lb_l
    return enc.ln_f(x), macs, lb / len(enc.blocks)


def channel(s, snr_lin):
    """Per-sample AWGN after power normalization: CN(0, 1/gamma) on unit-power complex symbols."""
    B = s.shape[0]
    flat = s.reshape(B, -1)
    odd = flat.shape[1] % 2 == 1
    if odd:
        flat = torch.cat([flat, flat.new_zeros(B, 1)], dim=1)
    c = flat.view(B, -1, 2)
    power = (c ** 2).sum(-1).mean(-1).clamp_min(torch.finfo(c.dtype).eps)
    c = c / power.sqrt().view(B, 1, 1)
    c = c + torch.sqrt(1.0 / (2 * snr_lin)).view(B, 1, 1).to(c.dtype) * torch.randn_like(c)
    y = c.reshape(B, -1)
    if odd:
        y = y[:, :-1]
    return y.reshape(s.shape)


def decode(model, t: str, feats, pad, j: int, snr_lin):
    """Compression expert j -> channel -> decompression expert j -> task head. Returns logits."""
    s = model.channel_encoder.experts[j](feats)
    r = channel(s, snr_lin)
    return model.semantic_decoder(model.channel_decoder.experts[j](r), t, pad_mask=pad)


def embed(model, mcfg, task: str, inp: dict, device):
    """Modality embedders -> X^(0) [B, T, D], pad mask [B, T], modality ids [B, T] (long)."""
    enc = model.semantic_encoder
    mv = lambda z: z.to(device, non_blocking=True) if torch.is_tensor(z) else z
    v, tx, a = inp.get("vision_tokens"), inp.get("text_tokens"), inp.get("audio_tokens")
    B = len(v) if v is not None else len(tx)
    x, pad, mod_masks = enc._embed(mv(v), mv(tx), mv(a), task, B, device)
    mod = torch.zeros(pad.shape, dtype=torch.long, device=device)
    for name, m in mod_masks.items():
        mod[m] = mcfg.active_modalities.index(name)
    return x, pad, mod
