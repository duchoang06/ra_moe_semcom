"""Cost-penalized top-K routing (spec §4.1, eq. dual_price_routing)."""
from __future__ import annotations

import torch


def price_topk(omega: torch.Tensor, lam: torch.Tensor, h_tilde: torch.Tensor, K: int):
    """Pick the K experts with the largest omega - lam * h~, ties going to the smaller expert.

    omega:   [..., E] router softmax probabilities (experts sorted small -> large)
    lam:     price, broadcastable to omega[..., 0]
    h_tilde: [E] normalized expert sizes h_{l,e} / h_{l,max}
    Returns
        idx:  [..., K] chosen experts
        z:    [..., E] 0/1 assignment (K ones per token)
        gate: [..., E] gate weights renormalized over the chosen experts (eq. renorm_gate)
    """
    score = omega - lam.unsqueeze(-1) * h_tilde
    # stable descending sort keeps the lower index first among equal scores -> smaller expert wins ties
    idx = torch.sort(score, dim=-1, descending=True, stable=True).indices[..., :K]
    z = torch.zeros_like(omega).scatter_(-1, idx, 1.0)
    w = omega * z
    gate = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return idx, z, gate
