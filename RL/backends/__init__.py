"""Semantic backends: what the environment runs to get the task score and the FFN workload.

A backend has
    sample_requests(task [M, U]) -> {"N": float64 [M, U], "W_emb": float64 [M, U], "ref": handle}
    run(task, req, lam [M, U, L], j [M, U], snr_dB [M, U]) -> (score [M, U] in [0, 1], ffn_macs [M, U])
"""
from __future__ import annotations


def make_backend(cfg, system, device):
    if cfg.run.backend == "surrogate":
        from .surrogate import SurrogateBackend
        return SurrogateBackend(cfg, system, device)
    if cfg.run.backend == "moe":
        from .moe import MoEBackend
        return MoEBackend(cfg, system, device)
    raise ValueError(f"unknown backend {cfg.run.backend}")
