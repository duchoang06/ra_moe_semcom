"""Fast synthetic stand-in for the MoE SemCom model (see SurrogateConfig).

It keeps the parts of the environment the RL must learn from: random token-level routing
under the real price rule (so the FFN workload is random and falls with lambda), and a task
score that rises with SNR, with the compression width k_j and with the FFN compute spent.
It is only for debugging and testing the RL code; paper results must use the moe backend.
"""
from __future__ import annotations

import torch

from ..routing import price_topk
from ..system import DTYPE


class SurrogateBackend:
    def __init__(self, cfg, system, device):
        self.cfg, self.sys, self.dev = cfg, system, device
        sg = cfg.surrogate
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.N_lo = torch.as_tensor([tk.N_range[0] for tk in cfg.tasks], device=device)
        self.N_hi = torch.as_tensor([tk.N_range[1] for tk in cfg.tasks], device=device)
        self.router_bias = t(sg.router_bias)
        self.router_std = sg.router_std
        self.floor, self.top = t(sg.floor), t(sg.top)
        self.drop_j, self.snr50 = t(sg.drop_j), t(sg.snr50_dB)          # [n_tasks, J]
        self.width, self.fid = t(sg.width_dB), t(sg.fid_drop)
        self.h = t(cfg.model.h)
        self.h_tilde = self.h / self.h[-1]
        # continuous score (e.g. img_rec SSIM): s = q + noise; otherwise s ~ Bernoulli(q)
        self.cont = torch.as_tensor(list(sg.continuous) or [False] * len(cfg.tasks), device=device)
        self.cont_noise = sg.cont_noise
        self.emb_pt = torch.as_tensor([tk.emb_macs_per_token for tk in cfg.tasks], dtype=DTYPE, device=device)

    def sample_requests(self, task: torch.Tensor) -> dict:
        lo, hi = self.N_lo[task], self.N_hi[task]
        N = lo + (torch.rand(task.shape, device=self.dev) * (hi - lo + 1)).long().clamp_max(hi - lo)
        N = N.to(DTYPE)
        return {"N": N, "W_emb": self.emb_pt[task] * N, "ref": None}

    @torch.no_grad()
    def run(self, task, req, lam, j, snr_dB):
        M, U = task.shape
        L, E, K = self.sys.L, len(self.h), self.sys.K
        N = req["N"].long()
        n_max = int(N.max())
        logits = self.router_bias + self.router_std * torch.randn(M, U, L, n_max, E, device=self.dev)
        omega = torch.softmax(logits, dim=-1)
        _, z, _ = price_topk(omega, lam.float().unsqueeze(-1).expand(M, U, L, n_max), self.h_tilde, K)
        valid = (torch.arange(n_max, device=self.dev) < N.unsqueeze(-1)).float()      # [M, U, n_max]
        per_token = 2 * self.sys.d * (z * self.h).sum(-1)                             # [M, U, L, n_max]
        ffn = (per_token * valid.unsqueeze(2)).sum(dim=(2, 3)).to(DTYPE)              # [M, U]
        lo, hi = self.sys.ffn_macs_bounds(req["N"])
        frac = ((ffn - lo) / (hi - lo)).clamp(0, 1).float()

        top = self.top[task] - self.drop_j[task, j] - self.fid[task] * (1 - frac)
        fl = self.floor[task]
        q = fl + (top - fl) * torch.sigmoid((snr_dB.float() - self.snr50[task, j]) / self.width[task])
        q = q.clamp(0, 1)
        cont = self.cont[task]
        score = torch.where(cont, (q + self.cont_noise * torch.randn_like(q)).clamp(0, 1), torch.bernoulli(q))
        return score, ffn
