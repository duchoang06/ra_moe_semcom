"""System model of the paper (spec §4, §6.2): workload, energy, delay, energy reserve,
bandwidth floor, admissible experts and admissible power.

All functions work on batched tensors with shape [M, U] (M parallel trajectories, U devices),
or [M, U, J] for per-expert quantities. Physics runs in float64.
"""
from __future__ import annotations

import math

import torch

from .config import Config

DTYPE = torch.float64


def price_range(h: list[float], K: int) -> tuple[float, float]:
    """lambda_l^min, lambda_l^max of eq. (price_range) for one layer with widths h (small->large)."""
    E = len(h)
    ht = [x / h[-1] for x in h]                       # h~_{l,e}, 1-indexed in the paper
    lam_min = -1.0 / (ht[E - K] - ht[E - K - 1])       # -1 / (h~_{E-K+1} - h~_{E-K})
    lam_max = 1.0 / (ht[K] - ht[K - 1])                # 1 / (h~_{K+1} - h~_K)
    return lam_min, lam_max


class SystemModel:
    """Constants and formulas of the system model. One instance per run."""

    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.dev = device
        s, m = cfg.system, cfg.model
        self.U, self.T = s.U, s.T
        self.J = len(m.k)
        self.L = m.L
        self.n_tasks = cfg.n_tasks
        t = lambda x: torch.as_tensor(x, dtype=DTYPE, device=device)

        self.B, self.b_min = s.B, s.b_min
        self.F, self.f_s_min, self.rho_s = s.F, s.f_s_min, s.rho_s
        self.N0 = 10 ** ((s.N0_dBm_Hz - 30) / 10)          # W/Hz
        self.p_min, self.P_BS = s.p_min, s.P_BS

        self.k = t(m.k)                                     # [J]
        self.comp_pt = t(m.comp_macs_per_token)             # [J]
        self.dec_pt = t(m.dec_macs_per_token)               # [J]
        self.h = t(m.h)                                     # [E]
        self.d, self.K = m.d, m.K
        self.E_l = len(m.h)
        lam_min, lam_max = price_range(list(m.h), m.K)
        self.lam_min = t([lam_min] * m.L)                   # [L]
        self.lam_max = t([lam_max] * m.L)

        self.emb_factor = 1.0 if s.include_embedder else 0.0          # W_emb counted or not
        self.sem_pt = t([tk.sem_macs_per_token for tk in cfg.tasks])   # [n_tasks]
        self.head_macs = t([tk.head_macs for tk in cfg.tasks])
        self.L_dl = t([tk.L_dl for tk in cfg.tasks])
        # request bounds (N_max per task and the largest W_emb per task); the backend sets them
        self.set_bounds([tk.N_range[1] for tk in cfg.tasks],
                        [tk.emb_macs_per_token * tk.N_range[1] for tk in cfg.tasks])

    def set_bounds(self, N_max_task, W_emb_max_task) -> None:
        """Largest token count and embedding workload of any request, per task (for e_min)."""
        self.N_max_task = torch.as_tensor(N_max_task, dtype=DTYPE, device=self.dev)
        self.W_emb_max_task = torch.as_tensor(W_emb_max_task, dtype=DTYPE, device=self.dev)
        self.N_max = float(self.N_max_task.max())

    # ----- workload (spec §4.3) -------------------------------------------------
    def W_fixed(self, W_emb: torch.Tensor, N: torch.Tensor) -> torch.Tensor:
        """W_emb + sum_l (4 N d^2 + 2 N^2 d + N d |E_l|): the part fixed by the request metadata."""
        d, L = self.d, self.L
        return self.emb_factor * W_emb + L * (4 * N * d ** 2 + 2 * N ** 2 * d + N * d * self.E_l)

    def ffn_macs_bounds(self, N: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FFN MACs when every token uses the K smallest / K largest experts in every layer."""
        hs = self.h.sort().values
        lo = 2 * self.d * hs[: self.K].sum()
        hi = 2 * self.d * hs[-self.K:].sum()
        return self.L * N * lo, self.L * N * hi

    def W_max(self, W_emb: torch.Tensor, N: torch.Tensor) -> torch.Tensor:
        """W_{u,j}^max [.., J]: every token routed to the K largest experts (eq. workload_upper)."""
        _, ffn_hi = self.ffn_macs_bounds(N)
        return (self.W_fixed(W_emb, N) + ffn_hi).unsqueeze(-1) + N.unsqueeze(-1) * self.comp_pt

    def W_bar_max(self) -> torch.Tensor:
        """bar W_{u,j}^max [J]: an upper bound of W_{u,j}^max over tasks and requests.

        W_max grows with N and W_emb, so evaluating it at each task's largest N and W_emb bounds it.
        """
        return self.W_max(self.W_emb_max_task, self.N_max_task).max(dim=0).values

    def W_BS(self, task: torch.Tensor, N: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return N * self.dec_pt[j] + N * self.sem_pt[task] + self.head_macs[task]

    # ----- energy reserve (spec §6.2) --------------------------------------------
    def e_min(self, emac: torch.Tensor) -> torch.Tensor:
        """e_min_u = min_j (p_min U N_max k_j / B + emac_u * Wbar_j^max). emac = kappa f^2 / rho. [M, U]"""
        tx = self.p_min * self.U * self.N_max * self.k / self.B          # [J]
        enc = emac.unsqueeze(-1) * self.W_bar_max()                      # [M, U, J]
        return (tx + enc).min(dim=-1).values

    def spendable(self, E_rem: torch.Tensor, e_min: torch.Tensor, tau: int) -> torch.Tensor:
        """E_sp[tau] = E_rem[tau] - (T - tau) e_min, tau in 1..T."""
        return E_rem - (self.T - tau) * e_min

    def bandwidth_floor(self, N, E_sp, E_enc_max):
        """b_fl_u = max(b_min, min_{j in C+} p_min N k_j / (E_sp - E_enc_max_j)) (eq. bw_floor).

        Returns b_fl [M, U] and the minimizing expert j_o [M, U].
        """
        slack = E_sp.unsqueeze(-1) - E_enc_max                           # [M, U, J]
        need = self.p_min * N.unsqueeze(-1) * self.k / slack.clamp_min(1e-300)
        need = torch.where(slack > 0, need, torch.full_like(need, math.inf))
        bmin_j, j_o = need.min(dim=-1)
        if torch.isinf(bmin_j).any():
            raise RuntimeError("C+ is empty for some device: the energy reserve assumption is broken")
        return bmin_j.clamp_min(self.b_min), j_o

    def admissible_experts(self, N, b, E_sp, E_enc_max, j_o=None, rtol: float = 1e-9):
        """C_adm mask [M, U, J]: p_min N k_j / b + E_enc_max_j <= E_sp (eq. adm_comp).

        A relative tolerance absorbs float error at b = b_fl; j_o (the floor's expert) is always
        admissible when b >= b_fl, so it is forced in to keep the set non-empty.
        """
        lhs = self.p_min * N.unsqueeze(-1) * self.k / b.unsqueeze(-1) + E_enc_max
        mask = lhs <= E_sp.unsqueeze(-1) * (1 + rtol)
        if j_o is not None:
            mask = mask | torch.nn.functional.one_hot(j_o, self.J).bool()
        assert mask.any(dim=-1).all(), "empty admissible set"
        return mask

    def admissible_power(self, P_max, b, S, E_sp, E_enc_max_j):
        """P_adm = min(P_max, b / S (E_sp - E_enc_max_j)), clamped to >= p_min (float error only)."""
        P = torch.minimum(P_max, b / S * (E_sp - E_enc_max_j))
        return P.clamp_min(self.p_min)

    # ----- channel and delays (spec §4.2, §4.3) ------------------------------------
    def snr(self, p, G, b):
        """gamma_u = p G / (N0 b) (linear)."""
        return p * G / (self.N0 * b)

    def zeta(self, G):
        """Downlink spectral efficiency log2(1 + P_BS G / (N0 B))."""
        return torch.log2(1 + self.P_BS * G / (self.N0 * self.B))

    def outcome(self, *, task, N, j, b, p, f_s, G, W, emac, thr, D_max):
        """Delays and energies of one epoch, given the realized workload W. All [M, U]."""
        S = N * self.k[j]
        D_enc = W / thr
        E_enc = emac * W
        D_tx = S / b
        E_tx = p * S / b
        D_BS = self.W_BS(task, N, j) / (self.rho_s * f_s)
        D_dl = self.L_dl[task] / (b * self.zeta(G))
        r = D_enc + D_tx
        r_max = r.max(dim=-1, keepdim=True).values
        D = torch.maximum(r + D_BS, r_max) + D_dl
        E = E_enc + E_tx
        return {"S": S, "D_enc": D_enc, "E_enc": E_enc, "D_tx": D_tx, "E_tx": E_tx, "D_BS": D_BS,
                "D_dl": D_dl, "D": D, "E": E, "late": (D > D_max)}
