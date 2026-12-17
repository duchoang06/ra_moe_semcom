"""Vectorized environment: M trajectories of T epochs run in lock-step (spec §4, §6.1, §6.5).

Plain PyTorch, no gymnasium (CLAUDE.md). One call to step() runs epoch tau of all M
trajectories, so the semantic backend sees one large batch per epoch.
"""
from __future__ import annotations


import torch

from .config import Config
from .system import DTYPE, SystemModel


class SemComEnv:
    def __init__(self, cfg: Config, system: SystemModel, backend, device: torch.device):
        self.cfg, self.sys, self.backend, self.dev = cfg, system, backend, device
        self.U, self.T, self.J = system.U, system.T, system.J
        self.n_tasks = cfg.n_tasks
        self.task_probs = torch.tensor([t.prob for t in cfg.tasks], device=device)
        self.Q_min = torch.tensor([t.Q_min for t in cfg.tasks], dtype=DTYPE, device=device)
        self.D_lo = torch.tensor([t.D_max_range[0] for t in cfg.tasks], dtype=DTYPE, device=device)
        self.D_hi = torch.tensor([t.D_max_range[1] for t in cfg.tasks], dtype=DTYPE, device=device)
        self.M = 0
        self.tau = 0
        self.obs_dim = self.n_tasks + 6 + 4 + 2

    # ------------------------------------------------------------------ static
    def _uniform(self, rng, shape, gen=None):
        lo, hi = rng
        return lo + (hi - lo) * torch.rand(shape, dtype=DTYPE, device=self.dev, generator=gen)

    def _sample_static(self, M: int) -> None:
        s = self.cfg.system
        if s.resample_static:
            shape, gen = (M, self.U), None
        else:
            shape = (self.U,)
            gen = torch.Generator(device=self.dev)
            gen.manual_seed(s.static_seed)
        dist = self._uniform(s.dist_km_range, shape, gen)
        f = self._uniform(s.f_range, shape, gen)
        rho = self._uniform(s.rho_range, shape, gen)
        kappa = self._uniform(s.kappa_range, shape, gen)
        P_max = self._uniform(s.P_max_range, shape, gen)
        eps = self._uniform(s.eps_range, shape, gen)
        fac = self._uniform(s.E_bat_factor_range, shape, gen)
        st = {"g": 10 ** (-(s.pathloss_a + s.pathloss_b * torch.log10(dist)) / 10),
              "emac": kappa * f ** 2 / rho,      # energy per MAC kappa f^2 / rho
              "thr": rho * f,                    # MAC throughput rho f
              "P_max": P_max, "eps": eps, "fac": fac}
        if not s.resample_static:
            st = {k: v.unsqueeze(0).expand(M, self.U).clone() for k, v in st.items()}
        st["e_min"] = self.sys.e_min(st["emac"])
        st["E_bat"] = st.pop("fac") * self.T * st["e_min"]
        self.static = st

    # ------------------------------------------------------------------ epochs
    def reset(self, M: int) -> None:
        self.M = M
        self._sample_static(M)
        self.E_rem = self.static["E_bat"].clone()
        self.tau = 1
        self._sample_epoch()

    def _sample_epoch(self) -> None:
        M, U = self.M, self.U
        task = torch.multinomial(self.task_probs, M * U, replacement=True).view(M, U)
        req = self.backend.sample_requests(task)
        h2 = torch.distributions.Exponential(torch.tensor(1.0, dtype=DTYPE, device=self.dev)).sample((M, U))
        G = self.static["g"] * h2
        D_max = self.D_lo[task] + (self.D_hi[task] - self.D_lo[task]) * torch.rand(M, U, dtype=DTYPE, device=self.dev)
        N = req["N"]
        E_sp = self.sys.spendable(self.E_rem, self.static["e_min"], self.tau)
        E_enc_max = self.static["emac"].unsqueeze(-1) * self.sys.W_max(req["W_emb"], N)  # [M, U, J]
        b_fl, j_o = self.sys.bandwidth_floor(N, E_sp, E_enc_max)
        assert (b_fl.sum(-1) <= self.sys.B * (1 + 1e-9)).all(), "sum of floors exceeds B (Prop. 1 broken)"
        self.ep = {"task": task, "req": req, "N": N, "G": G, "D_max": D_max, "E_sp": E_sp,
                   "E_enc_max": E_enc_max, "b_fl": b_fl, "j_o": j_o}

    def context(self) -> dict:
        """What the action mapping needs (spec §6.4)."""
        e = self.ep
        return {"N": e["N"], "E_sp": e["E_sp"], "E_enc_max": e["E_enc_max"], "b_fl": e["b_fl"],
                "j_o": e["j_o"], "P_max": self.static["P_max"]}

    def observe(self, mu: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
        """o_u of eq. (local_obs), stacked into O [M, U, d_o] (float32). mu [n_tasks], nu [U]."""
        e, st, n = self.ep, self.static, self.cfg.norm
        feats = [
            torch.nn.functional.one_hot(e["task"], self.n_tasks).to(DTYPE),
            (e["N"] / self.sys.N_max).unsqueeze(-1),
            torch.log10(e["G"] / n.G_ref).unsqueeze(-1),
            (e["D_max"] / n.D_ref).unsqueeze(-1),
            (self.E_rem / n.E_ref).unsqueeze(-1),
            (e["E_sp"] / st["e_min"]).unsqueeze(-1),
            torch.full((self.M, self.U, 1), self.tau / self.T, dtype=DTYPE, device=self.dev),
            torch.log10(st["emac"] / n.emac_ref).unsqueeze(-1),
            torch.log10(st["thr"] / n.thr_ref).unsqueeze(-1),
            (st["P_max"] / n.P_ref).unsqueeze(-1),
            (st["eps"] / n.eps_ref).unsqueeze(-1),
            mu.to(DTYPE)[e["task"]].unsqueeze(-1),
            nu.to(DTYPE).expand(self.M, self.U).unsqueeze(-1),
        ]
        return torch.cat(feats, dim=-1).float()

    def check_decision(self, dec: dict, tol: float = 1e-7) -> dict:
        """Count violations of (c3)-(c8) and of the tightened battery rule. All should be 0."""
        s, e, st = self.sys, self.ep, self.static
        S = e["N"] * s.k[dec["j"]]
        E_tx = dec["p"] * S / dec["b"]
        E_enc_max_j = e["E_enc_max"].gather(-1, dec["j"].unsqueeze(-1)).squeeze(-1)
        v = {
            "bw_sum": (dec["b"].sum(-1) > s.B * (1 + tol)).sum(),
            "bw_min": (dec["b"] < s.b_min * (1 - tol)).sum(),
            "f_sum": (dec["f_s"].sum(-1) > s.F * (1 + tol)).sum(),
            "f_min": (dec["f_s"] < s.f_s_min * (1 - tol)).sum(),
            "p_range": ((dec["p"] < s.p_min * (1 - tol)) | (dec["p"] > st["P_max"] * (1 + tol))).sum(),
            "lam_range": ((dec["lam"] < s.lam_min - tol) | (dec["lam"] > s.lam_max + tol)).sum(),
            "battery_reserve": (E_tx + E_enc_max_j > e["E_sp"] * (1 + tol) + 1e-15).sum(),
            "battery_c3": (E_tx + E_enc_max_j > self.E_rem * (1 + tol) + 1e-15).sum(),
        }
        return {k: int(x) for k, x in v.items()}

    @torch.no_grad()
    def step(self, dec: dict):
        """Run epoch tau with decision dec = {lam [M,U,L], b, f_s, p [M,U] (float64), j [M,U] long}.

        Returns reward [M], chi_acc [M, n_tasks], chi_lat [M, U], info.
        """
        e, st, s = self.ep, self.static, self.sys
        viol = self.check_decision(dec)
        snr = s.snr(dec["p"], e["G"], dec["b"])
        snr_dB = 10 * torch.log10(snr)
        score, ffn = self.backend.run(e["task"], e["req"], dec["lam"], dec["j"], snr_dB)
        score = score.to(DTYPE)
        N = e["N"]
        W = s.W_fixed(e["req"]["W_emb"], N) + ffn + N * s.comp_pt[dec["j"]]
        out = s.outcome(task=e["task"], N=N, j=dec["j"], b=dec["b"], p=dec["p"], f_s=dec["f_s"], G=e["G"],
                        W=W, emac=st["emac"], thr=st["thr"], D_max=e["D_max"])

        reward = -out["E"].sum(-1) / self.cfg.norm.E_ref
        onehot = torch.nn.functional.one_hot(e["task"], self.n_tasks).to(DTYPE)        # [M, U, n_tasks]
        chi_acc_dev = (self.Q_min - score.unsqueeze(-1)) * onehot / self.U               # [M, U, n_tasks]
        chi_acc = chi_acc_dev.sum(1)                                                    # [M, n_tasks]
        chi_lat = out["late"].to(DTYPE) - st["eps"]                                     # [M, U]

        E_rem_next = self.E_rem - out["E"]
        viol["battery_negative"] = int((E_rem_next < -1e-12).sum())
        info = {"task": e["task"], "score": score, "late": out["late"], "E": out["E"], "E_enc": out["E_enc"],
                "E_tx": out["E_tx"], "D": out["D"], "D_max": e["D_max"], "snr_dB": snr_dB, "W": W,
                "ffn": ffn, "j": dec["j"], "lam": dec["lam"], "b": dec["b"], "p": dec["p"], "f_s": dec["f_s"],
                "E_sp": e["E_sp"], "E_rem": self.E_rem, "viol": viol, "chi_acc_dev": chi_acc_dev}
        self.E_rem = E_rem_next
        self.tau += 1
        if self.tau <= self.T:
            self._sample_epoch()
        return reward, chi_acc, chi_lat, info

    @property
    def done(self) -> bool:
        return self.tau > self.T
