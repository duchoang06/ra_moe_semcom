"""Rollout, GAE, per-device PPO update and PID multipliers (spec §6.6, Algorithm 1)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import Config


# ---------------------------------------------------------------------------
# PID multipliers
# ---------------------------------------------------------------------------
class PIDMultipliers:
    """mu_t (one per task, constraint c1) and nu_u (one per device, constraint c2).

    I = [I + chi]_+,  Delta = [chi - chi_prev]_+,  mult = [eta_P chi + eta_I I + eta_D Delta]_+
    """

    def __init__(self, cfg: Config, n_tasks: int, U: int, device):
        p = cfg.pid
        self.eta_P, self.eta_I, self.eta_D, self.cap = p.eta_P, p.eta_I, p.eta_D, p.mu_max
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=device)
        self.mu, self.nu = z(n_tasks), z(U)
        self.I_acc, self.I_lat = z(n_tasks), z(U)
        self.prev_acc, self.prev_lat = z(n_tasks), z(U)

    def _one(self, chi, I, prev):
        I = (I + chi).clamp_min(0)
        delta = (chi - prev).clamp_min(0)
        mult = (self.eta_P * chi + self.eta_I * I + self.eta_D * delta).clamp(0, self.cap)
        return mult, I

    def update(self, chi_acc_bar: torch.Tensor, chi_lat_bar: torch.Tensor) -> None:
        self.mu, self.I_acc = self._one(chi_acc_bar, self.I_acc, self.prev_acc)
        self.nu, self.I_lat = self._one(chi_lat_bar, self.I_lat, self.prev_lat)
        self.prev_acc, self.prev_lat = chi_acc_bar.clone(), chi_lat_bar.clone()

    def state_dict(self):
        return {k: getattr(self, k).clone() for k in ("mu", "nu", "I_acc", "I_lat", "prev_acc", "prev_lat")}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v.clone())


# ---------------------------------------------------------------------------
# Rollout buffer: T steps of M trajectories
# ---------------------------------------------------------------------------
LAT_KEYS = ("lam", "bb", "bf", "j", "p", "mask", "b_over_B")


@dataclass
class Rollout:
    obs: torch.Tensor          # [T, M, U, d_o]
    lat: dict                  # each [T, M, U, ...]
    logp: torch.Tensor         # [T, M, U]
    values: torch.Tensor       # [T, M, C]  C = 1 + n_tasks + U
    signals: torch.Tensor      # [T, M, C]  (R, chi_acc_t, chi_lat_u)
    adv: torch.Tensor = None   # [T, M, C]
    ret: torch.Tensor = None   # [T, M, C]


def gae(signals: torch.Tensor, values: torch.Tensor, varpi: float):
    """Undiscounted GAE with smoothing varpi, per channel, V(O[T+1]) = 0 (eq. gae).

    signals, values: [T, M, C]. Returns advantages and returns (A + V), both [T, M, C].
    """
    T = signals.shape[0]
    adv = torch.zeros_like(signals)
    nxt_v = torch.zeros_like(values[0])
    acc = torch.zeros_like(values[0])
    for t in reversed(range(T)):
        delta = signals[t] + nxt_v - values[t]
        acc = delta + varpi * acc
        adv[t] = acc
        nxt_v = values[t]
    return adv, adv + values


def lagrangian_advantage(adv: torch.Tensor, mu: torch.Tensor, nu: torch.Tensor, n_tasks: int):
    """A_L = (A_r - sum_t mu_t A_acc_t - sum_u nu_u A_lat_u) / (1 + sum mu + sum nu) (eq. lag_adv). [T, M]"""
    U = nu.numel()
    a_r = adv[..., 0]
    a_acc = adv[..., 1: 1 + n_tasks]
    a_lat = adv[..., 1 + n_tasks: 1 + n_tasks + U]
    mu, nu = mu.to(adv.dtype), nu.to(adv.dtype)
    num = a_r - (a_acc * mu).sum(-1) - (a_lat * nu).sum(-1)
    return num / (1 + mu.sum() + nu.sum())


def device_advantage(adv: torch.Tensor, mu: torch.Tensor, nu: torch.Tensor, n_tasks: int,
                     credit_acc: str = "team", credit_lat: str = "team"):
    """Per-device Lagrangian advantage [..., U]. With both credits "team" every device gets eq. lag_adv.

    credit_acc = "device": sum_t mu_t A_acc_{t,u} (own requests) replaces sum_t mu_t A_acc_t (needs the U*n_tasks
    extra channels after the 1 + n_tasks + U standard ones). credit_lat = "device": nu_u A_lat_u replaces
    sum_u nu_u A_lat_u. Same normalization 1 + sum mu + sum nu.
    """
    U = nu.numel()
    mu, nu = mu.to(adv.dtype), nu.to(adv.dtype)
    a_r = adv[..., 0].unsqueeze(-1)                                         # [..., 1]
    if credit_acc == "device":
        a_acc = adv[..., 1 + n_tasks + U:].unflatten(-1, (U, n_tasks))     # [..., U, n_tasks]
        acc = (a_acc * mu).sum(-1)                                          # [..., U]
    else:
        acc = (adv[..., 1: 1 + n_tasks] * mu).sum(-1, keepdim=True)
    a_lat = adv[..., 1 + n_tasks: 1 + n_tasks + U]
    lat = a_lat * nu if credit_lat == "device" else (a_lat * nu).sum(-1, keepdim=True)
    num = (a_r - acc - lat).expand(*adv.shape[:-1], U)
    return num / (1 + mu.sum() + nu.sum())


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------
class MAPPO:
    def __init__(self, cfg: Config, actor: nn.Module, critic: nn.Module):
        self.cfg = cfg
        self.actor, self.critic = actor, critic
        p = cfg.ppo
        self.opt_actor = torch.optim.Adam(actor.parameters(), lr=p.lr_actor, eps=1e-5)
        self.opt_critic = torch.optim.Adam(critic.parameters(), lr=p.lr_critic, eps=1e-5)

    def update(self, ro: Rollout, mu, nu, n_tasks: int) -> dict:
        p = self.cfg.ppo
        T, M, U = ro.logp.shape
        n = T * M
        flat = lambda x: x.reshape(n, *x.shape[2:])
        obs, logp_old, ret = flat(ro.obs), flat(ro.logp), flat(ro.ret).float()
        lat = {k: flat(v) for k, v in ro.lat.items()}
        A_L = flat(device_advantage(ro.adv, mu, nu, n_tasks, p.credit_acc, p.credit_lat)).float()   # [n, U]

        mb = max(1, n // p.n_minibatch)
        stats = {"loss_actor": 0.0, "loss_critic": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        count, stop = 0, False
        for _ in range(p.N_pass):
            perm = torch.randperm(n, device=obs.device)
            for start in range(0, n, mb):
                idx = perm[start: start + mb]
                a = A_L[idx]
                if p.normalize_adv and a.numel() > 1:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                logp, ent = self.actor.evaluate(obs[idx], {k: v[idx] for k, v in lat.items()})
                log_ratio = logp - logp_old[idx]                              # [mb, U] per-device ratios
                ratio = log_ratio.exp()
                a_u = a                                                       # [mb, U]
                surr = torch.min(ratio * a_u, ratio.clamp(1 - p.eps_clip, 1 + p.eps_clip) * a_u)
                loss_actor = -(surr + p.c_ent * ent).mean()                   # mean over devices and epochs

                v = self.critic(obs[idx])
                loss_critic = ((v - ret[idx]) ** 2).sum(-1).mean()           # sum over 1 + |T| + U values

                self.opt_actor.zero_grad(set_to_none=True)
                loss_actor.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), p.max_grad_norm)
                self.opt_actor.step()
                self.opt_critic.zero_grad(set_to_none=True)
                loss_critic.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), p.max_grad_norm)
                self.opt_critic.step()

                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                    stats["loss_actor"] += loss_actor.item()
                    stats["loss_critic"] += loss_critic.item()
                    stats["entropy"] += ent.mean().item()
                    stats["approx_kl"] += kl
                    stats["clip_frac"] += ((ratio - 1).abs() > p.eps_clip).float().mean().item()
                count += 1
                if p.target_kl > 0 and kl > p.target_kl:
                    stop = True
                    break
            if stop:
                break
        out = {k: v / max(count, 1) for k, v in stats.items()}
        out["n_updates"] = count
        return out

    def state_dict(self):
        return {"opt_actor": self.opt_actor.state_dict(), "opt_critic": self.opt_critic.state_dict()}

    def load_state_dict(self, d):
        self.opt_actor.load_state_dict(d["opt_actor"])
        self.opt_critic.load_state_dict(d["opt_critic"])
