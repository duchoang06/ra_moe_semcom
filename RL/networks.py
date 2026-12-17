"""Actor and critic (spec §6.3) and the feasible action mapping (spec §6.4).

The actor samples the latent action in the order of the paper:
prices -> bandwidth/frequency bids -> compression expert (masked to C_adm) -> power.
Log-probabilities are taken on the latent actions; the mappings are part of the environment.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .config import Config
from .system import DTYPE, SystemModel

LOG_2PI_E_HALF = 0.5 * math.log(2 * math.pi * math.e)


class SetEncoder(nn.Module):
    """Shared Linear -> LayerNorm -> GELU, then N_attn self-attention blocks, no positions."""

    def __init__(self, d_in: int, net):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, net.d_v), nn.LayerNorm(net.d_v), nn.GELU())
        layer = nn.TransformerEncoderLayer(net.d_v, net.n_heads, net.ff_mult * net.d_v, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, net.N_attn, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(net.d_v)

    def forward(self, O: torch.Tensor) -> torch.Tensor:      # [M, U, d_o] -> [M, U, d_v]
        return self.ln(self.blocks(self.proj(O)))


def mlp(d_in, d_hidden, d_out, out_gain=0.01):
    net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    nn.init.zeros_(net[-1].bias)
    return net


class Actor(nn.Module):
    def __init__(self, cfg: Config, system: SystemModel, obs_dim: int):
        super().__init__()
        net = cfg.net
        self.sys = system
        self.L, self.J = system.L, system.J
        self.log_std_min, self.log_std_max = net.log_std_min, net.log_std_max
        self.encoder = SetEncoder(obs_dim, net)
        d_v, d_h = net.d_v, net.head_hidden
        self.head_lam = mlp(d_v, d_h, 2 * self.L)
        self.head_bid = mlp(d_v, d_h, 4)                       # (m_b, s_b, m_f, s_f)
        self.head_comp = mlp(d_v, d_h, self.J)
        self.head_pow = mlp(d_v + self.J + 1, d_h, 2)
        with torch.no_grad():
            # price mean bias: lambda~0 = -artanh((max+min)/(max-min)) so training starts at lambda = 0
            lmin, lmax = system.lam_min.float().cpu(), system.lam_max.float().cpu()
            lam0 = -torch.atanh((lmax + lmin) / (lmax - lmin))
            self.head_lam[-1].bias[: self.L] = lam0
            self.head_lam[-1].weight[: self.L].zero_()      # exact lambda = 0 at the start
            self.head_lam[-1].bias[self.L:] = net.log_std_init
            self.head_bid[-1].bias[1] = net.log_std_init
            self.head_bid[-1].bias[3] = net.log_std_init
            self.head_pow[-1].bias[1] = net.log_std_init

    def _std(self, raw):
        return raw.clamp(self.log_std_min, self.log_std_max).exp()

    def heads(self, O):
        """Distribution parameters that do not depend on the sampled bandwidth."""
        v = self.encoder(O)
        lam = self.head_lam(v)
        bid = self.head_bid(v)
        return {"v": v,
                "lam_m": lam[..., : self.L], "lam_s": self._std(lam[..., self.L:]),
                "bb_m": bid[..., 0], "bb_s": self._std(bid[..., 1]),
                "bf_m": bid[..., 2], "bf_s": self._std(bid[..., 3]),
                "logits": self.head_comp(v)}

    def power_params(self, v, j, b_over_B):
        x = torch.cat([v, F.one_hot(j, self.J).float(), b_over_B.unsqueeze(-1).float()], dim=-1)
        out = self.head_pow(x)
        return out[..., 0], self._std(out[..., 1])

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def act(self, O: torch.Tensor, ctx: dict, deterministic: bool = False):
        """Sample the latent action and map it to a feasible decision (eqs. act_lambda .. act_power).

        Returns decision (float64 physics), latent dict to store, logp [M, U], entropy [M, U].
        """
        s = self.sys
        hp = self.heads(O)
        pick = (lambda m, sd: m) if deterministic else (lambda m, sd: m + sd * torch.randn_like(m))

        # 1. prices
        lam_lat = pick(hp["lam_m"], hp["lam_s"])
        mid, half = (s.lam_max + s.lam_min) / 2, (s.lam_max - s.lam_min) / 2
        lam = mid + half * torch.tanh(lam_lat.to(DTYPE))

        # 2. bandwidth and server frequency bids -> softmax shares of what is left
        bb_lat = pick(hp["bb_m"], hp["bb_s"])
        bf_lat = pick(hp["bf_m"], hp["bf_s"])
        b_fl = ctx["b_fl"]
        U = b_fl.shape[-1]
        b = b_fl + (s.B - b_fl.sum(-1, keepdim=True)).clamp_min(0) * torch.softmax(bb_lat.to(DTYPE), dim=-1)
        f_s = s.f_s_min + (s.F - U * s.f_s_min) * torch.softmax(bf_lat.to(DTYPE), dim=-1)

        # 3. compression expert, masked to C_adm
        mask = s.admissible_experts(ctx["N"], b, ctx["E_sp"], ctx["E_enc_max"], j_o=ctx["j_o"])
        logits = hp["logits"].masked_fill(~mask, -1e9)
        j = logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=logits).sample()

        # 4. power in [p_min, P_adm]
        b_over_B = (b / s.B).float()
        p_m, p_s = self.power_params(hp["v"], j, b_over_B)
        p_lat = pick(p_m, p_s)
        S = ctx["N"] * s.k[j]
        E_enc_max_j = ctx["E_enc_max"].gather(-1, j.unsqueeze(-1)).squeeze(-1)
        P_adm = s.admissible_power(ctx["P_max"], b, S, ctx["E_sp"], E_enc_max_j)
        p = s.p_min + (P_adm - s.p_min) * torch.sigmoid(p_lat.to(DTYPE))

        lat = {"lam": lam_lat, "bb": bb_lat, "bf": bf_lat, "j": j, "p": p_lat, "mask": mask, "b_over_B": b_over_B}
        logp, ent = self._logp_entropy(hp, lat, p_m, p_s)
        dec = {"lam": lam, "b": b, "f_s": f_s, "j": j, "p": p}
        return dec, lat, logp, ent

    # ------------------------------------------------------------------ evaluation
    def _logp_entropy(self, hp, lat, p_m, p_s):
        """Per-device log pi(latent | O) (eq. joint_logprob) and entropy, both [M, U]."""
        logp = Normal(hp["lam_m"], hp["lam_s"]).log_prob(lat["lam"]).sum(-1)
        logp = logp + Normal(hp["bb_m"], hp["bb_s"]).log_prob(lat["bb"])
        logp = logp + Normal(hp["bf_m"], hp["bf_s"]).log_prob(lat["bf"])
        logits = hp["logits"].masked_fill(~lat["mask"], -1e9)
        logq = torch.log_softmax(logits, dim=-1)
        logp = logp + logq.gather(-1, lat["j"].unsqueeze(-1)).squeeze(-1)
        logp = logp + Normal(p_m, p_s).log_prob(lat["p"])

        ent_gauss = (LOG_2PI_E_HALF + torch.log(hp["lam_s"])).sum(-1) + 3 * LOG_2PI_E_HALF \
            + torch.log(hp["bb_s"]) + torch.log(hp["bf_s"]) + torch.log(p_s)
        prob = logq.exp() * lat["mask"]
        ent_cat = -(prob * torch.where(lat["mask"], logq, torch.zeros_like(logq))).sum(-1)
        return logp, ent_gauss + ent_cat

    def evaluate(self, O, lat):
        """Recompute logp and entropy of stored latent actions under the current parameters."""
        hp = self.heads(O)
        p_m, p_s = self.power_params(hp["v"], lat["j"], lat["b_over_B"])
        return self._logp_entropy(hp, lat, p_m, p_s)


class Critic(nn.Module):
    """Own attention encoder; mean embedding -> V^r and |T| accuracy values;
    [v_u, mean] -> one shared head for the U latency values."""

    def __init__(self, cfg: Config, obs_dim: int):
        super().__init__()
        net = cfg.net
        self.n_tasks = cfg.n_tasks
        self.encoder = SetEncoder(obs_dim, net)
        self.head_glob = mlp(net.d_v, net.head_hidden, 1 + self.n_tasks, out_gain=1.0)
        self.head_lat = mlp(2 * net.d_v, net.head_hidden, 1, out_gain=1.0)
        # ppo.credit_acc = device (test, not in the spec): per-device accuracy-cost values V^acc_{t,u}
        self.per_device_acc = cfg.ppo.credit_acc == "device"
        if self.per_device_acc:
            self.head_acc_dev = mlp(2 * net.d_v, net.head_hidden, self.n_tasks, out_gain=1.0)

    def forward(self, O):
        v = self.encoder(O)
        vbar = v.mean(dim=1)
        g = self.head_glob(vbar)
        vu = torch.cat([v, vbar.unsqueeze(1).expand_as(v)], dim=-1)
        lat = self.head_lat(vu).squeeze(-1)
        out = [g, lat]                               # [M, 1 + n_tasks + U]: (V^r, V^acc_t, V^lat_u)
        if self.per_device_acc:
            out.append(self.head_acc_dev(vu).flatten(1))      # + [M, U * n_tasks]: V^acc_{t,u}, u-major
        return torch.cat(out, dim=-1)
