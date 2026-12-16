"""Fixed baseline policies on the environment, to check whether the quality targets are reachable.

  max_quality: lambda = lam0 (default 0), the largest admissible expert, p = P_adm, equal bandwidth/frequency shares.
  min_energy:  lambda = lambda_max, the smallest expert, p = p_min, equal shares.

    python -m RL.analysis.baselines --config RL/configs/moe.yaml --set moe.pretrained_dir=... [--traj 32]
"""
from __future__ import annotations

import argparse
import json

import torch

from ..config import load_config
from ..rollout import collect
from ..train import build


def make_policy(kind, lam0=0.0):
    def policy(env, ctx):
        s = env.sys
        b_fl = ctx["b_fl"]
        U = b_fl.shape[-1]
        b = b_fl + (s.B - b_fl.sum(-1, keepdim=True)).clamp_min(0) / U
        f_s = torch.full_like(b, s.F / U)
        L = s.L
        mask = s.admissible_experts(ctx["N"], b, ctx["E_sp"], ctx["E_enc_max"], j_o=ctx["j_o"])
        J = mask.shape[-1]
        idx = torch.arange(J, device=mask.device).expand_as(mask)
        if kind == "max_quality":
            lam = torch.full((*b.shape, L), lam0, dtype=b.dtype, device=b.device)
            j = torch.where(mask, idx, torch.full_like(idx, -1)).max(-1).values
        else:
            lam = torch.as_tensor(s.lam_max, dtype=b.dtype, device=b.device).expand(*b.shape, L).clone()
            j = torch.where(mask, idx, torch.full_like(idx, J)).min(-1).values
        S = ctx["N"] * s.k[j]
        E_enc_max_j = ctx["E_enc_max"].gather(-1, j.unsqueeze(-1)).squeeze(-1)
        P_adm = s.admissible_power(ctx["P_max"], b, S, ctx["E_sp"], E_enc_max_j)
        p = P_adm if kind == "max_quality" else torch.full_like(P_adm, s.p_min)
        return {"lam": lam, "b": b, "f_s": f_s, "j": j, "p": p}
    return policy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--traj", type=int, default=32)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--lams", type=float, nargs="*", default=[0.0])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    torch.manual_seed(cfg.run.seed)
    torch.set_num_threads(cfg.run.torch_threads)
    dev, system, env, actor, critic, pid = build(cfg)
    if hasattr(env.backend, "set_pool"):
        env.backend.set_pool("eval")
    names = [t.name for t in cfg.tasks]
    runs = [("max_quality", l) for l in args.lams] + [("min_energy", None)]
    out = {}
    for kind, lam0 in runs:
        acc = None
        for _ in range(args.reps):
            _, summ = collect(env, None, None, pid, args.traj, policy=make_policy(kind, lam0 or 0.0))
            v = torch.tensor([summ["energy_J"], *summ["quality"]], dtype=torch.float64)
            acc = v if acc is None else acc + v
        acc = acc / args.reps
        key = f"{kind}" + (f"_lam{lam0:g}" if lam0 is not None else "")
        out[key] = {"energy_J": round(float(acc[0]), 4),
                    "quality": {n: round(float(q), 4) for n, q in zip(names, acc[1:])}}
        print(key, json.dumps(out[key]), flush=True)
    print("Q_min", {t.name: t.Q_min for t in cfg.tasks})


if __name__ == "__main__":
    main()
