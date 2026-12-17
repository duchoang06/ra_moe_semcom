"""Which way does each part of the Lagrangian advantage push the prices, and how noisy is it?

Loads a trained checkpoint, collects batches with its policy, and estimates the policy gradient with respect to a
common shift of all price-latent means (all layers, all devices):  g = E[ A * sum_l z_l / sigma_l ],
z = (latent - mean) / sigma. g > 0 pushes the prices up (cheaper experts), g < 0 down.
A is split into its parts, each divided by Z = 1 + sum mu + sum nu as in eq. lag_adv:
  r          A_r (critic GAE)                              energy
  acc_team   -sum_t mu_t A_acc_t (critic GAE)              accuracy, team credit (spec)
  accT_mc    -sum_t mu_t G_acc_t, reward-to-go, no critic   accuracy, team credit
  accD_mc    -sum_t mu_t G_acc_{t,u}, reward-to-go          accuracy, per-device credit (own requests)
  accT_now   -sum_t mu_t chi_acc_t of this epoch only       team credit, no future epochs
  accD_now   -sum_t mu_t chi_acc_{t,u} of this epoch only   per-device credit, no future epochs
  lat        -sum_u nu_u A_lat_u (critic GAE)
accT_mc and accD_mc share the same (zero) baseline, so their t-values compare the two credits directly.

    python -m RL.analysis.grad_probe --run runs/<run> [--ckpt last.pt] [--batches 8] [--set k=v ...]
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from RL.config import load_config
from RL.ppo import gae
from RL.rollout import collect
from RL.train import build, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.run, "config.yaml"), ["ppo.credit_acc=team", *args.set])
    set_seed(args.seed)
    dev, system, env, actor, critic, pid = build(cfg)
    ck = torch.load(os.path.join(args.run, "checkpoints", args.ckpt), map_location=dev)
    actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"], strict=False); pid.load_state_dict(ck["pid"])
    actor.eval(); critic.eval()
    env.cfg.ppo.credit_acc = "device"     # collect() then appends the per-device accuracy costs (critic stays team)
    nt, U = cfg.n_tasks, system.U
    mu, nu = pid.mu.float(), pid.nu.float()
    Z = 1 + mu.sum() + nu.sum()
    C = 1 + nt + U

    parts = {k: [] for k in ("r", "acc_team", "accT_mc", "accD_mc", "accT_now", "accD_now", "lat")}
    summ_all = []
    for b in range(args.batches):
        ro, summ = collect(env, actor, critic, pid, cfg.ppo.N_traj)
        summ_all.append(summ)
        sig = ro.signals                                    # [T, M, C + U*nt]
        adv, _ = gae(sig[..., :C], ro.values, cfg.ppo.varpi)
        G, _ = gae(sig, torch.zeros_like(sig), 1.0)         # reward-to-go
        with torch.no_grad():
            T, M = sig.shape[:2]
            hp = actor.heads(ro.obs.flatten(0, 1))
            m, s = hp["lam_m"].unflatten(0, (T, M)), hp["lam_s"].unflatten(0, (T, M))
        score = ((ro.lat["lam"] - m) / s ** 2).sum(-1)      # d log pi / d (common shift of the means)  [T, M, U]
        comp = {
            "r": adv[..., :1].expand(T, M, U),
            "acc_team": -(adv[..., 1: 1 + nt] * mu).sum(-1, keepdim=True).expand(T, M, U),
            "accT_mc": -(G[..., 1: 1 + nt] * mu).sum(-1, keepdim=True).expand(T, M, U),
            "accD_mc": -(G[..., C:].unflatten(-1, (U, nt)) * mu).sum(-1),
            "accT_now": -(sig[..., 1: 1 + nt] * mu).sum(-1, keepdim=True).expand(T, M, U),
            "accD_now": -(sig[..., C:].unflatten(-1, (U, nt)) * mu).sum(-1),
            "lat": -(adv[..., 1 + nt: C] * nu).sum(-1, keepdim=True).expand(T, M, U),
        }
        for k, a in comp.items():
            parts[k].append(((a / Z) * score).mean(dim=(0, 2)).double().cpu())   # one value per trajectory [M]
        print(f"[batch {b + 1}/{args.batches}] E={summ['energy_J']:.3f} vqa={summ['quality'][1]:.3f} "
              f"lam={summ['mean_lam']:.2f}", flush=True)

    res = {"run": args.run, "ckpt": args.ckpt, "mu": mu.tolist(), "nu_sum": nu.sum().item(), "parts": {}}
    for k, v in parts.items():
        v = torch.cat(v)
        g, se = v.mean().item(), (v.std() / v.numel() ** 0.5).item()
        t = g / se if se > 0 else 0.0
        res["parts"][k] = {"g": g, "se": se, "t": t}
        print(f"{k:9s} g={g:+.4e}  se={se:.2e}  t={t:+.2f}")
    res["mean_lam"] = sum(s["mean_lam"] for s in summ_all) / len(summ_all)
    out = os.path.join(args.run, f"grad_probe_{os.path.splitext(args.ckpt)[0]}.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
