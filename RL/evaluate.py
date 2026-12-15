"""Evaluate a trained policy with frozen multipliers (spec §6.6, deployment).

    python -m RL.evaluate --ckpt runs/<run>/checkpoints/last.pt --traj 256
    python -m RL.evaluate --ckpt ... --deterministic        # Gaussian means + most likely expert

The stochastic policy is the one the paper deploys. The deterministic variant is a different policy,
so its constraints are reported separately. With the moe backend, requests come from the eval pool.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .config import from_dict
from .rollout import collect
from .train import build, set_seed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--traj", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64, help="trajectories run in parallel")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. run.device=cpu")
    ap.add_argument("--out", default=None, help="json file for the results")
    args = ap.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    d = ck["config"]
    for ov in args.set:
        key, _, val = ov.partition("=")
        node = d
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        import yaml
        node[parts[-1]] = yaml.safe_load(val)
    cfg = from_dict(d)
    torch.set_num_threads(cfg.run.torch_threads)
    set_seed(args.seed)
    dev, system, env, actor, critic, pid = build(cfg)
    actor.load_state_dict(ck["actor"])
    pid.load_state_dict({k: v.to(dev) for k, v in ck["pid"].items()})
    actor.eval()
    if hasattr(env.backend, "set_pool"):
        env.backend.set_pool("eval")

    sums, n = None, 0
    results = []
    left = args.traj
    while left > 0:
        M = min(args.batch, left)
        _, summ = collect(env, actor, None, pid, M, deterministic=args.deterministic)
        results.append((M, summ))
        left -= M
    # trajectory-weighted average of every numeric entry
    def avg(key):
        vals = [(M, s[key]) for M, s in results]
        if isinstance(vals[0][1], list):
            return [sum(M * v[i] for M, v in vals) / args.traj for i in range(len(vals[0][1]))]
        if isinstance(vals[0][1], dict):
            return {k: sum(v[k] for _, v in vals) for k in vals[0][1]}
        return sum(M * v for M, v in vals) / args.traj
    out = {k: avg(k) for k in results[0][1]}
    # quality is a ratio of sums: recompute it from per-batch counts
    tot = [sum(s["n_requests"][i] for _, s in results) for i in range(cfg.n_tasks)]
    out["quality"] = [sum(s["quality"][i] * s["n_requests"][i] for _, s in results) / max(tot[i], 1)
                      for i in range(cfg.n_tasks)]
    out["n_requests"] = tot
    out.update({"ckpt": args.ckpt, "iter": ck["iter"], "traj": args.traj, "deterministic": args.deterministic,
                "mu": pid.mu.tolist(), "nu": pid.nu.tolist(), "tasks": [t.name for t in cfg.tasks]})
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
