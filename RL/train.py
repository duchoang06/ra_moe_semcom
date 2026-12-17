"""Train the PID-Lagrangian MAPPO policy (Algorithm 1).

Run from the repo root with the moe_rl venv:
    python -m RL.train --config RL/configs/tiny.yaml
    python -m RL.train --config RL/configs/default.yaml --set ppo.N_iter=500 run.seed=1

Each run writes runs/<YYYYMMDD-HHMM>_<name>/: config.yaml, metrics.csv, tb/ (TensorBoard),
checkpoints/ and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import torch

from .backends import make_backend
from .config import Config, load_config, save_config
from .env import SemComEnv
from .networks import Actor, Critic
from .ppo import MAPPO, PIDMultipliers, gae
from .rollout import collect
from .system import SystemModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(cfg: Config):
    dev = torch.device(cfg.run.device if (cfg.run.device == "cpu" or torch.cuda.is_available()) else "cpu")
    system = SystemModel(cfg, dev)
    backend = make_backend(cfg, system, dev)
    env = SemComEnv(cfg, system, backend, dev)
    actor = Actor(cfg, system, env.obs_dim).to(dev)
    critic = Critic(cfg, env.obs_dim).to(dev)
    pid = PIDMultipliers(cfg, cfg.n_tasks, system.U, dev)
    return dev, system, env, actor, critic, pid


def flat_metrics(prefix: str, summ: dict, task_names: list) -> dict:
    """Flatten a rollout summary into scalar columns."""
    row = {}
    for k, v in summ.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f"{prefix}{k}/{kk}"] = vv
        elif isinstance(v, list):
            names = task_names if k in ("quality", "Q_min", "n_requests", "chi_acc") else range(len(v))
            for n, vv in zip(names, v):
                row[f"{prefix}{k}/{n}"] = vv
        else:
            row[f"{prefix}{k}"] = v
    return row


def save_ckpt(path, it, actor, critic, algo, pid, cfg):
    torch.save({"iter": it, "actor": actor.state_dict(), "critic": critic.state_dict(),
                "algo": algo.state_dict(), "pid": pid.state_dict(), "config": cfg.to_dict()}, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like ppo.lr_actor=1e-4")
    ap.add_argument("--out", default=None, help="run folder (default runs/<YYYYMMDD-HHMM>_<name>)")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    torch.set_num_threads(cfg.run.torch_threads)
    set_seed(cfg.run.seed)
    out = args.out or os.path.join(cfg.run.out_root, f"{datetime.now():%Y%m%d-%H%M}_{cfg.run.name}")
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    save_config(cfg, os.path.join(out, "config.yaml"))

    dev, system, env, actor, critic, pid = build(cfg)
    algo = MAPPO(cfg, actor, critic)
    start = 1
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
        algo.load_state_dict(ck["algo"]); pid.load_state_dict(ck["pid"])
        start = ck["iter"] + 1

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(os.path.join(out, "tb"))
    task_names = [t.name for t in cfg.tasks]
    csv_path = os.path.join(out, "metrics.csv")
    csv_fh, writer = None, None
    n_tasks, U = cfg.n_tasks, system.U
    print(f"[run] out={out} device={dev} backend={cfg.run.backend} U={U} T={system.T} "
          f"N_traj={cfg.ppo.N_traj} seed={cfg.run.seed} lam_range=[{system.lam_min[0]:.2f}, {system.lam_max[0]:.2f}]",
          flush=True)
    print(f"[run] actor params={sum(p.numel() for p in actor.parameters())} "
          f"critic params={sum(p.numel() for p in critic.parameters())}", flush=True)

    t0 = time.time()
    for it in range(start, cfg.ppo.N_iter + 1):
        t_it = time.time()
        actor.eval(); critic.eval()
        ro, summ = collect(env, actor, critic, pid, cfg.ppo.N_traj)
        t_roll = time.time() - t_it
        ro.adv, ro.ret = gae(ro.signals, ro.values, cfg.ppo.varpi)
        actor.train(); critic.train()
        stats = algo.update(ro, pid.mu, pid.nu, n_tasks)
        # PID update from the per-epoch average costs of this batch (eqs. emp_viol_acc/lat, pid_mu)
        chi_bar = ro.signals.mean(dim=(0, 1)).double()
        pid.update(chi_bar[1: 1 + n_tasks], chi_bar[1 + n_tasks: 1 + n_tasks + U])

        row = {"iter": it, "time_s": time.time() - t0, "t_rollout_s": t_roll, "t_iter_s": time.time() - t_it}
        row.update(flat_metrics("", summ, task_names))
        row.update(stats)
        for i, n in enumerate(task_names):
            row[f"mu/{n}"] = pid.mu[i].item()
        for u in range(U):
            row[f"nu/{u}"] = pid.nu[u].item()
        if torch.cuda.is_available() and dev.type == "cuda":
            row["gpu_mem_GB"] = torch.cuda.max_memory_allocated(dev) / 1e9

        if csv_fh is None:
            csv_fh = open(csv_path, "a", newline="")
            writer = csv.DictWriter(csv_fh, fieldnames=list(row.keys()), extrasaction="ignore")
            if csv_fh.tell() == 0:
                writer.writeheader()
        writer.writerow(row); csv_fh.flush()
        for k, v in row.items():
            if isinstance(v, (int, float)) and k != "iter":
                tb.add_scalar(k, v, it)

        if it % cfg.run.log_every == 0 or it == start:
            q = " ".join(f"{n}={summ['quality'][i]:.3f}/{summ['Q_min'][i]:.2f}" for i, n in enumerate(task_names))
            dl = summ["deadline_rate"]; tg = summ["deadline_target"]
            n_dl_ok = sum(d >= g for d, g in zip(dl, tg))
            nviol = sum(summ["violations"].values())
            print(f"[it {it:5d}] ret={summ['return']:.3f} E={summ['energy_J']:.3f}J q[{q}] "
                  f"deadline_ok={n_dl_ok}/{U} min_rate={min(dl):.3f} mu={[round(x, 3) for x in pid.mu.tolist()]} "
                  f"nu_max={pid.nu.max().item():.3f} ent={stats['entropy']:.2f} kl={stats['approx_kl']:.4f} "
                  f"Lc={stats['loss_critic']:.3f} viol={nviol} t={row['t_iter_s']:.1f}s", flush=True)

        if it % cfg.run.ckpt_every == 0 or it == cfg.ppo.N_iter:
            save_ckpt(os.path.join(out, "checkpoints", f"iter_{it:06d}.pt"), it, actor, critic, algo, pid, cfg)
            save_ckpt(os.path.join(out, "checkpoints", "last.pt"), it, actor, critic, algo, pid, cfg)

    final = {"iter": cfg.ppo.N_iter, "summary_last_batch": summ,
             "mu": pid.mu.tolist(), "nu": pid.nu.tolist(), "wall_time_s": time.time() - t0}
    if torch.cuda.is_available() and dev.type == "cuda":
        final["gpu_max_mem_GB"] = torch.cuda.max_memory_allocated(dev) / 1e9
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(final, fh, indent=2)
    tb.close()
    if csv_fh:
        csv_fh.close()
    print(f"[done] {out} wall={final['wall_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
