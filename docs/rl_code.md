# RL code (`RL/`): PID-Lagrangian MAPPO

Implements Section III of `docs/paper/solution_revision_2026-12-15.tex` (spec §6) on the system
model of Section II (spec §4). Plain PyTorch, no RL library and no gymnasium.

## Files

| File | What it holds | Paper |
|---|---|---|
| `config.py` | every hyperparameter, loaded from YAML (`base:` inheritance, `--set a.b=c` overrides) | all symbols |
| `system.py` | workload `W_fixed`, `W_max`, `W_bar_max`; `e_min`, `E_sp`, `b_fl`, `C_adm`, `P_adm`; SNR, delays, energies | eqs. workload, emin, spendable, bw_floor, adm_comp, adm_power, task_delay |
| `routing.py` | cost-penalized top-K with ties to the smaller expert, renormalized gates | eq. dual_price_routing |
| `env.py` | vectorized env: M trajectories of T epochs in lock-step; observation o_u; reward; costs chi | §III-A |
| `networks.py` | set-attention actor and critic; heads in the paper's order; latent log-prob and entropy | §III-B, §III-C |
| `ppo.py` | undiscounted GAE, Lagrangian advantage, per-device clipped PPO, PID multipliers | eqs. gae, lag_adv, ppo_actor, ppo_critic, pid_mu |
| `rollout.py` | collect trajectories, summary numbers (energy, quality per task, deadline rate per device, violations) | Alg. 1 lines 3-10 |
| `train.py` | Algorithm 1, logging to CSV and TensorBoard, checkpoints | Alg. 1 |
| `evaluate.py` | frozen multipliers, sampled (or deterministic) actions, eval request pool | §III-D |
| `backends/surrogate.py` | fast synthetic stand-in for the MoE model, for debugging only | |
| `backends/moe.py` | the live frozen MoE SemCom model as the environment | §II-A, §II-B |
| `tests/test_rl.py` | 13 unit tests (routing, Prop. 1 feasibility, logp, equivariance, GAE, PID) | |

## How to run (repo root, `source ~/duc_sr/envs/moe_rl/bin/activate`)

```bash
python -m pytest RL/tests -q -p no:anyio                     # unit tests (2 s)
python -m RL.train --config RL/configs/tiny.yaml              # tiny surrogate run (30 s, CPU)
python -m RL.train --config RL/configs/moe_tiny.yaml          # tiny run on the live MoE model
# long run, detached (CLAUDE.md):
R=runs/$(date +%Y%m%d-%H%M)_moe; mkdir -p $R
tmux new -d -s rl-moe "python -m RL.train --config RL/configs/moe.yaml --out $R 2>&1 | tee $R/train.log"
python -m RL.evaluate --ckpt $R/checkpoints/last.pt --traj 256 [--deterministic]
```

From a git worktree, `pretrained/data` and `pretrained/checkpoints` are empty: set
`moe.pretrained_dir=/home/necphy/duc_sr/ra_moe_semcom/pretrained` (as `moe_tiny.yaml` does).

## MoE backend

- The modality embedders (ViT, BERT, MOSEI projectors) do not depend on any decision, so their output
  X^(0) is computed once per request and cached in `runs/cache_moe/` (fp16). This changes no result.
  The MoE encoder with the prices, the compression expert, the channel and the task head run live.
- `pretrained/` is not modified. The price routing and the per-device SNR are written in
  `backends/moe.py` on top of the pretrained weights. At lambda = 0 the encoder output equals the
  pretrained blocks' output exactly (max difference 0.0 on all three tasks).
- Requests come from held-out splits (VQAv2 validation, SST-2 validation, MOSEI test), 80% for
  training and 20% for evaluation (`moe.eval_fraction`). The VQA pool is 25,000 requests by default.
- N_u counts valid tokens. W_emb is analytic (ViT-B/16 and BERT-base linear layers + attention).
  The score is 1{top-1 = label}, as in the pretraining eval.
- Each device gets its own SNR gamma_u = p_u G_u / (N0 b_u). The channel uses fading 'none' at that SNR,
  which equals Rayleigh + ZF at gamma_u.
- Speed on the shared GPU: about 1.7 s for one epoch of 320 requests. At the default size
  (N_traj 32, U 10, T 20) that is about 35 s per iteration, about 19 h for 2,000 iterations.
  Peak GPU memory is about 2.8 GB.

## Choices not fixed by the paper (please check)

1. `ppo.normalize_adv: true`: A_L is normalized per mini-batch (mean 0, std 1). This only rescales the
   paper's objective. Set it to false for the exact eq. (ppo_actor).
2. Each Gaussian head outputs its mean and log-std (clamped to [-5, 1]); the price mean starts at
   exactly lambda = 0 (bias = lambda~0, weights zero).
3. The compression head reads only v_u, as "each head reads v_u"; the mask C_adm brings in b_u.
4. The observation uses log10(G_u / G_ref) and log10 of the normalized static parameters (constant shifts
   of the paper's logs).
5. Separate Adam optimizers for actor and critic; mini-batches are sets of epochs (each with all U devices).
6. `system.resample_static: false`: one fixed set of U devices (seeded), so nu_u belongs to a real device.

## Findings from the first tests (2026-12-15)

- **The pretrained model barely reacts to SNR or to the compression width.** At lambda = 0, VQA accuracy is
  0.47 from +10 dB down to -10 dB, and falls only below -15 dB (0.44 at -15, 0.37-0.44 at -20,
  0.20-0.25 at -30 dB). SST-2 and MOSEI are flat down to -20 dB. The width k_j matters only below -15 dB.
- With the placeholder physics (distances 50-300 m, p >= 1 mW, B = 20 MHz), almost every request sees
  more than -10 dB, so power, bandwidth and expert choice do not change quality, and the cheapest choice
  (p = p_min, smallest expert) is free. Only the prices change quality (VQA 0.49 at lambda = 0, 0.45 at
  lambda = +4 and, out of distribution, also 0.45 at lambda = -4).
- The ViT/BERT embedders dominate the device energy: for VQA, W_emb is about 19 GMACs against
  1.0-3.8 GMACs for the FFN experts. The prices can save at most about 10-15% of a VQA request's energy.
- To get a real trade-off, the system parameters should put typical SNRs in the -25 to -10 dB range
  (farther devices, lower power, or less bandwidth), and Q_t^min should sit close to what the model reaches.
