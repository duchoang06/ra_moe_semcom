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
- img_rec (since 2026-12-16): CIFAR-10 test images (pool 2,000), score s = SSIM of the reconstruction
  (`backends/metrics.py`, Gaussian window 11 / 1.5, on [0, 1] images at 224 x 224). SSIM is the img_rec
  quality everywhere (Duc's decision), although the model trains with MSE. The target image is cached with
  X^(0). N_u = 196; W_emb counts ViT blocks 1-4 only (6.05 GMACs), since img_rec reads ViT block 4.
- Default model: `moe_smallk_snr10_awgn_imgrec_l4_ft_20261216_004648.pth` (4 tasks, k_j = 4/8/16/32). The
  pretrained/ code is imported from this checkout; `moe.pretrained_dir` only locates data/ and checkpoints/.
- PLACEHOLDERS for img_rec in default.yaml: Q_min 0.75 (SSIM), L_dl 24,576 bits (32 x 32 RGB returned to the
  device), D_max range as VQA. The surrogate is refit to the new model, with a continuous img_rec score.
- Device distances widened to 0.2-1.0 km (Duc, 2026-12-16; was 0.05-0.3). With an equal bandwidth share and
  average fading the default devices then see -16 to 5 dB at p_min and 7 to 28 dB at 200 mW, so weak links fall
  into the range where quality changes (-10 to 10 dB). Tiny live-model run: an untrained policy now misses the
  img_rec and VQA targets (0.60 / 0.35) and their multipliers rise; deadlines are all met.
- Each device gets its own SNR gamma_u = p_u G_u / (N0 b_u). The channel uses fading 'none' at that SNR,
  which equals Rayleigh + ZF at gamma_u.
- Speed (2026-12-16, 4-task model, shared GPU at 100%): 24.5 s per default-size iteration (N_traj 32, U 10,
  T 20) with 64-request batches and token dispatch. About 23 s of it is the frozen model forward, but its GPU
  kernels need only about 4 s: the rest is waiting at GPU syncs behind other users' jobs. max_batch 256 and
  dense_experts (all FFN experts on all tokens, weighted by the gates; identical output, test
  test_dense_ffn_equals_sparse_dispatch) remove most syncs: about 15 s per iteration. PPO update 1.5 s on CPU.
  bf16 autocast was tried and rejected: it changes img_rec SSIM (0.71 -> 0.53). Peak GPU memory about 3 GB.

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
- The ViT/BERT embedders dominate the device energy: for VQA, W_emb is about 18 GMACs against
  1.0-3.8 GMACs for the FFN experts. The prices can save at most about 10-15% of a VQA request's energy.
  (Details and the measured breakdown: "Why the model is robust to noise" below.)
- To get a real trade-off, the system parameters should put typical SNRs in the -25 to -10 dB range
  (farther devices, lower power, or less bandwidth), and Q_t^min should sit close to what the model reaches.

## Why the model is robust to noise, and the energy breakdown (2026-12-15)

Script: `python -m RL.analysis.snr_robustness` (256 requests per task, lambda = 0). Output in
`runs/analysis_snr.json`.

**Noise robustness.** Accuracy holds down to about -15 dB and drops between -20 and -30 dB because the
system has roughly 25-35 dB of built-in processing gain:
1. The transmitted symbols are very low-rank. Each token gets d_j = 96-384 real dimensions, but 90% of the
   signal energy sits in only 5-12 of them (participation rank 2.4-5.9). The channel decoder effectively keeps
   that subspace, so most of the noise is discarded, like a repetition code (about 13-19 dB of gain).
2. Each task head pools the tokens with attention over about 20 effective tokens (VQA, SST-2) or about 100
   (MOSEI). Independent noise averages out over them (another 13-20 dB).
3. The decoder experts end in LayerNorm-bounded features, so heavy noise cannot blow the features up.
4. Pretraining saw some very low effective SNRs: in the last 50% of epochs, Rayleigh fading after ZF put 3% of
   samples below -15 dB and 1% below -20 dB.
At very low SNR the predictions fall back to the label prior: VQA "no" is 20.7% of answers, SST-2 is 50/50,
and MOSEI test is 71% positive. So MOSEI (0.75) is only about 4 points above always answering "positive".
The width k_j matters only below -20 dB, where the bigger expert keeps more accuracy.

**Embedder MACs check.** The FLOP counter gives 17.0 GMACs for the ViT-B/16 embedder (analytic 17.7) and
0.86 GMACs for BERT on 10 tokens (analytic 0.86). The MoE encoder of a VQA request is 4.6 GMACs
(attention 2.2 + FFN 2.4 at lambda = 0).

**Energy per request** (2 pJ/MAC, b = 2 MHz; transmit at p = 1 mW / 0.1 W / 0.2 W):

| Task | Embedder | MoE attention | MoE FFN (lambda -4 / 0 / +4) | Compression | Transmit j=0 | Transmit j=3 |
|---|---|---|---|---|---|---|
| VQA | 36.6 mJ | 4.3 mJ | 7.7 / 4.8 / 1.9 mJ | 0.5 mJ | 0.005 / 0.49 / 0.98 mJ | 0.02 / 1.9 / 3.9 mJ |
| SST-2 | 4.1 | 0.45 | 0.89 / 0.54 / 0.22 | 0.06 | 0.001 / 0.06 / 0.11 | 0.002 / 0.23 / 0.45 |
| MOSEI | 0.21 | 1.45 | 2.7 / 1.7 / 0.69 | 0.17 | 0.002 / 0.17 / 0.35 | 0.007 / 0.70 / 1.4 |

The embedder is 79% of the device compute for VQA and SST-2, and 6% for MOSEI. Its cost does not depend on any
decision, so leaving it out of E_u would not change which decision is best, only the battery and delay offsets.
Without it, a VQA request's compute (about 10 mJ) and its transmit energy (up to about 4 mJ) are comparable.

Note: MOSEI requests always have 150 token positions (3 x 50, zero-padded). The model computes and transmits all
150, but N_u counts only the valid ones (48 in the example above), so its workload is undercounted about 3x.

## Stage-1 fine-tune with smaller k_j (`RL/finetune.py`, 2026-12-15)

Decided with Duc: leave the embedder out of E_u (`system.include_embedder: false`), and retrain with smaller
compression experts so SNR and k_j matter. `RL/configs/finetune_smallk.yaml`:
- starts from `moe_248M.pth`; new compression/decompression experts with 8/16/32/64 real dims per token
  (k_j = 4/8/16/32 complex symbols), freshly initialized, built with the same rule as pretraining;
- embedders fully frozen (so the RL's cached embedder outputs stay valid: run the RL with
  `moe.cache_tag=moe_248M`); MoE encoder, embeddings, channel experts and heads are trained;
- first 2,000 steps train only the new channel experts, then everything else joins (lr 5e-5, new parts 3e-4);
- random prices: per sample and layer, 0 with probability 0.3, else U(-4, 4); load balancing as in pretraining;
- SNR curriculum kept, but per sample and applied as the post-equalization SNR (AWGN):
  U(10, 20) dB for the first 20% of epochs, lower bound falling to -15 dB by 50%, then U(-15, 20);
- 15 epochs x 1,000 steps, batch 64, about 0.43 s per step (about 2 h), 7.5 GB GPU.

The RL backend reads the channel widths from the checkpoint and overrides k_j and the compression MACs;
set `model.k` in the config to the same values to keep the config readable.
