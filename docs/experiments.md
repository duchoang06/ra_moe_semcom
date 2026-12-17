# Experiment log

Newest first. One entry per run: date, command/config, checkpoint, log, headline results, notes.

The pretraining eval accuracies below are at AWGN, 15 dB, with a random channel width per batch
(see code_overview.md, Gaps vs spec (b)).

## 2026-12-17: per-device credit for the accuracy cost (test, not in the spec)
- Code: `ppo.credit_acc` / `ppo.credit_lat` = `team` (spec §6.6, default) | `device`. With `device`, device u's Lagrangian
  advantage uses the advantage of its own share of the accuracy cost, chi_acc_{t,u} = (Q_t^min - s_u) 1{u in U_t} / U,
  from an extra per-device critic head; A_r stays shared. Duc allowed a quick test; the formulation is unchanged until he decides.
- Surrogate (`runs/20261216-2239_surr-credit-{team,dev}-s{0,1}`, default.yaml, eta_I 1.0, 1000 iterations, about 20 min each
  on CPU): both credits stall the same way, VQA 0.37 vs 0.40 at 1.60 J, mu_vqa about 23. The surrogate's VQA needs
  lambda <= 0 (2.32 J, `baselines.py`), so it needs mu_vqa above about 15 before lowering the price pays at all.
- Gradient probe (`python -m RL.analysis.grad_probe --run <run3> --ckpt iter_001000.pt --batches 16`, 512 trajectories):
  standard error of the price gradient from the accuracy term: team with critic 0.023, team reward-to-go 0.031,
  per-device reward-to-go 0.0091, team current epoch only 0.0091, per-device current epoch only 0.0027.
  So per-device credit and dropping the later epochs each cut the noise about 3.4x. All means are within 1.3 SE of 0:
  the price's effect on VQA (about 1.6 points per unit of price) is small next to the 0/1 noise.
- Live model (`runs/20261216-2240_moe-vqa037-etaI1-devacc`, tmux `rl-devacc`): run 3's setup (moe_vqa037.yaml, eta_I 1.0,
  seed 0, 1000 iterations) plus `ppo.credit_acc=device`. 5 h 14 min, 3.1 GB GPU. Mean of the last 50 iterations,
  per-device vs run 3 (team): energy 1.39 vs 1.41 J; img_rec 0.753 vs 0.712 (target 0.75, now met); VQA 0.356 vs
  0.352 (target 0.37); SST-2 0.84 vs 0.85; MOSEI 0.78 vs 0.77; mean price 1.16 vs 1.57, still falling; expert k = 16 for
  96% of requests. Worst device deadline rate 0.999; nu = 0; no violations. mu = [0.70, 15.3, 0, 0] vs [4.32, 20.6, 0, 0]:
  mu_img_rec levelled off at about 0.75 from iteration 250, mu_vqa still rising.
- Takeaway: per-device credit meets img_rec and moves the price the right way at the same energy, but VQA still misses
  in 1000 iterations. One seed only.

## 2026-12-16: runs 4 and 5, more exploration (`runs/20261216-1435_moe-1k-vqa037-etaI1-{ent,stdmin}`, tmux `rl-ent`, `rl-stdmin`)
- Same as run 3 (moe_vqa037.yaml, eta_I 1.0, seed 0) plus: run 4 `ppo.c_ent=0.01` (entropy bonus); run 5
  `net.log_std_min=-2.0` (Gaussian heads keep std >= 0.135 in pre-squash space). Started 14:35 EST, in parallel.
- Goal: keep the price head exploring so the policy can find lambda ~ 1, where the all-out baseline meets both targets.
- I forgot `ppo.N_iter=1000`, so both ran toward 2000; I stopped them by hand at iteration 1220 (22:30 EST). Numbers
  below are the mean of iterations 951-1000 (iteration 1000 at 6 h 31 min; about 4 GB GPU each).
  Run 4 (entropy bonus) / run 5 (std floor): energy 1.89 / 1.37 J; img_rec 0.77 / 0.71 vs 0.75; VQA 0.347 / 0.335
  vs 0.37; SST-2 0.83 / 0.85; MOSEI 0.77 / 0.78; mean price 1.88 / 1.81; worst device deadline rate 0.933 / 0.999
  (targets 0.85-0.95; in run 4 device 2 sits at its 0.95 target, nu_2 = 0.74). Violations of (c3)-(c8): 0.
  mu (img_rec, VQA, SST-2, MOSEI) run 4 [0.43, 20.4, 0, 0], run 5 [6.6, 28.5, 0, 0]; still rising. Entropy 17.5 / -3.1.
- Run 4's policy became almost random (entropy 7.8 -> 17.5): expert use spread evenly, power up, energy up 40%, and
  img_rec met its target, but VQA did not move. Run 5 behaved like run 3. Iterations 1001-1220 changed nothing.
- Takeaway: exploration is not the bottleneck. Even with mu_vqa 20-34 the mean price stays near 1.8, so the learner does
  not see that a lower price raises VQA. Likely cause: the VQA signal is weak (0/1 correctness; about +0.016 accuracy
  per unit of price) and the accuracy advantage is one team value shared by all 10 devices, so one device's own price
  barely shows in it.

## 2026-12-16: runs 2 and 3, reachable VQA target 0.37 (`runs/20261216-0707_moe-1k-vqa037`, `..._moe-1k-vqa037-etaI1`)
- `python -m RL.train --config RL/configs/moe_vqa037.yaml --out <run> --set run.name=<name> [pid.eta_I=1.0]` (moe_rl),
  seed 0, 1000 iterations, in parallel in tmux `rl-vqa037` and `rl-vqa037-etaI1`. 7 h 18 min and 6 h 34 min (15-40 s per
  iteration: the shared GPU was busier than in run 1), about 4 GB GPU each.
- Mean of the last 50 iterations (run 2 eta_I 0.1 / run 3 eta_I 1.0):
  energy 1.32 / 1.41 J; img_rec 0.70 / 0.71 vs 0.75; VQA 0.327 / 0.352 vs 0.37; SST-2 0.85 / 0.85 vs 0.82;
  MOSEI 0.78 / 0.77 vs 0.76; mean price 2.42 / 1.57; expert use (k 4/8/16/32) run 2 0/100/0/0%, run 3 5/11/84/0%.
  Deadlines: worst device 0.997-0.999 vs 1 - eps_u; nu = 0; violations of (c3)-(c8): 0.
- Final multipliers mu (img_rec, VQA, SST-2, MOSEI): run 2 [0.68, 3.37, 0, 0], run 3 [4.32, 20.56, 0, 0]; both still rising.
  Entropy at the end -8.1 / -5.0 (7.8 at the start).
- Faster multipliers (run 3) pushed the policy to a lower price and the k = 16 expert, which raised VQA from 0.33 to 0.35,
  but it still misses both targets. The fixed all-out policy at lambda = 1 reaches VQA 0.372 and img_rec 0.81 for 1.42 J,
  about the energy run 3 uses, so a feasible policy exists and the learner is stuck: the price head stopped exploring
  (no entropy bonus, log-std floor -5) before the multipliers grew. Runs 4 and 5 test two fixes.

## 2026-12-16: first long RL run on the live model (`runs/20261216-0416_moe-1k`, tmux `rl-moe-1k`)
- `python -m RL.train --config RL/configs/moe.yaml --set run.name=moe-1k ppo.N_iter=1000 moe.pretrained_dir=...` (moe_rl),
  model moe_smallk_snr10_awgn_imgrec_l4_ft, default placeholders (U 10, T 20, distances 0.2-1 km), seed 0.
  1000 iterations in 2 h 48 min (about 10 s per iteration after the speed-ups), 4 GB GPU, 24 GB RAM.
- Energy per trajectory 1.89 J (iteration 1) -> 1.33 J (by iteration 120, flat after). 98% of it is encoder compute;
  the policy raised the prices to about 2.3 and moved to the k = 8 expert (83% of requests).
- Quality at the end vs target: img_rec 0.71 / 0.75, VQA 0.34 / 0.40, SST-2 0.84 / 0.82, MOSEI 0.81 / 0.76.
  Deadlines: all devices at 0.995-1.0 vs 1 - eps_u 0.85-0.95; nu = 0. Violations of (c3)-(c8): 0.
- Multipliers at the end: mu = [0.57, 5.39, 0, 0] (img_rec, VQA, SST-2, MOSEI), still rising linearly; policy entropy
  collapsed (7.8 -> -6.6), so it no longer explored lower prices.
- Fixed baselines (`python -m RL.analysis.baselines`, eval pool, 3 x 32 trajectories): all-out max quality (largest
  admissible expert, P_adm, equal shares) at lambda = -2 / 0 / 0.5 / 1 / 2: VQA 0.377 / 0.400 / 0.385 / 0.372 / 0.356,
  img_rec 0.81, energy 2.51 / 1.97 / 1.49 / 1.42 / 1.40 J. Min energy (lambda_max, smallest expert, p_min): 1.30 J,
  img_rec 0.24, VQA 0.06.
- Takeaway: the VQA target 0.40 equals the best any policy can reach, so mu_vqa can never settle. Runs 2 and 3 use 0.37.

## 2026-12-16: img_rec from ViT block 4, fine-tune (`runs/20261215-2207_ft-imgrec-l4`, tmux `rl-ft-imgrec-l4`)
- Probe first (`python -m RL.analysis.imgrec_probe`, `runs/analysis/imgrec_probe.json`): reconstruction from frozen ViT
  features, 4000 train / 1000 test CIFAR-10 images, no MoE, no channel. Test PSNR linear / MLP head: block 2 31.4/37.8,
  block 4 26.0/31.6, block 6 17.3/25.7, block 8 14.4/22.0, block 12 (used before) 13.0/15.2 dB. The last layer was the limit.
- From `pretrained/`: `python -u main.py --config configs/smallk_snr10_awgn_imgrec_l4_ft.yaml` (moe_env), seed 2027. Init from
  moe_smallk_snr10_awgn_imgrec (non-strict: new img_rec projection from ViT block 4 and MLP head 768-1536-768 start fresh),
  img_rec_loss_weight 10, task probs img_rec/vqa/txt_cls/vid_cls 0.50/0.38/0.05/0.07, 20 x 1000 steps, lr 5e-5 (5% warmup,
  cosine to 10%), same channel setup (k_j 4/8/16/32, 10 dB AWGN, frozen BERT/ViT). 56.1M trainable. 2 h 10 min on the shared
  GPU, 8.9 GB with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
- Log: `pretrained/log/moe_smallk_snr10_awgn_imgrec_l4_ft_20261216_004628.log`.
- Checkpoint: `pretrained/checkpoints/moe_smallk_snr10_awgn_imgrec_l4_ft_20261216_004648.pth` (+ `.config.json`).
- Training eval at 10 dB: img_rec PSNR 28.28 dB (was 18.06), VQA 42.58%, SST-2 84.76%, MOSEI 78.15%.
- `eval_checkpoint --batches 60`, `eval_snr_k_lam.json` in the run folder. img_rec SSIM at -10 / -5 / 0 / 5 / 10 / 20 dB:
  k4 0.24/0.33/0.48/0.67/0.79/0.86, k8 0.34/0.44/0.59/0.74/0.82/0.87, k16 0.42/0.53/0.67/0.78/0.84/0.87,
  k32 0.48/0.60/0.72/0.81/0.85/0.87. PSNR at 0 dB: 16.7/20.0/22.8/24.9 dB (k4..k32); at 20 dB 29.7-30.7 dB.
- VQA 0.43-0.44 from 5 dB up, 0.36-0.41 at 0 dB (k4..k32), 0.24-0.27 at -5. SST-2 0.85 from -5 dB up; at -15 dB k4 0.71,
  k32 0.84. MOSEI 0.78 from -5 dB up; at -10 dB k4 0.30, k16 0.60, k32 0.74 (0.29 = all negative below).
- Prices (10 dB, lambda -4 / 0 / +4): img_rec k32 SSIM 0.845/0.852/0.838, VQA k16 0.42/0.44/0.38, SST-2 and MOSEI flat;
  FFN workload 3.7/2.3/0.9 GMACs.
- Takeaway: img_rec now has a wide, smooth range that depends on both SNR and k_j, and the larger experts help every task at
  low SNR. img_rec runs only 4 of the 12 ViT blocks, so its embedder cost is a third of VQA's.

## 2026-12-15: pretraining from scratch with img_rec added (`runs/20261215-1322_pretrain-smallk-imgrec`, tmux `rl-pretrain-imgrec`)
- From `pretrained/`: `python -u main.py --config configs/smallk_snr10_awgn_imgrec.yaml` (moe_env), seed 2026. Same setup as
  the 3-task run below (k_j = 4/8/16/32, fixed 10 dB AWGN, frozen BERT/ViT, 60 x 1000 steps) plus img_rec (CIFAR-10).
  Tasks img_rec/vqa/txt_cls/vid_cls with probs 0.1226/0.7524/0.0500/0.0750 (6-task probs renormalized by 0.840), n_tasks 4,
  PSNR peak 2.0 (images in [-1, 1]). 53.7M trainable / 249.6M total. 7 h 47 min because the GPU was shared at 100%
  (2 min per epoch alone, up to 12 with others); 12.0 GB GPU memory.
- Log: `pretrained/log/moe_smallk_snr10_awgn_imgrec_20261215_133944.log`.
- Checkpoint: `pretrained/checkpoints/moe_smallk_snr10_awgn_imgrec_20261215_134005.pth`, with `.config.json` next to it.
- Training eval at 10 dB: VQA 41.02%, SST-2 82.58%, MOSEI 77.82%, img_rec PSNR 18.06 dB (18.34 at epoch 55).
- `python -m RL.analysis.eval_checkpoint ... --batches 60` (3840 img_rec / 3840 VQA / 872 SST-2 / 3840 MOSEI), output
  `eval_snr_k_lam.json`. img_rec score = SSIM. SSIM at -10 / -5 / 0 / 5 / 10 / 20 dB:
  k4 0.18/0.24/0.33/0.43/0.48/0.52, k8 0.19/0.25/0.34/0.43/0.48/0.51, k16 0.20/0.26/0.35/0.44/0.50/0.54,
  k32 0.20/0.26/0.36/0.46/0.53/0.57; PSNR k4 13.0 -> 18.3 dB, k32 14.6 -> 18.9 dB. Smooth in SNR and monotone in k_j.
- VQA k8 0.07/0.28/0.38/0.41/0.41/0.41 (k32 0.05/0.31/0.39/0.40/0.40/0.40). SST-2 0.81-0.83 from -10 dB up (0.68-0.77 at
  -20). MOSEI 0.78 from -10 dB up; k4/k8 fall to 0.57/0.47 at -15 dB, k32 stays 0.78.
- Prices (10 dB, lambda -4 / 0 / +4): img_rec k32 SSIM 0.524/0.527/0.507, VQA k8 0.385/0.410/0.360; FFN workload
  3.7/2.3/0.9 GMACs (img_rec).
- Takeaway: img_rec gives the smooth, k_j-monotone quality curve that the classification tasks lack. Its ceiling is low
  (SSIM 0.57, PSNR 19 dB): frozen ViT features, a linear patch head and only 12% of the training steps.

## 2026-12-15: why SST-2 and MOSEI are flat in SNR (no training)
- Script: `python -m RL.analysis.flat_tasks_probe <checkpoint> 80` (872 SST-2 / 4643 MOSEI test requests), on
  moe_smallk_snr10_awgn and moe_248M.
- No leak around the channel: with the features shuffled across the batch (own pad mask kept) accuracy falls to
  chance (SST-2 0.51-0.53, MOSEI 0.60 = 0.71^2 + 0.29^2); length vs label correlation 0.02.
- The channel does carry the label, it just needs very few bits: accuracy reaches the prior only at very low SNR.
  smallk, k4 / k32: SST-2 0.83 / 0.84 at 0 dB, 0.56 / 0.84 at -10, 0.49 / 0.74 at -20; MOSEI 0.79 / 0.79 at -20,
  0.60 / 0.78 at -30, 0.48 / 0.71 at -40. Shannon: 1 bit over n complex symbols needs SNR about ln2/n, i.e.
  -21 dB (SST-2, 23 tokens x 4) to -38 dB (MOSEI, 150 positions x 32); the cliffs sit about 10 dB above that.
- The ceilings (SST-2 0.84 with frozen BERT, MOSEI 0.79 with the GloVe/FACET/COVAREP features) come from the
  semantic encoder, not the channel. MOSEI also transmits its padded positions (150 sent, 74 valid on average).

## 2026-12-15: pretraining from scratch, smaller k_j, fixed 10 dB AWGN (`runs/20261215-0649_pretrain-smallk`, tmux `rl-pretrain-smallk`)
- From `pretrained/`: `python -u main.py --config configs/smallk_snr10_awgn.yaml` (moe_env), seed 2026, 60 epochs x 1000
  steps, 2 h 9 min, peak GPU 10.9 GB. k_j = 4/8/16/32 (channel dims 8/16/32/64), SNR fixed at 10 dB AWGN for training and
  eval, every BERT and ViT layer frozen (projections and MOSEI projectors trainable), no random prices. 53.1M trainable /
  249.0M total parameters. Everything else as moe_248M.
- Log: `pretrained/log/moe_smallk_snr10_awgn_20261215_064928.log`.
- Checkpoint: `pretrained/checkpoints/moe_smallk_snr10_awgn_20261215_064941.pth` (interim ep5..ep60 in the run folder).
- Training eval at 10 dB (random expert per batch): VQA 40.53%, SST-2 83.74%, MOSEI 78.92% (moe_248M: 43.04 / 87.30 / 79.68).
  VQA was still rising slowly (40.23% at epoch 55).
- `python -m RL.analysis.eval_checkpoint` (6400 VQA / 872 SST-2 / 4643 MOSEI test requests, per-sample AWGN SNR),
  output `eval_snr_k_lam.json` in the run folder. Accuracy at lambda = 0, -10 / -5 / 0 / 5 / 10 / 20 dB:
  VQA k4 0.00/0.11/0.33/0.40/0.41/0.41, k8 0.00/0.23/0.37/0.40/0.41/0.41, k16 0.01/0.18/0.34/0.39/0.40/0.40,
  k32 0.01/0.10/0.35/0.38/0.39/0.39. SST-2 at -15 / -10 dB: k4 0.49/0.57, k8 0.82/0.84, k16 0.67/0.82, k32 0.83/0.84;
  0.83-0.84 from -5 dB up. MOSEI 0.77-0.79 at every SNR and k.
- Prices (10 dB), VQA accuracy at lambda -4 / -2 / 0 / 2 / 4 for k8: 0.35/0.39/0.41/0.37/0.35; encoder FFN workload
  3.84/3.82/2.37/0.97/0.96 GMACs. SST-2 0.84 -> 0.80-0.83 at lambda = 4; MOSEI flat.
- Takeaway: quality now depends on SNR (VQA falls below 5 dB and is useless at -10 dB) and on the price. But a larger
  k_j does not give higher quality: k32 is the worst for VQA at every SNR, and SST-2 is not monotone in k.

## 2026-12-15: fine-tune with smaller k_j (`runs/20261215-0233_ft-smallk`, tmux `rl-ft-smallk`)
- `python -m RL.finetune --config RL/configs/finetune_smallk.yaml`: from moe_248M, k_j = 4/8/16/32, embedders frozen,
  random prices, per-sample SNR curriculum down to -15 dB, 15 epochs x 1000 steps, seed 0. 87 min, peak GPU 7.7 GB.
- Checkpoint: `runs/20261215-0233_ft-smallk/checkpoints/moe_smallk_final.pth` (also ep003..ep015).
- Final eval (1280 VQA / 872 SST-2 / 1280 MOSEI test requests, lambda = 0), accuracy at -15 / -10 / -5 / 0 / 20 dB:
  VQA j0 0.26/0.39/0.41/0.42/0.41, j1 0.33/0.41/0.42/0.43/0.43, j2 0.41/0.42/0.42/0.43/0.42, j3 0.42/0.43/0.43/0.43/0.43.
  SST-2 0.84-0.87 everywhere (j0 0.84 at -15 dB). MOSEI 0.80 everywhere (up from 0.75-0.78).
- Prices: VQA at 10 dB, j3: 0.427 at lambda = -4, 0.424 at +4 (before the fine-tune: 0.45 vs 0.49 at 0).
- Takeaway: the cliff moved up only about 5-10 dB and only for the smallest expert. The model again became
  robust over the SNR range it was trained on, and the random-price training made it robust to the prices.

## 2026-12-15: why the model is robust to noise, and the energy breakdown (no training)
- Script: `python -m RL.analysis.snr_robustness` (moe_tiny pools, 256 requests per task), output `runs/analysis_snr.json`;
  energy breakdown and FLOP-counter check inline (numbers in `docs/rl_code.md`).
- Transmitted symbols are low-rank: 90% of the energy in 5-12 of 96-384 real dims per token (participation rank
  2.4-5.9). Head attention pools over about 20 (VQA, SST-2) or 100 (MOSEI) effective tokens. Together about
  25-35 dB of processing gain, so accuracy only drops below -15 dB.
- Label priors: VQA "no" 20.7%, SST-2 50%, MOSEI test 71% positive (model 0.75).
- ViT-B/16 embedder 17.0 GMACs measured (analytic 17.7); it is 79% of device compute for VQA and SST-2, 6% for MOSEI.
  At 2 pJ/MAC: VQA embedder 36.6 mJ, MoE 9.6 mJ at lambda = 0, transmit 0.005-3.9 mJ.

## 2026-12-15: MoE backend sensitivity check (no training)
- Script: inline check with `RL/backends/moe.py`, small pools (`RL/configs/moe_tiny.yaml`), 256-384 requests
  per task, lambda = 0 unless stated.
- At lambda = 0 the RL encoder matches the pretrained blocks exactly (max diff 0.0, all tasks).
- Accuracy vs SNR (j = 0 / j = 3): VQA 0.47/0.47 at +10 dB, 0.45/0.47 at -10, 0.44/0.45 at -15, 0.37/0.44
  at -20, 0.20/0.25 at -30. SST-2 0.86 flat down to -15 dB, 0.65/0.76 at -30. MOSEI 0.74-0.76 flat down to
  -20 dB, 0.71/0.75 at -30.
- Accuracy vs price (VQA, 5 dB): 0.45 at lambda = -4, 0.49 at 0, 0.45 at +4. FFN workload 3.83 / 2.36 / 0.96 GMACs.
- Takeaway: with the placeholder channel (SNR mostly > -10 dB) only the prices affect quality. See
  `docs/rl_code.md`, Findings.

## 2026-12-15: surrogate smoke test of the RL code
- Run: `runs/20261215-0012_surr-smoke` (tmux `rl-surr-smoke`), `RL/configs/default.yaml`, backend surrogate,
  300 iterations, N_traj 32, U 10, T 20, seed 0, CPU only (GPU 0 GB), 270 s.
- Energy per trajectory 10.04 J (first 20 iterations) -> 9.40 J (last 50), about -6%.
- Quality (last 50 iterations) VQA 0.378 vs 0.40, SST-2 0.838 vs 0.84, MOSEI 0.746 vs 0.76: slightly below the
  targets, and mu_vqa was rising (0.24 at the end), so the run was stopped before the multipliers settled.
- Deadlines: all 10 devices above 1 - eps_u (lowest rate 0.997); nu = 0. Constraint violations (c3)-(c8): 0.
- Policy moved toward higher prices (mean lambda 0 -> 1.4), the smallest expert (j = 0 in 75% of requests) and
  lower power. The surrogate is synthetic, so these numbers only show that the pipeline learns.

## 2026-12-10: MoE SemCom pretraining, rerun (`fixedconfig`)
- Log: `pretrained/log/moe_60M_fixedconfig_20261210_153128.log`
- Model: `MoE_SemCom`, 3 tasks, 60 epochs, 82.1M trainable / 249.0M total parameters.
- Final eval: VQA 43.04%, SST-2 87.30%, MOSEI 79.68%.
- Checkpoint: `pretrained/checkpoints/moe_248M.pth` (confirmed by Duc). This is the checkpoint to use for RL.

## 2026-12-10: MoE SemCom pretraining
- Log: `pretrained/log/moe_60M_20261210_052612.log`
- Final eval: VQA 44.13%, SST-2 88.47%, MOSEI 77.18%.
- Checkpoint: `pretrained/checkpoints/moe_60M_20261210_122337.pth` (by elimination, since moe_248M.pth is from the rerun).
