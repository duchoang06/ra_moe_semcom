# Code overview: pretrained MoE SemCom (`pretrained/`)

## Pipeline (`MoE_SemCom.forward`, `semcom_models.py`)

```
inputs (vision / text / audio tokens)
  -> SemanticEncoder: modality embedders + pos/task/modality embeddings
                      -> n_layers x Block(MHSA -> HeteroMoEFFN)          [B, T, 768]
  -> channel router: picks ONE channel expert (output width) per forward pass
  -> ChannelEncoder expert e: 768 -> d_e                                  [B, T, d_e]
  -> ComplexWirelessChannel: pair reals into complex symbols, normalize power per sample,
                             block fading h (one per sample), AWGN at the given SNR, ZF equalization
  -> ChannelDecoder expert e: d_e -> 768
  -> SimpleSemanticDecoder: a light per-task head only (attention pooling + MLP); no shared decoder
```

The forward pass returns `logits`, `aux_losses`, `router_logits` (the semantic-encoder FFN-MoE
routers, `[n_layers, B, T, E]`) and `symbol_counts` (`seq_len`, `channel_dim`,
`total_real_symbols`, `total_complex_symbols` per sample).

## Configuration (`config.py`)

- **Tasks** (current 3-task setup): `vqa` (VQAv2, 3129 answers), `txt_cls` (SST-2), `vid_cls`
  (CMU-MOSEI binary sentiment). Sampling probabilities are 0.858 / 0.057 / 0.085. `img_cls`,
  `img_rec` (CIFAR-10) and `txt_rec` are coded but turned off.
- **Model:** d_model 768, 4 encoder layers, 12 heads. `n_layers_decoder`=8 only applies to the unused
  `SemanticDecoder`, not to `MoE_SemCom`.
- **Semantic-encoder MoE (`HeteroMoEFFN`):** 4 heterogeneous FFN experts with hidden sizes
  [256, 512, 1024, 2048] and top-2 routing per token. It has a Switch-style load-balancing loss.
- **Channel experts:** `channel_router_dims` = [d/8, d/6, d/4, d/2] = **[96, 128, 192, 384]**
  real dims per token, so each token costs 48, 64, 96 or 192 complex symbols. Each expert has a
  parameter budget of about `channel_para_multiply * d^2`, and narrower widths are given more depth
  (`utils.build_channel_expert`).
- **Channel:** `ComplexWirelessChannel` supports `none` (AWGN), `rayleigh` and `rician` (K=3)
  fading, with unit average power per sample.

## Channel routers

- `UniformRandomChannelRouter` (used by `MoE_SemCom`) picks a width uniformly at random
  during training, so every width is trained. Pass `channel_expert_idx=i` to force width i.
  This is the hook for resource allocation: an external policy can pick the width per user,
  task or SNR.
- `SharedSNRTaskRouter` (used by the older `MoAMoH_SemCom`, not by the checkpoints) is a learned Gumbel-softmax router
  that takes the SNR embedding and the task embedding, with a bandwidth-cost penalty.

## Training (`main.py`)

- 60 epochs x 1000 steps, batch size 64, AdamW (lr 1e-4, wd 0.1). The schedule is 10% linear
  warmup, then cosine decay to 0.5x.
- **Channel curriculum:**
  - First 20% of epochs: AWGN, SNR drawn from U(15, 18).
  - 20% to 50%: AWGN, and the lower SNR bound falls from 15 to about 4 dB.
  - Last 50%: SNR drawn from U(-8, 18), with Rayleigh or Rician fading picked at random each epoch.
- One SNR is drawn per batch. The model is evaluated every 5 epochs and the final state_dict is
  saved to `checkpoints/`.
- Model size: 82.1M trainable parameters and 249.0M total (the BERT/ViT backbones are mostly frozen).

## Knobs RA can act on

| Knob | Where it lives |
|---|---|
| Channel width per transmission (bandwidth / symbol count) | `channel_expert_idx` in `MoE_SemCom.forward` |
| SNR (transmit power / channel gain) | `snr` argument |
| Fading type | `fading` argument |
| Task mix / arrivals | `RunConfig.task_selection` and `sample_task_probs` |
| Expert compute (FFN top-k, which experts) | `HeteroMoEFFN` (`hmoe_topk`) |

To fill the performance lookup table that RL needs, evaluate
`accuracy(task, width, SNR, fading)` on the frozen checkpoint.

## Gaps vs spec

This is a read-only check of `pretrained/` against `docs/spec.md` §7. Both checkpoints
(`moe_248M.pth`, `moe_60M_20261210_122337.pth`) have the `MoE_SemCom` layout: no
channel-router parameters, 4 FFN experts per layer, 4 channel-encoder experts and no `shared_decoder`.

**(a) Price lambda / cost-penalized top-K: not supported yet. Widths are heterogeneous.**
- `HeteroMoEFFN` (`pretrained/base_models.py:574`) takes a softmax over router logits, then
  plain `torch.topk(probs, K)` (`base_models.py:608`), and renormalizes the gates over the K picks.
  It has no price term, and ties go to whatever `torch.topk` returns, not to the smaller expert.
  Training used only the Switch-style load-balancing loss (`base_models.py:617`).
- It is used in every encoder layer: `Block` = `Attention` + `HeteroMoEFFN` (`base_models.py:747`),
  with L = 4 layers (`pretrained/config.py:41`).
- Expert hidden widths are the same in every layer: h = [256, 512, 1024, 2048], already
  sorted small to large (`config.py:138`), with K = 2 and E = 4 (`config.py:95`).
  So h~ = [0.125, 0.25, 0.5, 1] and the spec's price range is **lambda_min = -4, lambda_max = +4**.
- The change needed: score = probs - lam[l] * h~, take the top-K of the score with ties going to
  the smaller expert, and renormalize `probs` over the picks. It is a few lines inside
  `HeteroMoEFFN.forward`, and lam = 0 reproduces the current behaviour. As the spec says, the router
  never saw lam != 0, so plan a short fine-tune with random lam.
- The attention is plain MHSA (`Attention`, `base_models.py:465`), not MoH, so |E_l| in the
  workload formula is only the FFN router (E = 4).

**(b) Compression experts: yes, 4 of them, with k_j = [48, 64, 96, 192] complex symbols per token.**
- `channel_router_dims` = [96, 128, 192, 384] real dims (`config.py:140`). The channel pairs
  consecutive reals into complex symbols (`pretrained/wireless_utils.py:114-115`), so
  k_j = d_j / 2 = [48, 64, 96, 192].
- Encoder and decoder experts are built by `build_channel_expert` (`pretrained/utils.py:325`).
  Narrower widths get more depth, and every expert has the same parameter budget.
- Expert choice during training: `UniformRandomChannelRouter` (`pretrained/semcom_models.py:516`)
  draws one j uniformly **per batch**. It is not tied to SNR or task, which matches the spec.
  `MoE_SemCom.forward(..., channel_expert_idx=j)` forces j (`semcom_models.py:554`, `:570`).
- Gap: j is one value for the whole batch (`ChannelEncoder` takes `argmax(route_weights)[0]`,
  `semcom_models.py:370`). Giving each device its own j_u means grouping requests by j or calling
  once per j.
- Note: eval (`pretrained/train_test_utils.py:162`) passes no j, SNR or fading, so the logged
  accuracies are at **AWGN, 15 dB, random j**. They are not per-j numbers.
- All T tokens are transmitted, padding included (padded to the batch max length,
  `pretrained/dataset.py:71`). Vision always gives 197 tokens. N_u in the spec should count
  transmitted tokens.

**(c) The semantic decoder is not shared across tasks. Only the channel decoder is.**
- `MoE_SemCom` uses `SimpleSemanticDecoder` (`semcom_models.py:409`, `:548`), which sends the
  channel-decoded tokens straight to one head per task (`semcom_models.py:426`, `:437`). The heads
  are attention pooling plus an MLP (`base_models.py:189` TextClassificationHead, `:253` VQAHead,
  `:295` VideoSentimentHead).
- The shared 8-layer transformer decoder with task queries (`SemanticDecoder`,
  `semcom_models.py:440`, `:459`) exists but is unused. So W_sem is about 0 in the current model,
  and W_BS is mostly w_dec_j plus the head.
- The semantic encoder is shared across tasks and gets a task embedding (`semcom_models.py:240`).
  The device therefore knows the task id, which fits the spec (t_u is known).

**(d) Channel and SNR: in `MoE_SemCom.forward`, between the channel encoder and decoder.**
- The call is at `semcom_models.py:576`, into `ComplexWirelessChannel.forward` (`wireless_utils.py:92`).
  Per sample: power normalization to unit average power (`wireless_utils.py:54`), one fading
  coefficient h per sample, i.e. block fading (`wireless_utils.py:62-90`), then AWGN with
  noise_std = sqrt(1/(2 snr)) per real dimension, i.e. CN(0, 1/snr) (`wireless_utils.py:128`), then
  ZF equalization with H^-1 (`wireless_utils.py:124`, `:135`). This matches the spec's
  "unit-power symbols + CN(0, 1/gamma_u) after ZF".
- SNR comes in as a Python scalar per batch (`train_test_utils.py:35`, `:47`, sampled in
  `pretrained/main.py`). Gap: the spec needs a per-device gamma_u = p_u G_u / (N0 b_u). That means
  a vector SNR [B] in the channel, or grouping by SNR.
- Since gamma_u already contains |h_u|^2, the RL environment should call the channel with
  `fading='none'` and snr = 10 log10(gamma_u). Post-ZF this gives the same noise.

**(e) Timing: no per-forward timing is logged. These are rough numbers from the per-epoch "Elapsed" lines.**
- Training: 1000 steps per epoch at batch 64 (forward + backward + optimizer + data loading) took
  about 4 to 6 minutes, i.e. **about 0.26 to 0.37 s per training step**. That is 6.2 to 6.9 h for
  60 epochs (`pretrained/log/*.log`), on a GPU shared with vLLM at 100% utilization.
- A no-grad forward is probably about 1/3 of that, roughly 0.1 s per batch of 64, but this is not
  measured. Timing a forward per (task, j) on the checkpoint is a quick test once allowed.
- Epochs with an eval (every 5th) take about 1.5 min longer. Eval is 1000 batches over the 3 tasks.
