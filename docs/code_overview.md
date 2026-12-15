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
  -> SimpleSemanticDecoder: shared transformer decoder with task queries -> task head
```

The forward pass returns `logits`, `aux_losses`, `router_logits` (the semantic-encoder FFN-MoE
routers, `[n_layers, B, T, E]`) and `symbol_counts` (`seq_len`, `channel_dim`,
`total_real_symbols`, `total_complex_symbols` per sample).

## Configuration (`config.py`)

- **Tasks** (current 3-task setup): `vqa` (VQAv2, 3129 answers), `txt_cls` (SST-2), `vid_cls`
  (CMU-MOSEI binary sentiment). Sampling probabilities are 0.858 / 0.057 / 0.085. `img_cls`,
  `img_rec` (CIFAR-10) and `txt_rec` are coded but turned off.
- **Model:** d_model 768, 4 encoder layers, 12 heads. The decoder has 8 layers and 12 heads.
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
- `SharedSNRTaskRouter` (used by the older `MoAMoH_SemCom`) is a learned Gumbel-softmax router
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
