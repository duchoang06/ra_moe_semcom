# Experiment log

Newest first. One entry per run: date, command/config, checkpoint, log, headline results, notes.

The pretraining eval accuracies below are at AWGN, 15 dB, with a random channel width per batch
(see code_overview.md, Gaps vs spec (b)).

## 2026-12-10: MoE SemCom pretraining, rerun (`fixedconfig`)
- Log: `pretrained/log/moe_60M_fixedconfig_20261210_153128.log`
- Model: `MoE_SemCom`, 3 tasks, 60 epochs, 82.1M trainable / 249.0M total parameters.
- Final eval: VQA 43.04%, SST-2 87.30%, MOSEI 79.68%.
- Checkpoint: `pretrained/checkpoints/moe_248M.pth` (confirmed by Duc). This is the checkpoint to use for RL.

## 2026-12-10: MoE SemCom pretraining
- Log: `pretrained/log/moe_60M_20261210_052612.log`
- Final eval: VQA 44.13%, SST-2 88.47%, MOSEI 77.18%.
- Checkpoint: `pretrained/checkpoints/moe_60M_20261210_122337.pth` (by elimination, since moe_248M.pth is from the rerun).
