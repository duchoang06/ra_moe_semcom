# CLAUDE.md

Resource allocation (RA) for an MoE-based multimodal, multi-task semantic communication
(SemCom) system. Target venue: IEEE (Wireless) Communications Letters. Stage 1 (pretraining
the MoE SemCom model) is done. Stage 2 is the RA / RL work, which goes in `RL/`.

## How this project is worked on

- Planning, modeling and paper writing happen in a Claude app project. Coding and running
  happen on this Linux server, driven by Claude Code (over Remote Control in tmux, or from VS Code).
- The system model and problem formulation decided in the app are kept in `docs/system_model.md`.
  Before writing RL code, read that file. When it changes, update the doc in the same commit.
- Record every run (command, config, checkpoint, headline result) in `docs/experiments.md`.

## Environment

```bash
source ~/duc_sr/envs/moe_env/bin/activate   # Python 3.12, torch 2.12 (cu130), transformers 5.8
```
- Do not use the system python3 or the conda envs, because neither has the project's packages.
- No RL library is installed yet (no gymnasium or stable-baselines3). Ask before installing
  packages into `moe_env`.

## GPU: shared machine

- There is one RTX PRO 6000 Blackwell (96 GB). Other users' vLLM servers usually hold about 57 GB
  and run at 100% utilization. **Never kill or disturb processes you did not start.**
- Before launching a job, check free memory with `nvidia-smi`. Keep jobs well under the free memory.
- Run long jobs detached and log to a file:
  `nohup python -u main.py > ./log/<name>_$(date +%Y%m%d_%H%M%S).log 2>&1 &`
  or use a named tmux session. Report the PID and the log path.

## Layout

```
pretrained/            Stage 1: MoE SemCom model (run scripts from inside this folder: paths are relative)
  main.py              training entry point (curriculum over SNR/fading, AdamW + warmup/cosine)
  config.py            RunConfig (tasks, batch, epochs, channel) and ModelConfig (architecture, loss weights)
  semcom_models.py     MoE_SemCom (current model), MoAMoH_SemCom (older), encoders/decoders, channel routers
  base_models.py       embedders (BERT/ViT/MOSEI), task heads, Attention, HeteroMoEFFN, other MoE variants
  wireless_utils.py    ComplexWirelessChannel (power norm, AWGN/Rayleigh/Rician, ZF equalization)
  dataset.py           VQAv2, SST-2, MOSEI, CIFAR-10 datasets, collates, multi-task batcher
  train_test_utils.py  train_step / eval_step / eval_epoch
  utils.py             losses, channel-expert builder, helpers
  data/                (53 GB, gitignored) cifar-10, vqav2, mosei_senti_data.pkl
  checkpoints/         (gitignored) moe_248M.pth, moe_60M_20261210_122337.pth
  log/                 training logs (tracked)
RL/                    Stage 2: resource allocation / RL code (empty so far)
docs/                  project docs (see docs/README.md)
```

For architecture details and the knobs that matter for RA, see `docs/code_overview.md`.

## Conventions

- Keep `pretrained/` stable. RL code imports from it. Do not change the model in a way that
  breaks loading the existing checkpoints unless you have been asked to.
- Data, checkpoints and big outputs stay out of git (see `.gitignore`). Logs in `log/` are tracked.
- Work on a branch and commit in small steps. Do not push to `main` without the owner's approval.
