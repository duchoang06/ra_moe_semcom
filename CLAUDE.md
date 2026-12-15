# CLAUDE.md

Resource allocation (RA) for an MoE-based multimodal, multi-task semantic communication
(SemCom) system. Target venue: IEEE (Wireless) Communications Letters. Stage 1 (pretraining
the MoE SemCom model) is done. Stage 2 is the RL-based RA (PID-Lagrangian MAPPO), which goes in `RL/`.

## How this project is worked on

- Planning, modeling and paper writing happen in a Claude app project. Coding and running
  happen on this Linux server, driven by Claude Code (over Remote Control in tmux, or from VS Code).
- **Read `docs/spec.md` before writing any RL code.** It is the implementation spec of the paper
  model. Paper drafts go in `docs/paper/`. If the code, the spec and the paper disagree, stop and ask Duc.
- Use the paper's symbols in code names and comments (`lam`, `E_sp`, `b_fl`, `e_min`, `mu`, `nu`)
  so code and paper can be checked against each other.
- Record every run in `docs/experiments.md`.

## Docs

- `docs/spec.md`: implementation spec (setting, decisions, environment step, problem, RL method)
- `docs/code_overview.md`: how `pretrained/` works, and the **Gaps vs spec** section
- `docs/server_setup.md`: environment, GPU and how to launch jobs
- `docs/experiments.md`: log of runs and results
- `docs/rl_code.md`: the RL code in `RL/`, how to run it, choices not fixed by the paper, first findings

## Environment

```bash
source ~/duc_sr/envs/moe_env/bin/activate   # Python 3.12, torch 2.12 (cu130), transformers 5.8
```
- Stage 2 (RL) uses `source ~/duc_sr/envs/moe_rl/bin/activate`: the same packages as `moe_env` plus
  tensorboard and pytest (list in `RL/requirements_moe_rl.txt`). Stage 1 uses `moe_env`.
- Use these two venvs only. Do not create new envs. Ask Duc before any `pip install`.
- Write the RL in **plain PyTorch, with no RL library and no gymnasium**. The spec needs per-device PPO
  ratios, masked and conditional action heads, and PID multipliers, which off-the-shelf libraries don't fit.

## GPU: shared machine

- There is one RTX PRO 6000 Blackwell (96 GB). Other users' vLLM servers usually hold about 57 GB
  and run at 100% utilization. **Never kill, renice or otherwise touch processes we did not start.**
- Check `nvidia-smi` before launching. Keep our total GPU memory **under about 35 GB** unless Duc says
  otherwise, and report what a run uses.
- Test on a tiny config (few steps, small U and T) before any long run.

## Running jobs

- Run long jobs detached, in a named tmux session:
  ```bash
  mkdir -p runs/<YYYYMMDD-HHMM>_<short-name>
  tmux new -d -s rl-<short-name> '<command> 2>&1 | tee runs/<YYYYMMDD-HHMM>_<short-name>/train.log'
  ```
- Each run folder `runs/<YYYYMMDD-HHMM>_<short-name>/` holds a copy of the config, the log, the metrics
  (CSV or TensorBoard) and the checkpoints. `runs/` is gitignored.
- Put every hyperparameter in a config file and never hard-code one (U, T, B, F, N0, k_j, Q_t^min,
  eps_u, battery sizes, PPO settings). Set and log the seeds.
- Pretraining in `pretrained/` uses relative paths, so run it from inside that folder
  (`nohup python -u main.py > ./log/<name>_$(date +%Y%m%d_%H%M%S).log 2>&1 &`).

## Reporting a run

Give the run folder, the tmux session name, the GPU memory used and the key numbers: return, total
energy, per-task quality vs Q_t^min, per-device deadline rate vs 1 - eps_u, and the final multipliers
mu and nu. **Explain results in plain, easy language:** what happened, whether it is good, and what to try next.

## Layout

```
pretrained/            Stage 1 MoE SemCom model. In stage 2 it is the environment's model
  main.py              training entry point (curriculum over SNR/fading, AdamW + warmup/cosine)
  config.py            RunConfig (tasks, batch, epochs, channel) and ModelConfig (architecture, loss weights)
  semcom_models.py     MoE_SemCom (current model), encoders/decoders, channel-width router
  base_models.py       embedders (BERT/ViT/MOSEI), task heads, Attention, HeteroMoEFFN
  wireless_utils.py    ComplexWirelessChannel (power norm, AWGN/Rayleigh/Rician, ZF equalization)
  dataset.py           VQAv2, SST-2, MOSEI, CIFAR-10 datasets, collates, multi-task batcher
  train_test_utils.py  train_step / eval_step / eval_epoch
  data/  checkpoints/  log/   (datasets 53 GB, checkpoints, training logs)
RL/                    Stage 2: RL resource allocation (new code goes here)
  train.py evaluate.py  entry points (python -m RL.train --config RL/configs/<name>.yaml)
  env.py system.py      vectorized environment and system model (energy, delay, reserve, floors)
  networks.py ppo.py    set-attention actor/critic, feasible action mapping, GAE, PPO, PID
  backends/             surrogate (fast stand-in) and moe (live frozen pretrained model)
  configs/ tests/       YAML configs (default, tiny, moe, moe_tiny) and unit tests
docs/                  spec, code overview, server setup, experiments, paper/ drafts
runs/                  per-run outputs (gitignored)
```

## Rules for code and data

- `pretrained/` is the environment's model. Change it only when the task asks for it, and do not
  break loading of the existing checkpoints. New code goes in `RL/`.
- `data/`, `checkpoints/` and `log/`: never delete or overwrite anything there. New checkpoints get
  new names. Data and checkpoints are never committed. The existing pretraining logs are tracked on purpose.

## Git

- Use one branch per task (`rl/<topic>`) and make small, clear commits.
- Never push to `main`, merge into it or rewrite history unless Duc asks.
- Keep `.claude/`, `runs/`, data and checkpoints out of commits.
