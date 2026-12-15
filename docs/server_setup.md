# Server setup

## Environment

```bash
source ~/duc_sr/envs/moe_env/bin/activate
cd ~/duc_sr/ra_moe_semcom/pretrained     # scripts use relative paths (./data, ./checkpoints, ./log)
```

The venv has Python 3.12.3, torch 2.12.0+cu130 (CUDA available), transformers 5.8.1,
datasets 4.8.5, numpy 2.4.5, scipy 1.17.1, pandas 3.0.3, matplotlib 3.10.9 and nltk 3.9.4.
No RL library is installed yet.

## GPU

There is one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB). The driver is 595.112
(CUDA 13.2). The card is shared: other users' vLLM engines usually take about 57 GB and run at
100% utilization, so our jobs get about 40 GB and slower-than-nominal throughput.
Do not touch processes you did not start.

## Running jobs

```bash
# detached, with a log
nohup python -u main.py > ./log/<name>_$(date +%Y%m%d_%H%M%S).log 2>&1 &
# or in tmux
tmux new -s <job-name>      # detach: Ctrl-b d ; reattach: tmux attach -t <job-name>
# monitor
tail -f ./log/<file>.log
nvidia-smi
```

## Working from the Claude app

The tmux session `claude-rc_ducsr` runs Claude Code with Remote Control, so that work requested
in the Claude app project is coded and run here. Code reaches the app through the GitHub repo
(`duchoang06/ra_moe_semcom`).
