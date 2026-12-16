from __future__ import annotations

import argparse, dataclasses
import datetime
import math, os, random
print(f"Process ID: {os.getpid()}", flush=True)

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from utils import fix_seed
from config import ModelConfig, RunConfig
from dataset import (
    CIFAR10ImageTask, SST2TextTask, VQAv2Task, MOSEIDataset,
    collate_img, collate_text, collate_vqa, mosei_collate_fn,
    batch_to_inputs, StepBasedMultiTaskBatcher,
)
from base_models import TextEmbedder, VisionEmbedder, MoseiEmbedder
from semcom_models import MoE_SemCom
from train_test_utils import train_step, eval_epoch

# torch.autograd.set_detect_anomaly(True)  # debugging only: very slow


def _parse_value(v):
    import yaml
    return yaml.safe_load(v)


def load_configs():
    """ModelConfig / RunConfig, optionally overridden by a YAML file (sections `model:` and
    `run:`) and by `--set run.key=value` / `--set model.key=value`. With neither, the
    defaults in config.py are used, as before."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='YAML with `model:` and `run:` sections')
    ap.add_argument('--set', nargs='*', default=[], help='overrides, e.g. run.num_epochs=1')
    args = ap.parse_args()

    over = {'model': {}, 'run': {}}
    if args.config:
        import yaml
        with open(args.config) as f:
            y = yaml.safe_load(f) or {}
        unknown = set(y) - set(over)
        if unknown:
            raise ValueError(f"unknown config sections {unknown}")
        for sec in over:
            over[sec].update(y.get(sec) or {})
    for item in args.set:
        key, val = item.split('=', 1)
        sec, name = key.split('.', 1)
        over[sec][name] = _parse_value(val)

    for sec, cls in (('model', ModelConfig), ('run', RunConfig)):
        names = {f.name for f in dataclasses.fields(cls)}
        bad = set(over[sec]) - names
        if bad:
            raise ValueError(f"unknown {sec} config keys {bad}")
    return ModelConfig(**over['model']), RunConfig(**over['run']), args.config


if __name__ == "__main__":
    cfg, run_cfg, config_path = load_configs()
    if config_path:
        print(f"--- Config file: {config_path}")
    if run_cfg.seed >= 0:
        fix_seed(run_cfg.seed)

    print("--- Model Configuration:")
    for k, v in cfg.__dict__.items():
        print(f"  {k}: {v}")
    print("--- Run Configuration:")
    for k, v in run_cfg.__dict__.items():
        print(f"  {k}: {v}")

    task_selection = run_cfg.task_selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------------------------------------------------
    # Embedders (only those needed by the selected tasks)
    # ---------------------------------------------------------
    vision_embedder = text_embedder = mosei_embedder = None
    if {'img_rec', 'img_cls', 'vqa'} & set(task_selection):
        vision_embedder = VisionEmbedder(output_dim=cfg.d_model, freeze_all=run_cfg.freeze_embedders,
                                         rec_layer=cfg.img_rec_vit_layer)  # always 196 tokens (CLS removed)
    if {'txt_rec', 'txt_cls', 'vqa'} & set(task_selection):
        text_embedder = TextEmbedder(output_dim=cfg.d_model, freeze_all=run_cfg.freeze_embedders)
    if 'vid_cls' in task_selection:
        mosei_embedder = MoseiEmbedder(output_dim=cfg.d_model)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------
    train_ds, test_ds = {}, {}
    top_k_vqa = cfg.task_output_dims['vqa']
    data_dir = run_cfg.data_dir
    for task in task_selection:
        if task in ('img_cls', 'img_rec'):
            train_ds[task] = CIFAR10ImageTask(data_dir, train=True, task=task, patch_size=16)
            test_ds[task] = CIFAR10ImageTask(data_dir, train=False, task=task, patch_size=16)
        elif task in ('txt_cls', 'txt_rec'):
            train_ds[task] = SST2TextTask("train", tokenizer, task=task, max_len=128)
            test_ds[task] = SST2TextTask("validation", tokenizer, task=task, max_len=128)
        elif task == 'vqa':
            train_ds[task] = VQAv2Task(root=os.path.join(data_dir, "vqav2"), split="train", tokenizer=tokenizer, task="vqa", max_len=32, patch_size=16, top_k=top_k_vqa)
            test_ds[task] = VQAv2Task(root=os.path.join(data_dir, "vqav2"), split="validation", tokenizer=tokenizer, task="vqa", max_len=32, patch_size=16, top_k=top_k_vqa)
        elif task == 'vid_cls':
            train_ds[task] = MOSEIDataset(os.path.join(data_dir, "mosei_senti_data.pkl"), split="train")
            test_ds[task] = MOSEIDataset(os.path.join(data_dir, "mosei_senti_data.pkl"), split="test")
        else:
            raise ValueError(f"Unknown task {task} in dataset setup")

    # ---------------------------------------------------------
    # Dataloaders
    # ---------------------------------------------------------
    pad_id = tokenizer.pad_token_id
    collate_fns = {
        'img_cls': collate_img,
        'img_rec': collate_img,
        'txt_cls': lambda b: collate_text(b, pad_id=pad_id),
        'txt_rec': lambda b: collate_text(b, pad_id=pad_id),
        'vqa':     lambda b: collate_vqa(b, pad_id=pad_id),
        'vid_cls': mosei_collate_fn,
    }
    loader_kwargs = dict(num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    train_loaders, test_loaders = {}, {}
    for task in task_selection:
        train_loaders[task] = DataLoader(train_ds[task], batch_size=run_cfg.train_batch_size, shuffle=True,
                                         collate_fn=collate_fns[task], **loader_kwargs)
        test_loaders[task] = DataLoader(test_ds[task], batch_size=run_cfg.test_batch_size, shuffle=False,
                                        collate_fn=collate_fns[task], **loader_kwargs)


    model = MoE_SemCom(cfg, run_cfg, vision_embedder, text_embedder, mosei_embedder).to(device)
    if run_cfg.init_checkpoint:
        init_sd = torch.load(run_cfg.init_checkpoint, map_location=device, weights_only=False)
        if run_cfg.init_strict:
            model.load_state_dict(init_sd, strict=True)
        else:
            # keep only tensors whose name and shape match; new or reshaped modules keep their fresh init
            own = model.state_dict()
            keep = {k: v for k, v in init_sd.items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(keep, strict=False)
            print(f"Init: loaded {len(keep)}/{len(own)} tensors; fresh: {sorted(set(own) - set(keep))}")
        print(f"Initialized from {run_cfg.init_checkpoint}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Total parameters: {total_params:,}")

    # ---------------------------------------------------------
    # Optimizer: no weight decay on biases, norm weights (all 1-D params) or routers
    # ---------------------------------------------------------
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or 'router' in name:
            no_decay.append(param)
        else:
            decay.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': 0.1},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=run_cfg.lr, betas=(0.9, 0.95))

    # Linear warmup (10%) -> cosine decay to min_lr_ratio * peak LR
    num_epochs = run_cfg.num_epochs
    steps_per_epoch = run_cfg.steps_per_epoch
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(run_cfg.warmup_frac * total_steps)
    min_lr_ratio = run_cfg.min_lr_ratio

    def get_lr_multiplier(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_multiplier)

    batcher = StepBasedMultiTaskBatcher(train_loaders, task_selection, run_cfg.sample_task_probs)

    log_every = 100
    eval_every = run_cfg.eval_every
    run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # fixed channel: evaluate at the training SNR and fading; curriculum: model defaults
    eval_snr = None if run_cfg.channel_curriculum else run_cfg.snr_dB
    eval_fading = None if run_cfg.channel_curriculum else run_cfg.fading
    start_time = datetime.datetime.now()

    # Channel-router temperature anneal and bandwidth-penalty warmup
    start_temp, end_temp = 5.0, 0.1
    bw_warmup_epochs = 10

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch+1}/{num_epochs} =====")
        epoch_progress = epoch / max(1, num_epochs - 1)

        # ---------------------------------------------------------
        # 1. Channel curriculum (SNR & fading)
        # ---------------------------------------------------------
        if not run_cfg.channel_curriculum:
            # Fixed channel for the whole run
            snr_min = snr_max = run_cfg.snr_dB
            fading_type = run_cfg.fading
        elif epoch_progress < 0.2:
            # Phase 1 (first 20%): high SNR, AWGN only
            snr_min, snr_max = 15.0, 18.0
            fading_type = 'none'
        elif epoch_progress < 0.5:
            # Phase 2 (20%-50%): widen SNR range downward, AWGN only
            phase2_progress = (epoch_progress - 0.2) / 0.4
            snr_min, snr_max = 15.0 - 15.0 * phase2_progress, 18.0
            fading_type = 'none'
        else:
            # Phase 3 (last 50%): full SNR range with fading
            snr_min, snr_max = -8.0, 18.0
            fading_type = random.choice(['rayleigh', 'rician'])

        # ---------------------------------------------------------
        # 2. Bandwidth penalty ramp & router temperature
        # ---------------------------------------------------------
        if epoch < bw_warmup_epochs:
            current_bw_weight = 0.0
        else:
            bw_progress = (epoch - bw_warmup_epochs) / max(1, num_epochs - bw_warmup_epochs)
            current_bw_weight = cfg.ce_router_lb_weight * bw_progress

        channel_router_temp = start_temp * (end_temp / start_temp) ** epoch_progress

        print(f"[Curriculum] Fading: {fading_type.upper()} | SNR: U({snr_min:.1f}, {snr_max:.1f}) | "
              f"Temp: {channel_router_temp:.2f} | BW Penalty: {current_bw_weight:.2f}")

        model.train()
        for step in range(steps_per_epoch):
            task_name, batch = batcher.next()
            input_batch = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch_to_inputs(batch).items()
            }

            # 3. Per-batch SNR sampling
            training_temp = {
                'channel_bw_weight_loss': current_bw_weight,
                'channel_router_temp': channel_router_temp,
                'current_snr': random.uniform(snr_min, snr_max),
                'current_fading': fading_type,
            }

            stats = train_step(model, task_name, input_batch, optimizer, cfg, device, scheduler, training_temp)

            if step % log_every == 0:
                # Skip aux terms that would print as 0.0000 (inactive for this task/config)
                aux_str = ", ".join(
                    f"{k}={v:.4f}" for k, v in stats['aux_loss'].items()
                    if abs(float(v)) >= 5e-5
                ) or "none"
                print(
                    f"[train] step {step} task={task_name} "
                    f"loss={stats['total_loss']:.4f} "
                    f"loss_task={stats['loss_task']:.4f} "
                    f"aux: {aux_str}"
                )

        elapsed = datetime.datetime.now() - start_time
        hours, remainder = divmod(int(elapsed.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"Elapsed: {hours}h {minutes}m {seconds}s")

        if (epoch + 1) % eval_every == 0:
            eval_results = eval_epoch(
                model, test_loaders, cfg, device, max_batches=None, eval_steps=run_cfg.eval_steps,
                snr=eval_snr, fading=eval_fading,
            )

            print("\n===== Evaluation Results =====")
            for task_name, r in eval_results.items():
                metric_str = ""
                if r.get("metric_value") is not None:
                    m_name, m_val = r["metric_name"], r["metric_value"]
                    if m_name == "psnr":
                        metric_str = f", PSNR = {m_val:.2f} dB"
                    elif m_name == "bleu":
                        metric_str = f", BLEU = {m_val:.4f}"
                    elif m_name == "accuracy":
                        metric_str = f", Acc = {m_val * 100:.2f}%"
                    else:
                        metric_str = f", {m_name} = {m_val:.4f}"

                print(f"  [{task_name}] loss = {r['loss']:.4f}, task_loss = {r['loss_task']:.4f}{metric_str}")
            print("==============================\n")

            if run_cfg.interim_ckpt_dir:
                os.makedirs(run_cfg.interim_ckpt_dir, exist_ok=True)
                interim = os.path.join(run_cfg.interim_ckpt_dir, f"{run_cfg.ckpt_name}_{run_timestamp}_ep{epoch+1}.pth")
                torch.save(model.state_dict(), interim)
                print(f"Saved interim checkpoint {interim}")

    # Save the final model
    os.makedirs(run_cfg.ckpt_dir, exist_ok=True)
    final_path = os.path.join(run_cfg.ckpt_dir, f"{run_cfg.ckpt_name}_{run_timestamp}.pth")
    if os.path.exists(final_path):  # never overwrite an existing checkpoint
        final_path = final_path.replace(".pth", f"_{datetime.datetime.now().strftime('%H%M%S')}.pth")
    torch.save(model.state_dict(), final_path)
    # Sidecar with the full configs, so other code (RL/) can rebuild this model (task list, channel dims)
    import json
    with open(final_path.replace(".pth", ".config.json"), "w") as f:
        json.dump({"model": dataclasses.asdict(cfg), "run": dataclasses.asdict(run_cfg)}, f, indent=1)
    print(f"Saved final checkpoint {final_path}")

# nohup python -u main.py > ./log/moe_60M_fixedconfig_$(date +%Y%m%d_%H%M%S).log 2>&1 &
