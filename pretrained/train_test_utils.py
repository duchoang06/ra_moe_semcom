from __future__ import annotations

import math
import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, Optional, Tuple, List
from config import ModelConfig

from dataset import multitask_batcher, batch_to_inputs, StepBasedMultiTaskBatcher

from utils import final_loss_scaler, compute_batch_bleu


def train_step(
    model: nn.Module,
    task_name: str,
    batch,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    device,
    lr_scheduler = None,
    training_temp = None,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    vision_tokens = batch.get("vision_tokens", None)
    text_tokens   = batch.get("text_tokens", None)
    audio_tokens  = batch.get("audio_tokens", None)

    attn_mask     = batch.get("attention_mask", None)

    snr = training_temp.get('current_snr', 12.0)
    fading = training_temp.get('current_fading', 'none')
    channel_router_temp = training_temp.get('channel_router_temp', 0.0)
    channel_bw_weight_loss = training_temp.get('channel_bw_weight_loss', 0.0)

    out = model(
        vision_tokens=vision_tokens,
        text_tokens=text_tokens,
        audio_tokens=audio_tokens,
        task_name=task_name,
        attn_mask=None,
        channel_router_temp=channel_router_temp,
        snr=snr,
        fading=fading,
        rician_k=3.0,
    )

    logits = out["logits"] 
    aux_loss = out["aux_losses"] 

    # img_cls: standard classification loss
    if task_name == "img_cls":
        # labels: (B,) of class indices
        labels = batch["labels"].to(device)  # e.g. CIFAR10 labels
        # logits: (B, num_classes=10)
        loss_task = F.cross_entropy(logits, labels)

    # img_rec: reconstruction loss in pixel space
    elif task_name == "img_rec":
        # logits: (B, 3, H, W) from ImageReconstructionHead
        recon = logits

        # target: same shape as recon
        target = batch["labels"].to(device)

        loss_task = F.mse_loss(recon, target)

    # txt_cls: standard classification loss
    elif task_name == "txt_cls":
        labels = batch["labels"].to(device)  # (B,)
        # logits: (B, num_classes=2)
        loss_task = F.cross_entropy(logits, labels)

    # txt_rec: 
    elif task_name == "txt_rec":
        # logits: (B, L, vocab_size)
        logits_txt = logits
        B, L_model, V = logits_txt.shape
        
        target_ids = batch["labels"].to(device)  # (B, L)

        # Align label length with model output length
        L_target = target_ids.size(1)

        if L_target == L_model + 1:
            target_ids = target_ids[:, 1:]  # drop CLS
        elif L_target > L_model:
            target_ids = target_ids[:, :L_model]
        elif L_target < L_model:
            # raise ValueError(f"Target seq len ({L_target}) < model seq len ({L_model})")
            pad_len = L_model - L_target
            pad_col = torch.full(
                (B, pad_len), 0, dtype=target_ids.dtype, device=device
            )
            target_ids = torch.cat([target_ids, pad_col], dim=1)

        # Flatten for cross_entropy: (B*L, V) vs (B*L)
        logits_flat  = logits_txt.reshape(-1, V)
        targets_flat = target_ids.reshape(-1)

        loss_task = F.cross_entropy(
            logits_flat,
            targets_flat,
            ignore_index=0,  # ignore padded positions
        )

    # vqa_cls: answer classification
    elif task_name == "vqa":
        # labels = batch["scores"].to(device)
        # loss_task = F.binary_cross_entropy_with_logits(logits, labels, reduction='mean')

        labels = batch["labels"].to(device)
        loss_task = F.cross_entropy(logits, labels)

        # preds_max = logits.argmax(dim=-1)
        # targets_max = labels.argmax(dim=-1)
        # accuracy = (preds_max == targets_max).float().mean().item()

    elif task_name == "vid_cls":
        labels = batch["labels"].to(device)

        # print('logits and labels')
        # print(logits)
        # print(labels)
        loss_task = F.cross_entropy(logits, labels)

    else:
        raise ValueError(f"Unexpected task_name {task_name} in training step.")

    # loss = loss_task + cfg.attn_lb_weight*aux_loss.get("attn_lb", 0) + cfg.ffn_mod_lb_weight*aux_loss.get("ffn_mod_lb", 0) + cfg.ffn_compute_weight*aux_loss.get("ffn_compute", 0) + cfg.ffn_align_weight*aux_loss.get("ffn_align", 0) + cfg.shared_router_lb_weight*aux_loss.get("shared_router_lb", 0)

    # img_rec MSE (~0.06) is far smaller than the CE losses (~0.3-3); img_rec_loss_weight rescales it (default 1.0)
    task_w = getattr(cfg, "img_rec_loss_weight", 1.0) if task_name == "img_rec" else 1.0
    loss = task_w * loss_task + cfg.se_ffn_lb_weight*aux_loss.get("se_ffn_lb", 0) + channel_bw_weight_loss*aux_loss.get("ce_router_lb", 0)


    # loss = final_loss_scaler(task_name, loss)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    lr_scheduler.step()

    optimizer.zero_grad()

    aux_loss = {k: v.detach().cpu().item() for k, v in aux_loss.items()}

    return {
        "aux_loss": aux_loss,
        "total_loss": float(loss.detach().cpu()),
        "loss_task": float(loss_task.detach().cpu()),
        "task_name": task_name,
    }


@torch.no_grad()
def eval_step(model, task_name, input_batch, cfg, device, snr=None, fading=None):
    model.eval()

    # snr / fading None -> the model's forward defaults (15 dB, AWGN)
    chan_kwargs = {}
    if snr is not None:
        chan_kwargs['snr'] = snr
    if fading is not None:
        chan_kwargs['fading'] = fading

    out = model(
        input_batch.get("vision_tokens", None),
        input_batch.get("text_tokens", None),
        input_batch.get("audio_tokens", None),
        task_name=task_name,
        attn_mask=input_batch.get("attn_mask", None),
        **chan_kwargs,
    )

    logits = out["logits"]
    aux_loss = out.get("aux_losses", {})

    metric_name = "accuracy"
    metric_sum = 0.0
    metric_count = 0

    # -------------------------------------------------------------
    # Task 1: Image Classification
    # -------------------------------------------------------------
    if task_name == "img_cls":
        labels = input_batch["labels"].to(device)
        loss_task = F.cross_entropy(logits, labels, ignore_index=0)

        preds = logits.argmax(dim=-1)
        metric_name = "accuracy"
        metric_sum = (preds == labels).sum().item()
        metric_count = labels.numel()

    # -------------------------------------------------------------
    # Task 2: Image Reconstruction (PSNR)
    # -------------------------------------------------------------
    elif task_name == "img_rec":
        recon = logits
        target = input_batch["labels"].to(device)
        loss_task = F.mse_loss(recon, target)

        # PSNR = 10 * log10(MAX^2 / MSE)
        max_val = getattr(cfg, "max_pixel_val", 1.0)
        mse_val = loss_task.clamp_min(1e-10)
        psnr = 10.0 * torch.log10(torch.tensor(max_val**2, device=device) / mse_val).item()

        batch_size = target.size(0)
        metric_name = "psnr"
        metric_sum = psnr * batch_size
        metric_count = batch_size

    # -------------------------------------------------------------
    # Task 3: Text Classification
    # -------------------------------------------------------------
    elif task_name == "txt_cls":
        labels = input_batch["labels"].to(device)
        loss_task = F.cross_entropy(logits, labels, ignore_index=0)

        preds = logits.argmax(dim=-1)
        metric_name = "accuracy"
        metric_sum = (preds == labels).sum().item()
        metric_count = labels.numel()

    # -------------------------------------------------------------
    # Task 4: Text Reconstruction (BLEU Score)
    # -------------------------------------------------------------
    elif task_name == "txt_rec":
        logits_txt = logits
        B, L_model, V = logits_txt.shape

        target_ids = input_batch["labels"].to(device)
        L_target = target_ids.size(1)

        ignore_index = 0

        if L_target == L_model + 1:
            target_ids = target_ids[:, 1:]
        elif L_target > L_model:
            target_ids = target_ids[:, :L_model]
        elif L_target < L_model:
            # raise ValueError(
            #     f"Target seq len ({L_target}) < model seq len ({L_model}); "
            #     "check your text pipeline."
            # )
            pad_len = L_model - L_target
            pad_col = torch.full(
                (B, pad_len), 0, dtype=target_ids.dtype, device=device
            )
            target_ids = torch.cat([target_ids, pad_col], dim=1)


        logits_flat = logits_txt.reshape(-1, V)
        targets_flat = target_ids.reshape(-1)

        bad = (targets_flat < 0) | (targets_flat >= V)
        if bad.any():
            targets_flat = targets_flat.clone()
            targets_flat[bad] = ignore_index

        loss_task = F.cross_entropy(
            logits_flat,
            targets_flat,
            ignore_index=ignore_index,
        )

        # BLEU Score Calculation
        preds = logits_txt.argmax(dim=-1)  # (B, L_model)
        bleu_sum, valid_count = compute_batch_bleu(
            preds=preds,
            targets=target_ids,
            ignore_index=ignore_index,
        )

        metric_name = "bleu"
        metric_sum = bleu_sum
        metric_count = valid_count

    # -------------------------------------------------------------
    # Task 5: Visual Question Answering (VQA)
    # -------------------------------------------------------------
    elif task_name == "vqa":
        labels = input_batch["labels"].to(device)
        loss_task = F.cross_entropy(logits, labels, ignore_index=0)

        preds = logits.argmax(dim=-1)
        metric_name = "accuracy"
        metric_sum = (preds == labels).sum().item()
        metric_count = labels.numel()

    # -------------------------------------------------------------
    # Task 6: Video Classification / Sentiment
    # -------------------------------------------------------------
    elif task_name in ["vid_cls", "video_sentiment"]:
        labels = input_batch["labels"].to(device)
        if logits.ndim > 1 and logits.size(-1) > 1:
            loss_task = F.cross_entropy(logits, labels)
            preds = logits.argmax(dim=-1)
        else:
            loss_task = F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())
            preds = (torch.sigmoid(logits.squeeze(-1)) >= 0.5).long()

        metric_name = "accuracy"
        metric_sum = (preds == labels).sum().item()
        metric_count = labels.numel()

    else:
        raise ValueError(f"Unexpected task_name {task_name} in eval_step.")

    # Multi-loss aggregation
    loss = (
        loss_task
        + cfg.se_ffn_lb_weight * aux_loss.get("se_ffn_lb", 0)
        + cfg.ce_router_lb_weight * aux_loss.get("ce_router_lb", 0)
    )

    return {
        "loss": float(loss.detach().cpu()),
        "loss_task": float(loss_task.detach().cpu()),
        "metric_name": metric_name,
        "metric_sum": metric_sum,
        "metric_count": metric_count,
        "task_name": task_name,
    }


def eval_epoch(model, test_loaders, cfg, device, max_batches=None, eval_steps=100, snr=None, fading=None):
    model.eval()
    stats_agg = {}
    batcher = StepBasedMultiTaskBatcher(test_loaders)

    with torch.no_grad():
        for step in range(eval_steps):
            task_name, batch = batcher.next()

            if max_batches is not None and step >= max_batches:
                break

            input_batch = batch_to_inputs(batch)
            input_batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in input_batch.items()
            }

            out_stats = eval_step(model, task_name, input_batch, cfg, device, snr=snr, fading=fading)

            if task_name not in stats_agg:
                stats_agg[task_name] = {
                    "loss_sum": 0.0,
                    "loss_task_sum": 0.0,
                    "count": 0,
                    "metric_name": out_stats["metric_name"],
                    "metric_sum": 0.0,
                    "metric_count": 0,
                }

            s = stats_agg[task_name]
            s["loss_sum"] += out_stats["loss"]
            s["loss_task_sum"] += out_stats["loss_task"]
            s["count"] += 1
            s["metric_sum"] += out_stats["metric_sum"]
            s["metric_count"] += out_stats["metric_count"]

    results = {}
    for task_name, s in stats_agg.items():
        avg_loss = s["loss_sum"] / max(s["count"], 1)
        avg_loss_task = s["loss_task_sum"] / max(s["count"], 1)
        avg_metric = s["metric_sum"] / max(s["metric_count"], 1) if s["metric_count"] > 0 else None

        results[task_name] = {
            "loss": avg_loss,
            "loss_task": avg_loss_task,
            "metric_name": s["metric_name"],
            "metric_value": avg_metric,
            # Explicit aliases for convenience:
            "accuracy": avg_metric if s["metric_name"] == "accuracy" else None,
            "psnr": avg_metric if s["metric_name"] == "psnr" else None,
            "bleu": avg_metric if s["metric_name"] == "bleu" else None,
        }

    return results