"""Stage-1 fine-tune for the RA problem: smaller compression experts, random prices, per-sample SNR.

Starts from a pretrained MoE SemCom checkpoint (moe_248M.pth) and
  - replaces the 4 compression/decompression experts with narrower ones (channel_dims real dims per token,
    k_j = channel_dims / 2 complex symbols), freshly initialized;
  - freezes the modality embedders (ViT, BERT, MOSEI projectors) completely;
  - trains the MoE encoder, the new channel experts and the task heads with
      * cost-penalized top-K routing at random prices lambda (so the router sees lambda != 0),
      * a per-sample SNR drawn from a curriculum and applied as the post-equalization SNR (AWGN),
      * a uniformly random compression expert per batch (as in pretraining).

pretrained/ is not modified: the model is built from its modules and the new checkpoint is saved in the
run folder. Run from the repo root with the moe_rl venv:

    python -m RL.finetune --config RL/configs/finetune_smallk.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .backends import moe_forward as mf
from .system import price_range


@dataclass
class FinetuneConfig:
    name: str = "finetune-smallk"
    seed: int = 0
    pretrained_dir: str = "pretrained"
    init_checkpoint: str = "checkpoints/moe_248M.pth"
    channel_dims: list = field(default_factory=lambda: [8, 16, 32, 64])   # real dims per token (k_j = dims/2)
    out_root: str = "runs"
    # optimization
    epochs: int = 15
    steps_per_epoch: int = 1000
    batch_size: int = 64
    lr_new: float = 3e-4            # new channel experts
    lr_old: float = 5e-5            # pretrained parts (MoE encoder, embeddings, heads)
    weight_decay: float = 0.1
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    lb_weight: float = 1.0          # Switch load-balancing loss weight (as pretraining se_ffn_lb_weight)
    channel_only_steps: int = 2000  # first steps train only the new channel experts (pretrained parts frozen),
                                    # so their random init does not disturb the pretrained encoder and heads
    amp_bf16: bool = False
    num_workers: int = 4
    # SNR curriculum, per sample [dB]: phase 1 U(snr_start_lo, snr_max); phase 2 lower bound falls
    # linearly to snr_min; phase 3 U(snr_min, snr_max)
    snr_start_lo: float = 10.0
    snr_min: float = -15.0
    snr_max: float = 20.0
    phase1_end: float = 0.2
    phase2_end: float = 0.5
    # random prices: per sample and layer, 0 with prob lam_zero_prob, else U(lambda_min, lambda_max)
    lam_zero_prob: float = 0.3
    # evaluation
    eval_every: int = 3             # epochs
    eval_batches: int = 20          # test batches per task
    eval_snrs: list = field(default_factory=lambda: [-15, -10, -5, 0, 5, 10, 20])
    log_every: int = 100


def load(path: str, overrides: list[str]) -> FinetuneConfig:
    with open(path) as fh:
        d = yaml.safe_load(fh) or {}
    for ov in overrides:
        k, _, v = ov.partition("=")
        d[k] = yaml.safe_load(v)
    names = {f for f in FinetuneConfig.__dataclass_fields__}
    bad = set(d) - names
    if bad:
        raise KeyError(f"unknown keys {sorted(bad)}")
    return FinetuneConfig(**d)


def snr_range(cfg: FinetuneConfig, progress: float):
    if progress < cfg.phase1_end:
        return cfg.snr_start_lo, cfg.snr_max
    if progress < cfg.phase2_end:
        a = (progress - cfg.phase1_end) / (cfg.phase2_end - cfg.phase1_end)
        return cfg.snr_start_lo + a * (cfg.snr_min - cfg.snr_start_lo), cfg.snr_max
    return cfg.snr_min, cfg.snr_max


def make_loaders(cfg, pdir, mcfg, rcfg):
    from torch.utils.data import DataLoader
    from transformers import BertTokenizer
    from dataset import (MOSEIDataset, SST2TextTask, StepBasedMultiTaskBatcher, VQAv2Task, collate_text,
                         collate_vqa, mosei_collate_fn)
    tok = BertTokenizer.from_pretrained("bert-base-uncased")
    train, test = {}, {}
    for t in rcfg.task_selection:
        if t == "vqa":
            mk = lambda sp: VQAv2Task(root=os.path.join(pdir, "data", "vqav2"), split=sp, tokenizer=tok, task="vqa",
                                      max_len=32, patch_size=16, top_k=mcfg.task_output_dims["vqa"])
            train[t], test[t] = mk("train"), mk("validation")
        elif t == "img_rec":
            from dataset import CIFAR10ImageTask
            root = os.path.join(pdir, "data")
            train[t] = CIFAR10ImageTask(root, train=True, task=t, patch_size=mcfg.patch_size)
            test[t] = CIFAR10ImageTask(root, train=False, task=t, patch_size=mcfg.patch_size)
        elif t == "txt_cls":
            train[t], test[t] = SST2TextTask("train", tok, task=t, max_len=128), SST2TextTask("validation", tok, task=t, max_len=128)
        elif t == "vid_cls":
            pkl = os.path.join(pdir, "data", "mosei_senti_data.pkl")
            train[t], test[t] = MOSEIDataset(pkl, split="train"), MOSEIDataset(pkl, split="test")
        else:
            raise ValueError(t)
    pad_id = tok.pad_token_id
    from dataset import collate_img
    coll = {"txt_cls": lambda b: collate_text(b, pad_id=pad_id), "vqa": lambda b: collate_vqa(b, pad_id=pad_id),
            "vid_cls": mosei_collate_fn, "img_rec": collate_img}
    kw = dict(num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    tr = {t: DataLoader(train[t], batch_size=cfg.batch_size, shuffle=True, collate_fn=coll[t], **kw) for t in train}
    te = {t: DataLoader(test[t], batch_size=cfg.batch_size, shuffle=True, collate_fn=coll[t], **kw) for t in test}
    batcher = StepBasedMultiTaskBatcher(tr, rcfg.task_selection, rcfg.sample_task_probs)
    return batcher, te


def labels_of(inp, device, task=None):
    y = inp["labels"].to(device)
    return y.float() if task == "img_rec" else y.long()   # img_rec: the target image


@torch.no_grad()
def evaluate(cfg, model, mcfg, rcfg, test_loaders, h, ht, d, lam_min, lam_max, device):
    model.eval()
    J = len(model.channel_encoder.experts)
    from dataset import batch_to_inputs
    res = {}
    for t, loader in test_loaders.items():
        acc = {(j, s): 0.0 for j in range(J) for s in cfg.eval_snrs}
        acc_lam = {lv: 0.0 for lv in (lam_min, lam_max)}
        n = 0
        for bi, batch in enumerate(loader):
            if bi >= cfg.eval_batches:
                break
            inp = batch_to_inputs(batch)
            y = labels_of(inp, device)
            x, pad, mod = mf.embed(model, mcfg, t, inp, device)
            B = x.shape[0]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp_bf16):
                f0, _, _ = mf.encode(model, rcfg, t, x, pad, mod, torch.zeros(B, mcfg.n_layers, device=device), h, ht, d)
                for j in range(J):
                    for s in cfg.eval_snrs:
                        lin = torch.full((B,), 10 ** (s / 10), device=device)
                        acc[(j, s)] += float((mf.decode(model, t, f0, pad, j, lin).argmax(-1) == y).sum())
                for lv in acc_lam:
                    f, _, _ = mf.encode(model, rcfg, t, x, pad, mod, torch.full((B, mcfg.n_layers), lv, device=device), h, ht, d)
                    lin = torch.full((B,), 10.0, device=device)
                    acc_lam[lv] += float((mf.decode(model, t, f, pad, J - 1, lin).argmax(-1) == y).sum())
            n += B
        res[t] = {"n": n,
                  "acc_lam0": {f"j{j}": {str(s): round(acc[(j, s)] / n, 4) for s in cfg.eval_snrs} for j in range(J)},
                  f"acc_10dB_j{J - 1}_lam": {str(lv): round(v / n, 4) for lv, v in acc_lam.items()}}
    model.train()
    model.semantic_encoder.embedders.eval()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load(args.config, args.set)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed)
    torch.set_num_threads(4)
    out = args.out or os.path.join(cfg.out_root, f"{datetime.now():%Y%m%d-%H%M}_{cfg.name}")
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as fh:
        yaml.safe_dump(asdict(cfg), fh, sort_keys=False)
    device = torch.device("cuda")

    # model: load the pretrained checkpoint, then swap in narrower channel experts
    pdir = mf.import_pretrained(cfg.pretrained_dir)
    model, mcfg, rcfg, sd = mf.build_model(pdir, cfg.init_checkpoint)
    model.load_state_dict(sd, strict=True)
    from utils import build_channel_expert
    mcfg.channel_router_dims = list(cfg.channel_dims)
    model.channel_encoder.experts = build_channel_expert(mcfg.d_model, cfg.channel_dims, is_decoder=False,
                                                         param_multiply=mcfg.channel_para_multiply)
    model.channel_decoder.experts = build_channel_expert(mcfg.d_model, cfg.channel_dims, is_decoder=True,
                                                         param_multiply=mcfg.channel_para_multiply)
    model.channel_encoder.expert_dims = model.channel_decoder.expert_dims = list(cfg.channel_dims)
    model.to(device)
    for p in model.semantic_encoder.embedders.parameters():
        p.requires_grad_(False)
    model.train()
    model.semantic_encoder.embedders.eval()

    new_params = list(model.channel_encoder.parameters()) + list(model.channel_decoder.parameters())
    new_ids = {id(p) for p in new_params}
    groups = {"new_decay": [], "new_nodecay": [], "old_decay": [], "old_nodecay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        kind = "new" if id(p) in new_ids else "old"
        nd = p.ndim < 2 or "router" in name
        groups[f"{kind}_{'nodecay' if nd else 'decay'}"].append(p)
    opt = torch.optim.AdamW([
        {"params": groups["new_decay"], "lr": cfg.lr_new, "weight_decay": cfg.weight_decay},
        {"params": groups["new_nodecay"], "lr": cfg.lr_new, "weight_decay": 0.0},
        {"params": groups["old_decay"], "lr": cfg.lr_old, "weight_decay": cfg.weight_decay},
        {"params": groups["old_nodecay"], "lr": cfg.lr_old, "weight_decay": 0.0},
    ], betas=(0.9, 0.95))
    total = cfg.epochs * cfg.steps_per_epoch
    def cosine(s, start):
        s = s - start
        if s < 0:
            return 0.0
        n, w = max(1, total - start), max(1, int(cfg.warmup_frac * (total - start)))
        return s / w if s < w else cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, n - w)))
    c0 = min(cfg.channel_only_steps, total - 1)
    new_f, old_f = (lambda s: cosine(s, 0)), (lambda s: cosine(s, c0))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [new_f, new_f, old_f, old_f])
    n_train = sum(p.numel() for g in groups.values() for p in g)
    print(f"[ft] out={out} channel_dims={cfg.channel_dims} k_j={[x // 2 for x in cfg.channel_dims]} "
          f"trainable={n_train:,} new_channel={sum(p.numel() for p in new_params):,}", flush=True)

    batcher, test_loaders = make_loaders(cfg, pdir, mcfg, rcfg)
    from dataset import batch_to_inputs
    h = torch.tensor(mcfg.hmoe_expert_hiddens, dtype=torch.float32, device=device)
    ht = h / h[-1]
    lam_min, lam_max = price_range(list(mcfg.hmoe_expert_hiddens), mcfg.hmoe_topk)
    J, L, d = len(cfg.channel_dims), mcfg.n_layers, mcfg.d_model
    csv_fh = open(os.path.join(out, "metrics.csv"), "w", newline="")
    wr = csv.writer(csv_fh)
    wr.writerow(["step", "epoch", "task", "loss_task", "lb", "snr_lo", "snr_hi", "lr_new", "time_s"])
    evals = []
    t0 = time.time()
    step = 0
    for ep in range(cfg.epochs):
        lo, hi = snr_range(cfg, ep / max(1, cfg.epochs - 1))
        print(f"[ft] epoch {ep + 1}/{cfg.epochs} SNR per sample U({lo:.1f}, {hi:.1f}) dB", flush=True)
        run = {}
        for _ in range(cfg.steps_per_epoch):
            t, batch = batcher.next()
            inp = batch_to_inputs(batch)
            y = labels_of(inp, device)
            with torch.no_grad():
                x, pad, mod = mf.embed(model, mcfg, t, inp, device)
            B = x.shape[0]
            lam = lam_min + (lam_max - lam_min) * torch.rand(B, L, device=device)
            lam = torch.where(torch.rand(B, L, device=device) < cfg.lam_zero_prob, torch.zeros_like(lam), lam)
            snr_db = lo + (hi - lo) * torch.rand(B, device=device)
            j = random.randrange(J)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp_bf16):
                feats, _, lb = mf.encode(model, rcfg, t, x, pad, mod, lam, h, ht, d)
                logits = mf.decode(model, t, feats, pad, j, 10 ** (snr_db / 10))
                loss_task = F.cross_entropy(logits.float(), y)
                loss = loss_task + cfg.lb_weight * lb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups.values() for p in g], cfg.grad_clip)
            opt.step(); sched.step(); step += 1
            r = run.setdefault(t, [0.0, 0.0, 0])
            r[0] += loss_task.item(); r[1] += float(lb); r[2] += 1
            if step % cfg.log_every == 0:
                for tt, (lt, lbs, c) in run.items():
                    wr.writerow([step, ep + 1, tt, lt / c, lbs / c, lo, hi, sched.get_last_lr()[0], time.time() - t0])
                csv_fh.flush()
                msg = " ".join(f"{tt}={lt / c:.3f}" for tt, (lt, _, c) in run.items())
                mem = torch.cuda.max_memory_allocated(device) / 1e9
                print(f"[ft] step {step}/{total} loss {msg} lb={run[t][1] / run[t][2]:.3f} "
                      f"lr={sched.get_last_lr()[0]:.2e} mem={mem:.1f}GB t={time.time() - t0:.0f}s", flush=True)
                run = {}
        if (ep + 1) % cfg.eval_every == 0 or ep + 1 == cfg.epochs:
            ev = evaluate(cfg, model, mcfg, rcfg, test_loaders, h, ht, d, lam_min, lam_max, device)
            ev["epoch"] = ep + 1
            evals.append(ev)
            for tt, rr in ev.items():
                if tt == "epoch":
                    continue
                print(f"[eval ep {ep + 1}] {tt} n={rr['n']} " + " | ".join(
                    f"{jj}: " + " ".join(f"{s}dB={a:.3f}" for s, a in accs.items()) for jj, accs in rr["acc_lam0"].items()),
                    flush=True)
                print(f"[eval ep {ep + 1}] {tt} 10dB j{J - 1} by lambda: {rr[f'acc_10dB_j{J - 1}_lam']}", flush=True)
            with open(os.path.join(out, "eval.json"), "w") as fh:
                json.dump(evals, fh, indent=2)
            torch.save(model.state_dict(), os.path.join(out, "checkpoints", f"moe_smallk_ep{ep + 1:03d}.pth"))
    final = os.path.join(out, "checkpoints", "moe_smallk_final.pth")
    torch.save(model.state_dict(), final)
    print(f"[ft] done {final} wall={time.time() - t0:.0f}s peak_mem={torch.cuda.max_memory_allocated(device) / 1e9:.1f}GB",
          flush=True)


if __name__ == "__main__":
    main()
