"""Task score of a pretrained MoE SemCom checkpoint vs SNR, compression expert k_j and price lambda.

Score = accuracy for classification, SSIM for img_rec (PSNR [dB] is also reported for img_rec).

The channel is applied as in the RL backend: per-sample post-equalization SNR with AWGN.
Run from the repo root with the moe_rl venv:

    python -m RL.analysis.eval_checkpoint --checkpoint checkpoints/<name>.pth --out runs/<run>/eval.json
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch

from ..backends import moe_forward as mf
from ..backends.metrics import psnr, task_score
from ..finetune import FinetuneConfig, labels_of, make_loaders
from ..system import price_range


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained_dir", default="/home/necphy/duc_sr/ra_moe_semcom/pretrained")
    ap.add_argument("--checkpoint", required=True, help="relative to pretrained_dir, or absolute")
    ap.add_argument("--snrs", type=float, nargs="*", default=[-20, -15, -10, -5, 0, 5, 10, 15, 20])
    ap.add_argument("--lams", type=float, nargs="*", default=[-4, -2, 0, 2, 4])
    ap.add_argument("--lam_snr", type=float, default=10.0, help="SNR [dB] of the price sweep")
    ap.add_argument("--batches", type=int, default=100, help="test batches (of 64) per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")

    pdir = mf.import_pretrained(args.pretrained_dir)
    model, mcfg, rcfg, sd = mf.build_model(pdir, args.checkpoint)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    _, test_loaders = make_loaders(FinetuneConfig(num_workers=4), pdir, mcfg, rcfg)
    from dataset import batch_to_inputs

    h = torch.tensor(mcfg.hmoe_expert_hiddens, dtype=torch.float32, device=device)
    ht = h / h[-1]
    lo, hi = price_range(list(mcfg.hmoe_expert_hiddens), mcfg.hmoe_topk)
    lams = [min(max(l, lo), hi) for l in args.lams]
    J, L, d = len(model.channel_encoder.experts), mcfg.n_layers, mcfg.d_model
    k = [x // 2 for x in mcfg.channel_router_dims]
    res = {"checkpoint": args.checkpoint, "k_j": k, "snrs": args.snrs, "lams": lams, "lam_snr": args.lam_snr,
           "tasks": {}}
    for t, loader in test_loaders.items():
        acc = np.zeros((J, len(args.snrs)))
        acc_lam = np.zeros((J, len(lams)))
        ps = np.zeros((J, len(args.snrs)))
        macs_lam = np.zeros(len(lams))
        n = 0
        for bi, batch in enumerate(loader):
            if bi >= args.batches:
                break
            inp = batch_to_inputs(batch)
            y = labels_of(inp, device, t)
            x, pad, mod = mf.embed(model, mcfg, t, inp, device)
            B = x.shape[0]
            f0, _, _ = mf.encode(model, rcfg, t, x, pad, mod, torch.zeros(B, L, device=device), h, ht, d)
            for j in range(J):
                for si, s in enumerate(args.snrs):
                    lin = torch.full((B,), 10 ** (s / 10), device=device)
                    out = mf.decode(model, t, f0, pad, j, lin)
                    acc[j, si] += float(task_score(t, out, y).sum())
                    if t == "img_rec":
                        ps[j, si] += float(psnr(out, y).sum())
            lin = torch.full((B,), 10 ** (args.lam_snr / 10), device=device)
            for li, lv in enumerate(lams):
                f, macs, _ = mf.encode(model, rcfg, t, x, pad, mod, torch.full((B, L), lv, device=device), h, ht, d)
                macs_lam[li] += float(macs.sum())
                for j in range(J):
                    acc_lam[j, li] += float(task_score(t, mf.decode(model, t, f, pad, j, lin), y).sum())
            n += B
        res["tasks"][t] = {
            "n": n,
            "acc_vs_snr": {f"k{k[j]}": dict(zip(map(str, args.snrs), np.round(acc[j] / n, 4).tolist())) for j in range(J)},
            "acc_vs_lam": {f"k{k[j]}": dict(zip(map(str, lams), np.round(acc_lam[j] / n, 4).tolist())) for j in range(J)},
            **({"psnr_vs_snr": {f"k{k[j]}": dict(zip(map(str, args.snrs), np.round(ps[j] / n, 2).tolist())) for j in range(J)}}
               if t == "img_rec" else {}),
            "encoder_gmacs_vs_lam": dict(zip(map(str, lams), np.round(macs_lam / n / 1e9, 3).tolist())),
        }
        print(t, json.dumps(res["tasks"][t]), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
