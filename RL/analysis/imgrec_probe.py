"""How much pixel detail do the frozen ViT features keep? Reconstruction probes per ViT layer, no MoE, no channel.

For each layer l, fits patch_pixels = Linear(h_l(patch)) (the same form as ImageReconstructionHead) and a 2-layer
MLP, on frozen google/vit-base-patch16-224-in21k features of CIFAR-10 images (resized to 224 by the ViT processor),
and reports test PSNR (peak 1 on [0, 1] images) and SSIM.

    python -m RL.analysis.imgrec_probe --n_train 4000 --n_test 1000 --layers 4 6 8 12
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from ..backends import moe_forward as mf
from ..backends.metrics import psnr, ssim


def unpatchify(p, P=16, n=14):
    B = p.shape[0]
    return p.view(B, n, n, 3, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, n * P, n * P)


def patchify(img, P=16):
    B, C, H, W = img.shape
    n = H // P
    return img.view(B, C, n, P, n, P).permute(0, 2, 4, 1, 3, 5).reshape(B, n * n, C * P * P)


@torch.no_grad()
def features(vit, ds, idx, layers, device, bs=64):
    feats = {l: [] for l in layers}
    targets = []
    for i in range(0, len(idx), bs):
        img = torch.stack([ds[j]["vision"]["image"] for j in idx[i:i + bs]]).to(device)
        hs = vit(pixel_values=img, output_hidden_states=True).hidden_states   # [emb, layer1..layer12]
        for l in layers:
            feats[l].append(hs[l][:, 1:].half().cpu())
        targets.append(patchify(img).half().cpu())
    return {l: torch.cat(v) for l, v in feats.items()}, torch.cat(targets)


def fit(kind, Xtr, Ytr, Xte, Yte, device, epochs, lr, bs=64):
    D, O = Xtr.shape[-1], Ytr.shape[-1]
    net = (nn.Linear(D, O) if kind == "linear" else
           nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, O))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * ((len(Xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            x, y = Xtr[b].to(device).float(), Ytr[b].to(device).float()
            loss = ((net(x) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    ps, ss = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), bs):
            x, y = Xte[i:i + bs].to(device).float(), Yte[i:i + bs].to(device).float()
            rec, ref = unpatchify(net(x)), unpatchify(y)
            ps.append(psnr(rec, ref)); ss.append(ssim(rec, ref))
    return float(torch.cat(ps).mean()), float(torch.cat(ss).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained_dir", default="/home/necphy/duc_sr/ra_moe_semcom/pretrained")
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--layers", type=int, nargs="*", default=[2, 4, 6, 8, 12])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(4)
    device = torch.device("cuda")
    pdir = mf.import_pretrained(args.pretrained_dir)
    from dataset import CIFAR10ImageTask
    from transformers import ViTModel
    import os
    root = os.path.join(pdir, "data")
    tr, te = CIFAR10ImageTask(root, True, "img_rec", 16), CIFAR10ImageTask(root, False, "img_rec", 16)
    vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k").to(device).eval()
    rng = np.random.default_rng(args.seed)
    itr = rng.choice(len(tr), args.n_train, replace=False).tolist()
    ite = rng.choice(len(te), args.n_test, replace=False).tolist()
    Ftr, Ytr = features(vit, tr, itr, args.layers, device)
    Fte, Yte = features(vit, te, ite, args.layers, device)
    del vit; torch.cuda.empty_cache()
    res = {}
    for l in args.layers:
        for kind in ("linear", "mlp"):
            p, s = fit(kind, Ftr[l], Ytr, Fte[l], Yte, device, args.epochs, args.lr)
            res[f"layer{l}_{kind}"] = {"psnr": round(p, 2), "ssim": round(s, 3)}
            print(f"layer {l:2d} {kind:6s} PSNR {p:5.2f} dB  SSIM {s:.3f}", flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "results": res}, fh, indent=1)


if __name__ == "__main__":
    main()
