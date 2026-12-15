"""Why does the pretrained MoE SemCom model only degrade below about -15 dB?

Measures, per task and compression expert j (requests from the moe backend cache):
  1. accuracy and agreement with the noiseless prediction vs SNR;
  2. how concentrated the transmitted symbols are (PCA effective rank per token, out of d_j real dims);
  3. the noise that survives the channel decoder (feature SNR at the decoder output) and the
     attention pooling of the task head (effective number of pooled tokens);
  4. the effective SNR the model saw in pretraining (curriculum SNR x fading gain, after ZF).

    python -m RL.analysis.snr_robustness --config RL/configs/moe_tiny.yaml
"""
from __future__ import annotations

import argparse
import json
import math

import torch

from RL.backends.moe import MoEBackend
from RL.config import load_config
from RL.system import SystemModel

SNRS = [-40, -35, -30, -25, -20, -15, -10, -5, 0, 10, 20]


def training_snr_coverage(n=1_000_000, seed=0):
    """Effective post-ZF SNR in pretraining phase 3 (last 50% of epochs): U(-8,18) dB x |h|^2."""
    g = torch.Generator().manual_seed(seed)
    snr = -8 + 26 * torch.rand(n, generator=g)
    ray = torch.distributions.Exponential(1.0).sample((n,))                      # |h|^2, Rayleigh
    K = 3.0
    m, s = math.sqrt(K / (2 * (K + 1))), math.sqrt(1 / (2 * (K + 1)))
    ric = (m + s * torch.randn(n, generator=g)) ** 2 + (m + s * torch.randn(n, generator=g)) ** 2
    out = {}
    for name, h2 in (("rayleigh", ray), ("rician", ric)):
        eff = snr + 10 * torch.log10(h2)
        out[name] = {f"P(eff<{t}dB)": round(float((eff < t).float().mean()), 4) for t in (-10, -15, -20, -25, -30)}
    out["note"] = "phase 3 = last 50% of pretraining epochs, fading picked per epoch; phases 1-2 are AWGN >= ~4 dB"
    return out


@torch.no_grad()
def analyze(be, t, n_req, js, seed):
    torch.manual_seed(seed)
    m = be.model
    dev = be.dev
    rows_all = be.pool[t][:n_req]
    res = {"task": t, "n": len(rows_all), "per_j": {}}
    for jj in js:
        acc = {s: 0.0 for s in SNRS}
        agree = {s: 0.0 for s in SNRS}
        fsnr = {s: [] for s in SNRS}
        eig_frac, rank_pr, n_eff_pool, n_tok = [], [], [], []
        for k in range(0, len(rows_all), 32):
            rows = rows_all[k: k + 32]
            x, pad, mod = be._gather(t, rows)
            feats, _ = be.encode(t, x, pad, mod, torch.zeros(len(rows), be.sys.L, device=dev))
            labels = be.cache[t]["label"][rows].to(dev)
            s = m.channel_encoder.experts[jj](feats)                                   # [B, T, d_j]
            # clean reference (no noise, same power normalization)
            B = s.shape[0]
            c = s.reshape(B, -1, 2)
            pw = (c ** 2).sum(-1).mean(-1)
            s_n = s / pw.sqrt().view(B, 1, 1)                                          # unit-power symbols
            d_clean = m.channel_decoder.experts[jj](s_n)
            pred_clean = m.semantic_decoder(d_clean, t, pad_mask=pad).argmax(-1)
            # PCA of the per-token transmitted vectors (valid tokens)
            v = s_n[pad.bool()].float()                                                # [n_tok, d_j]
            C = (v.T @ v) / v.shape[0]
            ev = torch.linalg.eigvalsh(C).flip(0).clamp_min(0)
            eig_frac.append((ev.cumsum(0) / ev.sum()).cpu())
            rank_pr.append(float(ev.sum() ** 2 / (ev ** 2).sum()))
            n_tok.append(float(pad.sum(-1).mean()))
            # attention pooling weights of the head on clean features
            head = m.semantic_decoder.task_heads[t]
            if hasattr(head, "attn_pool"):
                w = torch.softmax(head.attn_pool(d_clean).squeeze(-1), dim=-1)
                n_eff_pool.append(float((1.0 / (w ** 2).sum(-1)).mean()))
            for snr in SNRS:
                lin = torch.full((B,), 10 ** (snr / 10), device=dev)
                r = be.channel(s, lin)
                d = m.channel_decoder.experts[jj](r)
                pred = m.semantic_decoder(d, t, pad_mask=pad).argmax(-1)
                acc[snr] += float((pred == labels).sum())
                agree[snr] += float((pred == pred_clean).sum())
                err = ((d - d_clean) ** 2).sum(-1)[pad.bool()].mean()
                sig = (d_clean ** 2).sum(-1)[pad.bool()].mean()
                fsnr[snr].append(float(10 * torch.log10(sig / err)))
        n = len(rows_all)
        ef = torch.stack(eig_frac).mean(0)
        dj = s.shape[-1]
        res["per_j"][jj] = {
            "d_j_real": dj,
            "pca_dims_for_90pct": int((ef < 0.90).sum()) + 1,
            "pca_dims_for_99pct": int((ef < 0.99).sum()) + 1,
            "pca_participation_rank": round(sum(rank_pr) / len(rank_pr), 1),
            "tokens_per_request": round(sum(n_tok) / len(n_tok), 1),
            "head_attn_pool_effective_tokens": round(sum(n_eff_pool) / len(n_eff_pool), 1) if n_eff_pool else None,
            "accuracy": {s: round(acc[s] / n, 3) for s in SNRS},
            "agree_with_noiseless": {s: round(agree[s] / n, 3) for s in SNRS},
            "decoder_output_feature_snr_dB": {s: round(sum(fsnr[s]) / len(fsnr[s]), 1) for s in SNRS},
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="RL/configs/moe_tiny.yaml")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg.run.torch_threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    be = MoEBackend(cfg, SystemModel(cfg, dev), dev)
    out = {"training_effective_snr": training_snr_coverage(), "tasks": []}
    for t in be.task_names:
        out["tasks"].append(analyze(be, t, args.n, [0, 3], seed=0))
        print(json.dumps(out["tasks"][-1]), flush=True)
    print(json.dumps(out["training_effective_snr"]), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
