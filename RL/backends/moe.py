"""Live frozen MoE SemCom model (pretrained/) as the RL environment.

What runs live for every request (spec §4.1, §4.2):
  MoE encoder with cost-penalized top-K routing at the device's prices lambda_u^(l)
  -> compression expert C_j -> channel with the device's own SNR gamma_u -> D_j -> task head.

What is cached: the modality embedders' output X^(0) (ViT / BERT / MOSEI projectors). It does not
depend on any decision, so caching it changes no result and saves most of the compute.

pretrained/ is not modified. The price routing and the per-sample SNR are implemented here on top of
the pretrained modules' weights. With lambda = 0 the routing is the pretrained router's (see tests).

Notes on modeling choices (flagged in docs/rl_code.md):
  - N_u counts valid tokens (padding excluded), as in the paper. Requests are embedded one length at
    a time, so BERT sees no padding (in pretraining BERT ran on padded batches without a mask).
  - Score s = 1{argmax = label}: top-1 answer match for VQA, accuracy for SST-2 and MOSEI, as in
    pretraining eval. img_rec: s = SSIM of the reconstruction (in [0, 1], RL/backends/metrics.py);
    the target image (ViT-normalized, 224 x 224) is cached with X^(0).
  - The channel uses fading 'none' with snr = gamma_u, which equals Rayleigh + ZF at that SNR.
    Power normalization runs over all symbols of the padded sequence, as in pretraining.
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from ..system import DTYPE
from . import moe_forward as mf
from .metrics import task_score

# --- analytic MACs of the modality embedders (dominant linear layers, as in eq. workload) ---
D_BB, FF_BB, L_BB = 768, 3072, 12          # ViT-B/16 and BERT-base


def _transformer_macs(n: int) -> float:
    return L_BB * (4 * n * D_BB ** 2 + 2 * n ** 2 * D_BB + 2 * n * D_BB * FF_BB)


def vit_macs(n_blocks: int = L_BB) -> float:
    """ViT-B/16 up to block n_blocks (12 = whole model; img_rec may read an earlier block)."""
    n_patch = 196
    patch_embed = n_patch * (3 * 16 * 16) * D_BB
    return patch_embed + _transformer_macs(n_patch + 1) * n_blocks / L_BB + n_patch * D_BB * D_BB   # + projection


def bert_macs(n: int) -> float:
    return _transformer_macs(n) + n * D_BB * D_BB                                   # + projection


def mosei_macs(d: int = 768, T_mod: int = 50) -> float:
    return sum(T_mod * (din * d + d * d) for din in (35, 74, 300))


class MoEBackend:
    def __init__(self, cfg, system, device):
        self.cfg, self.sys, self.dev = cfg, system, device
        mc = cfg.moe
        self.pdir = mf.import_pretrained(mc.pretrained_dir)
        self.model, self.mcfg, self.rcfg = self._load_model()
        self.task_names = [t.name for t in cfg.tasks]
        for t in self.task_names:
            assert t in self.rcfg.task_selection, f"task {t} not in the pretrained model"
        assert list(self.mcfg.hmoe_expert_hiddens) == list(cfg.model.h), "model.h differs from pretrained"
        assert self.mcfg.hmoe_topk == cfg.model.K and self.mcfg.n_layers == cfg.model.L
        # k_j and the compression MACs come from the checkpoint's channel experts
        k = [x // 2 for x in self.mcfg.channel_router_dims]
        assert len(k) == len(cfg.model.k), "number of compression experts differs from the config"
        comp, dec = mf.channel_macs_per_token(self.model)
        if k != list(cfg.model.k):
            print(f"[moe] k_j from the checkpoint {k} replace the config's {list(cfg.model.k)}", file=sys.stderr, flush=True)
        system.k = torch.tensor(k, dtype=DTYPE, device=device)
        system.comp_pt = torch.tensor(comp, dtype=DTYPE, device=device)
        system.dec_pt = torch.tensor(dec, dtype=DTYPE, device=device)

        self.h = torch.tensor(cfg.model.h, dtype=torch.float32, device=device)
        self.h_tilde = self.h / self.h[-1]
        self.cache = {t: self._load_or_build_cache(t) for t in self.task_names}
        self._move_runtime_parts(device)
        self.set_pool("train")
        Nmax = [float(self.cache[t]["N"].max()) for t in self.task_names]
        Wmax = [float(self.cache[t]["W_emb"].max()) for t in self.task_names]
        system.set_bounds(Nmax, Wmax)
        print(f"[moe] pools: " + ", ".join(
            f"{t}: {int((~self.cache[t]['is_eval']).sum())} train / {int(self.cache[t]['is_eval'].sum())} eval, "
            f"N_max={Nmax[i]:.0f}, W_emb_max={Wmax[i]:.3g}" for i, t in enumerate(self.task_names)), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------ model
    def _load_model(self):
        model, mcfg, rcfg, sd = mf.build_model(self.pdir, self.cfg.moe.checkpoint)
        model.load_state_dict(sd, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        ck = self.cfg.moe.checkpoint
        self.ckpt_stem = self.cfg.moe.cache_tag or os.path.splitext(os.path.basename(ck))[0]
        print(f"[moe] loaded {ck}: channel dims {mcfg.channel_router_dims}", file=sys.stderr, flush=True)
        return model, mcfg, rcfg

    def _move_runtime_parts(self, device):
        m = self.model
        m.semantic_encoder.embedders.to("cpu")
        for mod in (m.semantic_encoder.blocks, m.semantic_encoder.pos_emb, m.semantic_encoder.task_emb,
                    m.semantic_encoder.modality_emb, m.semantic_encoder.ln_f, m.semantic_encoder.fusion_ln,
                    m.channel_encoder, m.channel_decoder, m.semantic_decoder):
            mod.to(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ cache of X^(0)
    def _dataset(self, task):
        from transformers import BertTokenizer
        from dataset import CIFAR10ImageTask, MOSEIDataset, SST2TextTask, VQAv2Task
        split = self.cfg.moe.splits[task]
        if task == "img_rec":
            assert split in ("train", "test"), "CIFAR-10 has train and test splits"
            return CIFAR10ImageTask(os.path.join(self.pdir, "data"), train=split == "train", task="img_rec",
                                    patch_size=self.mcfg.patch_size)
        if task == "vqa":
            tok = BertTokenizer.from_pretrained("bert-base-uncased")
            return VQAv2Task(root=os.path.join(self.pdir, "data", "vqav2"), split=split, tokenizer=tok,
                             task="vqa", max_len=32, patch_size=16, top_k=self.mcfg.task_output_dims["vqa"])
        if task == "txt_cls":
            tok = BertTokenizer.from_pretrained("bert-base-uncased")
            return SST2TextTask(split, tok, task="txt_cls", max_len=128)
        if task == "vid_cls":
            return MOSEIDataset(os.path.join(self.pdir, "data", "mosei_senti_data.pkl"), split=split)
        raise ValueError(task)

    def _cache_path(self, task):
        mc = self.cfg.moe
        return os.path.join(mc.cache_dir, f"{task}_{mc.splits[task]}_pool{mc.pool_size.get(task, 0)}"
                                          f"_seed{mc.pool_seed}_eval{mc.eval_fraction}_{self.ckpt_stem}.pt")

    def _load_or_build_cache(self, task):
        path = self._cache_path(task)
        if os.path.exists(path):
            c = torch.load(path, map_location="cpu", weights_only=False)
            print(f"[moe] cache {path}: {len(c['N'])} requests", file=sys.stderr, flush=True)
            return c
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        t0 = time.time()
        c = self._build_cache(task)
        torch.save(c, path)
        print(f"[moe] built cache {path}: {len(c['N'])} requests in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        return c

    @torch.no_grad()
    def _build_cache(self, task):
        from torch.utils.data import DataLoader
        from dataset import batch_to_inputs, collate_img, collate_text, collate_vqa, mosei_collate_fn
        mc = self.cfg.moe
        ds = self._dataset(task)
        n_all = len(ds)
        g = torch.Generator().manual_seed(mc.pool_seed)
        perm = torch.randperm(n_all, generator=g)
        n_pool = mc.pool_size.get(task, 0) or n_all
        pool = perm[: min(n_pool, n_all)].tolist()
        n_eval = int(round(mc.eval_fraction * len(pool)))
        eval_set = set(pool[len(pool) - n_eval:])

        # group requests of equal text length, so BERT runs without padding
        if task in ("vqa", "txt_cls"):
            texts = [ds.samples[i]["question"] for i in pool] if task == "vqa" else [ds.texts[i] for i in pool]
            max_len = ds.max_len
            lens = [len(ds.tokenizer(t, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"])
                    for t in texts]
            groups = defaultdict(list)
            for i, n in zip(pool, lens):
                groups[n].append(i)
            batches = [g_[k: k + mc.max_batch] for g_ in groups.values() for k in range(0, len(g_), mc.max_batch)]
            collate = (lambda b: collate_vqa(b, pad_id=0)) if task == "vqa" else (lambda b: collate_text(b, pad_id=0))
        else:
            batches = [pool[k: k + mc.max_batch] for k in range(0, len(pool), mc.max_batch)]
            collate = collate_img if task == "img_rec" else mosei_collate_fn
        loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=mc.num_workers)

        enc = self.model.semantic_encoder
        enc.embedders.to(self.dev)
        rows = {"x": [], "pad": [], "mod": [], "label": [], "N": [], "W_emb": [], "idx": [], "target": []}
        rec_blocks = getattr(self.mcfg, "img_rec_vit_layer", 0) or L_BB
        order_iter = iter(batches)
        for bi, batch in enumerate(loader):
            ids = next(order_iter)
            inp = batch_to_inputs(batch)
            B = len(ids)
            x, pad, mod = mf.embed(self.model, self.mcfg, task, inp, self.dev)
            mod = mod.to(torch.int8)
            labels = inp["labels"] if task == "img_rec" else inp["labels"].long()
            for r in range(B):
                rows["x"].append(x[r].half().cpu())
                rows["pad"].append(pad[r].bool().cpu())
                rows["mod"].append(mod[r].cpu())
                nv = int(pad[r].sum().item())
                rows["N"].append(nv)
                if task == "vqa":
                    w = vit_macs() + bert_macs(nv - 196)
                elif task == "txt_cls":
                    w = bert_macs(nv)
                elif task == "img_rec":
                    w = vit_macs(rec_blocks)
                else:
                    w = mosei_macs(self.mcfg.d_model)
                rows["W_emb"].append(w)
                if task == "img_rec":
                    rows["target"].append(labels[r].half().cpu())
                    rows["label"].append(0)
                else:
                    rows["label"].append(int(labels[r]))
                rows["idx"].append(ids[r])
            if bi % 50 == 0:
                print(f"[moe] cache {task}: batch {bi}/{len(batches)}", file=sys.stderr, flush=True)
        enc.embedders.to("cpu")
        lens = torch.tensor([x.shape[0] for x in rows["x"]])
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)[:-1]])
        extra = {"target": torch.stack(rows["target"])} if task == "img_rec" else {}
        return {**extra, "x": torch.cat(rows["x"]), "pad": torch.cat(rows["pad"]), "mod": torch.cat(rows["mod"]),
                "len": lens, "off": offsets, "N": torch.tensor(rows["N"], dtype=torch.float64),
                "W_emb": torch.tensor(rows["W_emb"], dtype=torch.float64),
                "label": torch.tensor(rows["label"]), "idx": torch.tensor(rows["idx"]),
                "is_eval": torch.tensor([i in eval_set for i in rows["idx"]])}

    # ------------------------------------------------------------------ requests
    def set_pool(self, which: str) -> None:
        """'train' or 'eval': which part of each pool the requests are drawn from."""
        self.pool = {t: torch.nonzero(self.cache[t]["is_eval"] == (which == "eval")).squeeze(-1)
                     for t in self.task_names}

    def sample_requests(self, task: torch.Tensor) -> dict:
        M, U = task.shape
        ref = torch.zeros(M, U, dtype=torch.long)
        N = torch.zeros(M, U, dtype=DTYPE)
        W = torch.zeros(M, U, dtype=DTYPE)
        tc = task.cpu()
        for ti, t in enumerate(self.task_names):
            m = tc == ti
            k = int(m.sum())
            if k == 0:
                continue
            pool = self.pool[t]
            pick = pool[torch.randint(len(pool), (k,))]
            ref[m] = pick
            N[m] = self.cache[t]["N"][pick]
            W[m] = self.cache[t]["W_emb"][pick]
        return {"N": N.to(self.dev), "W_emb": W.to(self.dev), "ref": ref}

    def _gather(self, t, rows):
        c = self.cache[t]
        lens = c["len"][rows]
        Tm = int(lens.max())
        B = len(rows)
        x = torch.zeros(B, Tm, c["x"].shape[1], dtype=torch.float16)
        pad = torch.zeros(B, Tm)
        mod = torch.zeros(B, Tm, dtype=torch.long)
        for r, i in enumerate(rows.tolist()):
            o, n = int(c["off"][i]), int(c["len"][i])
            x[r, :n] = c["x"][o: o + n]
            pad[r, :n] = c["pad"][o: o + n].float()
            mod[r, :n] = c["mod"][o: o + n].long()
        return x.to(self.dev).float(), pad.to(self.dev), mod.to(self.dev)

    # ------------------------------------------------------------------ forward
    def encode(self, t: str, x, pad, mod, lam):
        """Semantic encoder from X^(0) with per-sample prices. lam [B, L]. Returns features, FFN MACs [B]."""
        f, macs, _ = mf.encode(self.model, self.rcfg, t, x, pad, mod, lam, self.h, self.h_tilde, self.sys.d,
                               dense=self.cfg.moe.dense_experts)
        return f, macs

    def channel(self, s, snr_lin):
        return mf.channel(s, snr_lin)

    @torch.no_grad()
    def forward_requests(self, t: str, rows, lam, j, snr_dB):
        """Score and FFN MACs of requests `rows` of task t. lam [B, L], j [B], snr_dB [B] (device tensors)."""
        x, pad, mod = self._gather(t, rows)
        feats, ffn = self.encode(t, x, pad, mod, lam)
        score = torch.zeros(len(rows), device=self.dev)
        if t == "img_rec":
            labels = self.cache[t]["target"][rows].to(self.dev).float()
        else:
            labels = self.cache[t]["label"][rows].to(self.dev)
        snr_lin = 10 ** (snr_dB.float() / 10)
        for jj in j.unique().tolist():
            sel = torch.nonzero(j == jj).squeeze(-1)
            logits = mf.decode(self.model, t, feats[sel], pad[sel], jj, snr_lin[sel])
            score[sel] = task_score(t, logits, labels[sel])
        return score, ffn

    @torch.no_grad()
    def run(self, task, req, lam, j, snr_dB):
        M, U = task.shape
        n = M * U
        tf, ref = task.reshape(n).cpu(), req["ref"].reshape(n)
        lam_f, j_f, snr_f = lam.reshape(n, -1), j.reshape(n), snr_dB.reshape(n)
        score = torch.zeros(n, device=self.dev)
        ffn = torch.zeros(n, device=self.dev, dtype=torch.float64)
        mb = self.cfg.moe.max_batch
        for ti, t in enumerate(self.task_names):
            pos = torch.nonzero(tf == ti).squeeze(-1)
            for k in range(0, len(pos), mb):
                p = pos[k: k + mb]
                pd = p.to(self.dev)
                s, f = self.forward_requests(t, ref[p], lam_f[pd], j_f[pd], snr_f[pd])
                score[pd], ffn[pd] = s, f
        return score.view(M, U), ffn.view(M, U)
