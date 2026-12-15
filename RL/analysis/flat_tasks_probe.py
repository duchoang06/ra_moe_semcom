"""Why SST-2 and MOSEI accuracy is flat in SNR: accuracy down to -60 dB, label prior, and a check that
no label information leaks around the channel (features shuffled across the batch, own pad mask kept).

    python -m RL.analysis.flat_tasks_probe checkpoints/<name>.pth [test batches per task]
"""
import sys, json, random, numpy as np, torch
from ..backends import moe_forward as mf
from ..finetune import FinetuneConfig, labels_of, make_loaders
ck = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 40
random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.set_num_threads(4)
dev = torch.device("cuda")
pdir = mf.import_pretrained("/home/necphy/duc_sr/ra_moe_semcom/pretrained")
model, mcfg, rcfg, sd = mf.build_model(pdir, ck); model.load_state_dict(sd); model.to(dev).eval()
_, te = make_loaders(FinetuneConfig(num_workers=4), pdir, mcfg, rcfg)
from dataset import batch_to_inputs
h = torch.tensor(mcfg.hmoe_expert_hiddens, dtype=torch.float32, device=dev); ht = h / h[-1]
snrs = [-60, -40, -30, -20, -10, 0, 10, None]
J = len(model.channel_encoder.experts)
with torch.no_grad():
  for t in ["txt_cls", "vid_cls"]:
    acc = {(j, s): 0 for j in (0, J-1) for s in snrs}; shuf = {j: 0 for j in (0, J-1)}
    pos_pred = {j: 0 for j in (0, J-1)}; n = 0; ypos = 0; lens = []; ys = []
    for bi, batch in enumerate(te[t]):
      if bi >= nb: break
      inp = batch_to_inputs(batch); y = labels_of(inp, dev)
      x, pad, mod = mf.embed(model, mcfg, t, inp, dev); B = x.shape[0]
      f, _, _ = mf.encode(model, rcfg, t, x, pad, mod, torch.zeros(B, mcfg.n_layers, device=dev), h, ht, mcfg.d_model)
      perm = torch.roll(torch.arange(B, device=dev), 1)
      for j in (0, J-1):
        for s in snrs:
          lin = torch.full((B,), 1e12 if s is None else 10 ** (s / 10), device=dev)
          p = mf.decode(model, t, f, pad, j, lin).argmax(-1)
          acc[(j, s)] += int((p == y).sum())
          if s == -60: pos_pred[j] += int(p.sum())
        lin = torch.full((B,), 1e12, device=dev)
        shuf[j] += int((mf.decode(model, t, f[perm], pad, j, lin).argmax(-1) == y).sum())
      n += B; ypos += int(y.sum()); lens += pad.sum(-1).tolist(); ys += y.tolist()
    lens = np.array(lens); ys = np.array(ys)
    print(t, "n", n, "label prior pos", round(ypos / n, 3), "valid len mean", lens.mean().round(1), "corr(len,y)", np.corrcoef(lens, ys)[0, 1].round(3))
    for j in (0, J-1):
      print("  j", j, " ".join(f"{('inf' if s is None else s)}:{acc[(j,s)]/n:.3f}" for s in snrs),
            "| shuffled-features noiseless:", round(shuf[j] / n, 3), "| pred pos at -60 dB:", round(pos_pred[j] / n, 3))
