"""Per-request task scores s in [0, 1] (the quality Q_u of the paper) and PSNR for image reconstruction."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def to_unit(img: torch.Tensor) -> torch.Tensor:
    """ViT-normalized image in [-1, 1] (mean 0.5, std 0.5) -> [0, 1]."""
    return ((img + 1.0) / 2.0).clamp(0.0, 1.0)


def psnr(rec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR [dB] of ViT-normalized images [B, 3, H, W], peak 1 after mapping to [0, 1]."""
    mse = ((to_unit(rec) - to_unit(ref)) ** 2).flatten(1).mean(-1).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def _gauss(win: int, sigma: float, device, dtype):
    x = torch.arange(win, device=device, dtype=dtype) - (win - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous()


def ssim(rec: torch.Tensor, ref: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM (Wang et al. 2004, Gaussian window 11 / 1.5, mean over RGB) in [-1, 1], usually [0, 1]."""
    x, y = to_unit(rec).float(), to_unit(ref).float()
    w = _gauss(win, sigma, x.device, x.dtype)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    conv = lambda z: F.conv2d(z, w, groups=3)
    mx, my = conv(x), conv(y)
    sxx, syy, sxy = conv(x * x) - mx ** 2, conv(y * y) - my ** 2, conv(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(-1)


def task_score(task: str, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """s_u per request: 1/0 correctness for classification, SSIM for img_rec."""
    if task == "img_rec":
        return ssim(out, y).clamp(0.0, 1.0)
    return (out.argmax(-1) == y).float()
