"""U-Net that outputs a mean image and a per-pixel log-variance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
    )


class ProbUNet(nn.Module):
    """Input: (B, in_ch, H, W) = [image * valid, valid] (+ optional extra channels).
    Output: mean (B,1,H,W) and log-variance (B,1,H,W). H and W must be multiples of 2**depth."""

    def __init__(self, in_ch=2, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.depth = depth
        self.down = nn.ModuleList([_block(in_ch, chs[0])] +
                                  [_block(chs[i - 1], chs[i]) for i in range(1, depth + 1)])
        self.up = nn.ModuleList([_block(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], 2, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for blk in self.up:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, s], 1))
        out = self.head(x)
        mean, logvar = out[:, :1], out[:, 1:].clamp(-16.0, 4.0)
        return mean, logvar


def beta_nll(mean, logvar, target, missing, beta=0.5):
    """Gaussian NLL on missing pixels, weighted by var**beta (Seitzer et al. 2022) so the mean
    keeps learning where the model is unsure. missing: 1 where the pixel has to be filled."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (target - mean) ** 2 / var)
    if beta:
        nll = nll * var.detach() ** beta
    return (nll * missing).sum() / missing.sum().clamp(min=1)


def pick_device(name="auto"):
    """'auto' -> CUDA GPU if present, else Apple GPU (MPS) on a Mac, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, img, valid, multiple=16):
    """Full-image prediction. img, valid: (H,W) float arrays/tensors in model space.
    Returns (reconstruction, std) as (H,W) float CPU tensors; measured pixels are copied as is."""
    device = next(model.parameters()).device
    img = torch.as_tensor(img, dtype=torch.float32)
    valid = torch.as_tensor(valid, dtype=torch.float32)
    H, W = img.shape
    ph, pw = (-H) % multiple, (-W) % multiple
    x = torch.stack([img * valid, valid])[None]
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    mean, logvar = model(x.to(device))
    mean, std = mean[0, 0, :H, :W].cpu(), (0.5 * logvar[0, 0, :H, :W]).exp().cpu()
    recon = valid * img + (1 - valid) * mean
    std = (1 - valid) * std
    return recon, std
