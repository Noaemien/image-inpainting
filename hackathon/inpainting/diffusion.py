"""Conditional diffusion model for inpainting (Palette-style, v-prediction, cosine schedule).

The network sees [x_t, image * valid, valid] and the time t, and predicts v = alpha * eps - sigma * x0.
Measured pixels are kept clean in x_t during training and pasted back at every sampling step,
so only the holes are generated.

Each image is standardised by the mean and std of its *measured* pixels before diffusion, so the
noise (std 1) is on the same scale as the signal whatever the height range of the image.

Sampling N times gives N plausible fills: their mean is the reconstruction, their std the uncertainty.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------

def timestep_embedding(t, dim):
    """Sinusoidal embedding of t in [0, 1] -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], 1)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv twice, with the time embedding as a scale/shift of the second norm."""

    def __init__(self, cin, cout, tdim, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight)               # each block starts as the identity
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    """Multi-head self-attention over all positions (used at the lowest resolution only)."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class DiffUNet(nn.Module):
    """Denoiser. forward(x_t (B,1,H,W), cond (B,cond_ch,H,W), t (B,)) -> v (B,1,H,W).
    H and W must be multiples of 2**depth."""

    def __init__(self, cond_ch=2, base=32, depth=4, dropout=0.0):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        tdim = 4 * base
        self.base = base
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.stem = nn.Conv2d(1 + cond_ch, chs[0], 3, padding=1)
        self.down = nn.ModuleList([ResBlock(chs[0], chs[0], tdim, dropout)] +
                                  [ResBlock(chs[i - 1], chs[i], tdim, dropout) for i in range(1, depth + 1)])
        self.mid_attn = Attention(chs[-1])
        self.mid = ResBlock(chs[-1], chs[-1], tdim, dropout)
        self.up = nn.ModuleList([ResBlock(chs[i + 1] + chs[i], chs[i], tdim, dropout)
                                 for i in reversed(range(depth))])
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv2d(chs[0], 1, 3, padding=1))

    def forward(self, x_t, cond, t):
        temb = self.temb(timestep_embedding(t, self.base))
        h = self.stem(torch.cat([x_t, cond], 1))
        skips = []
        for i, blk in enumerate(self.down):
            h = blk(h if i == 0 else F.avg_pool2d(h, 2), temb)
            skips.append(h)
        h = skips.pop()
        h = self.mid(self.mid_attn(h), temb)
        for blk in self.up:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = blk(torch.cat([h, s], 1), temb)
        return self.out(h)


# ----------------------------------------------------------------------------
# diffusion
# ----------------------------------------------------------------------------

def alpha_sigma(t):
    """Cosine schedule in continuous time: x_t = alpha * x0 + sigma * eps, alpha^2 + sigma^2 = 1."""
    t = torch.as_tensor(t, dtype=torch.float32)
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


def standardise(img, valid, eps=0.02, min_pixels=16):
    """Mean and std of the measured pixels of each image. img, valid: (B,1,H,W) in [0,1].
    Returns mu, sd of shape (B,1,1,1). Images with almost nothing measured use 0.5 and 0.25."""
    n = valid.sum((1, 2, 3), keepdim=True)
    mu = (img * valid).sum((1, 2, 3), keepdim=True) / n.clamp(min=1)
    var = (((img - mu) * valid) ** 2).sum((1, 2, 3), keepdim=True) / n.clamp(min=1)
    sd = var.sqrt().clamp(min=eps)
    few = n < min_pixels
    mu = torch.where(few, torch.full_like(mu, 0.5), mu)
    sd = torch.where(few, torch.full_like(sd, 0.25), sd)
    return mu, sd


def diffusion_loss(model, img, valid, target, mu=None, sd=None, sd_eps=0.02):
    """v-prediction MSE on the missing pixels. img = image * valid, all (B,1,H,W) in [0,1].
    If full-frame mu/sd are provided, uses them directly to match inference standardisation."""
    if mu is not None and sd is not None:
        mu = mu.view(-1, 1, 1, 1)
        sd = sd.view(-1, 1, 1, 1)
    else:
        mu, sd = standardise(img, valid, eps=sd_eps)
    x0 = (target - mu) / sd
    known = (img - mu) / sd * valid
    cond = torch.cat([known, valid], 1)
    t = torch.rand(x0.shape[0], device=x0.device)
    a, s = (v.view(-1, 1, 1, 1) for v in alpha_sigma(t))
    eps = torch.randn_like(x0)
    x_t = valid * known + (1 - valid) * (a * x0 + s * eps)
    v = a * eps - s * x0
    pred = model(x_t, cond, t)
    miss = 1 - valid
    return (((pred - v) ** 2) * miss).sum() / miss.sum().clamp(min=1)


@torch.no_grad()
def sample(model, img, valid, n=16, steps=25, eta=0.0, batch=16, multiple=16, seed=None, sd_eps=0.02):
    """Draw n reconstructions of one image with DDIM (eta=0: deterministic, eta=1: DDPM-like).
    img, valid: (H,W) arrays/tensors in [0,1] model space (img may hold anything on missing pixels).
    Returns (n,H,W) float CPU tensor in model space; measured pixels are copied as is."""
    device = next(model.parameters()).device
    img = torch.as_tensor(img, dtype=torch.float32)
    valid = torch.as_tensor(valid, dtype=torch.float32)
    H, W = img.shape
    ph, pw = (-H) % multiple, (-W) % multiple
    x = F.pad(torch.stack([img * valid, valid])[None], (0, pw, 0, ph), mode="reflect").to(device)
    img_p, valid_p = x[:, :1], x[:, 1:]
    mu, sd = standardise(img_p, valid_p, eps=sd_eps)
    known = (img_p - mu) / sd * valid_p
    cond = torch.cat([known, valid_p], 1)
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()

    outs = []
    for start in range(0, n, batch):
        k = min(batch, n - start)
        c, v_, kn = cond.expand(k, -1, -1, -1), valid_p.expand(k, -1, -1, -1), known.expand(k, -1, -1, -1)
        x = torch.randn((k, 1, H + ph, W + pw), generator=gen).to(device)
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            a, s = (float(u) for u in alpha_sigma(t))
            an, sn = (float(u) for u in alpha_sigma(tn))
            x = v_ * kn + (1 - v_) * x
            vhat = model(x, c, torch.full((k,), t, device=device))
            x0 = a * x - s * vhat
            if sn <= 1e-8:
                x = x0
                break
            e = s * x + a * vhat
            ce = eta * (sn / s) * math.sqrt(max(1.0 - (a / an) ** 2, 0.0))
            noise = torch.randn(x.shape, generator=gen).to(device) if ce > 0 else 0.0
            x = an * x0 + math.sqrt(max(sn ** 2 - ce ** 2, 0.0)) * e + ce * noise
        x = v_ * kn + (1 - v_) * x
        outs.append(x[:, 0, :H, :W] * sd[0, 0] + mu[0, 0])
    return torch.cat(outs).cpu()


@torch.no_grad()
def predict(model, img, valid, n=16, steps=25, eta=0.0, batch=16, seed=None, recon="median", sd_eps=0.02):
    """Reconstruction and per-pixel std from n samples, as (H,W) CPU tensors in model space.
    recon: 'median' (best overall PSNR/SSIM/specE), 'mean' (slightly higher uncR), or 'sample' (sharpest texture)."""
    xs = sample(model, img, valid, n=n, steps=steps, eta=eta, batch=batch, seed=seed, sd_eps=sd_eps)
    valid = torch.as_tensor(valid, dtype=torch.float32)
    if recon == "mean":
        rec = xs.mean(0)
    elif recon == "median":
        rec = xs.median(0).values
    elif recon == "sample":
        rec = xs[0]
    else:
        raise ValueError(f"unknown recon mode {recon!r}")
    std = xs.std(0, unbiased=n > 1) if n > 1 else torch.zeros_like(rec)
    return rec, (1 - valid) * std


class EMA:
    """Exponential moving average of the weights, with the usual warm-up of the decay."""

    def __init__(self, model, decay=0.999):
        import copy
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p.detach(), 1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)
