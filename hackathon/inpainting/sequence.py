"""Temporal sequence dataset, alignment, and conditioning helpers for DiffUNet.

Extends the single-frame conditional diffusion model (cond_ch=2: [known_t, valid_t])
to cond_ch=5 by appending 3 temporal channels:
    [prev_aligned_std, (prev1 - prev2)_std, has_prev]

Only strictly contiguous frame pairs/triplets (delta index == 1) are sampled so
the model never bridges across missing-frame gaps in the timelapses.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import Dataset

from .augment import AugConfig
from .data import ROOT, clean_paths, normalise, read_image, sample_mask
from .diffusion import DiffUNet, alpha_sigma, standardise
from .sweep_lines import scan_mask


# ----------------------------------------------------------------------------
# contiguous sequence discovery
# ----------------------------------------------------------------------------

def parse_frame_index(filename: str) -> int | None:
    """Extract numeric frame index from timelapse or gwy filenames."""
    m = re.search(r"__(\d+)", filename)
    if m:
        return int(m.group(1))
    m = re.match(r"^(\d+)\.", filename)
    if m:
        return int(m.group(1))
    return None


def load_sequences(
    split: str,
    manifest: Path = ROOT / "data" / "split_manifest.csv",
    min_len: int = 2,
    include_seq2: bool = True,
) -> list[tuple[str, list[tuple[int, Path]]]]:
    """Return contiguous runs (delta_idx == 1) from timelapse_* and gwy_* sessions.

    Each entry is (session_name, [(frame_idx, clean_path), ...]).
    """
    by_sess: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    with open(manifest, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] != split:
                continue
            sess = r["session"]
            if not (sess.startswith("timelapse_") or sess.startswith("gwy_")):
                continue
            if not include_seq2 and sess == "gwy_3digit_seq2":
                continue
            idx = parse_frame_index(r["filename"])
            if idx is None:
                continue
            by_sess[sess].append((idx, ROOT / r["clean_path"]))

    runs: list[tuple[str, list[tuple[int, Path]]]] = []
    for sess, items in sorted(by_sess.items()):
        items.sort(key=lambda t: t[0])
        cur = [items[0]]
        for item in items[1:]:
            if item[0] == cur[-1][0] + 1:
                cur.append(item)
            else:
                if len(cur) >= min_len:
                    runs.append((sess, cur))
                cur = [item]
        if len(cur) >= min_len:
            runs.append((sess, cur))
    return runs


# ----------------------------------------------------------------------------
# alignment & temporal conditioning
# ----------------------------------------------------------------------------

def align_prev(
    prev: np.ndarray,
    ref: np.ndarray,
    valid: np.ndarray,
    clip_a: tuple[float, float] = (0.5, 2.0),
) -> np.ndarray:
    """Affine-align `prev` to `ref` on `valid > 0.5` pixels (a * prev + b ≈ ref).

    Eliminates per-frame brightness/offset drift (common in independently
    normalised gwy frames) before feeding `prev` to the diffusion model.
    """
    m = valid > 0.5
    if int(m.sum()) < 32:
        return np.clip(prev, 0.0, 1.0).astype(np.float32)
    x = prev[m].astype(np.float64)
    y = ref[m].astype(np.float64)
    mx, my = x.mean(), y.mean()
    vx = float(((x - mx) ** 2).mean())
    if vx < 1e-6:
        a = 1.0
    else:
        a = float(((x - mx) * (y - my)).mean() / vx)
        a = float(np.clip(a, clip_a[0], clip_a[1]))
    b = float(my - a * mx)
    return np.clip(a * prev + b, 0.0, 1.0).astype(np.float32)


def make_extra_cond(
    prev1: np.ndarray | None,
    prev2: np.ndarray | None,
    ref: np.ndarray,
    valid: np.ndarray,
    mu: float,
    sd: float,
    clip_z: float = 8.0,
) -> np.ndarray:
    """Build (3, H, W) float32 temporal conditioning: [prev1_std, delta_std, has_prev]."""
    H, W = ref.shape
    if prev1 is None:
        return np.zeros((3, H, W), dtype=np.float32)
    p1 = align_prev(prev1, ref, valid)
    p1_z = np.clip((p1 - mu) / sd, -clip_z, clip_z).astype(np.float32)
    if prev2 is not None:
        p2 = align_prev(prev2, p1, np.ones((H, W), dtype=np.float32))
        delta_z = np.clip((p1 - p2) / sd, -clip_z, clip_z).astype(np.float32)
    else:
        delta_z = np.zeros((H, W), dtype=np.float32)
    has_prev = np.ones((H, W), dtype=np.float32)
    return np.stack([p1_z, delta_z, has_prev], axis=0)


# ----------------------------------------------------------------------------
# consistent triplet augmentation & corruption
# ----------------------------------------------------------------------------

def _augment_stack(imgs: list[np.ndarray | None], crop: int, rng: np.random.Generator, cfg: AugConfig | None):
    """Apply identical flip + optional affine/crop to a list of same-shape images (some None)."""
    ref = next(im for im in imgs if im is not None)
    H, W = ref.shape
    h = w = crop

    p_flip = cfg.p_flip if cfg is not None else 0.5
    fh = rng.random() < p_flip
    fv = rng.random() < p_flip

    def _flip(im):
        if im is None:
            return None
        if fh:
            im = im[:, ::-1]
        if fv:
            im = im[::-1, :]
        return np.ascontiguousarray(im, dtype=np.float32)

    imgs = [_flip(im) for im in imgs]

    if cfg is not None and rng.random() < cfg.p_affine:
        angle = np.deg2rad(float(rng.uniform(-cfg.max_angle, cfg.max_angle)))
        zoom = float(np.exp(rng.uniform(np.log(cfg.zoom_min), np.log(cfg.zoom_max))))
        ca, sa = abs(np.cos(angle)), abs(np.sin(angle))
        hu, hv = (h - 1) / 2, (w - 1) / 2
        ay, ax = hu * ca + hv * sa, hu * sa + hv * ca
        zoom = max(zoom, ay / ((H - 1) / 2), ax / ((W - 1) / 2))
        ey, ex = min(ay / zoom, (H - 1) / 2), min(ax / zoom, (W - 1) / 2)
        cy = float(rng.uniform(ey, H - 1 - ey))
        cx = float(rng.uniform(ex, W - 1 - ex))
        cos, sin = np.cos(angle), np.sin(angle)
        M = np.array([[cos, -sin], [sin, cos]]) / zoom
        offset = np.array([cy, cx]) - M @ np.array([hu, hv])

        out = []
        for im in imgs:
            if im is None:
                out.append(None)
                continue
            src = ndimage.gaussian_filter(im, sigma=0.5 * (1 / zoom - 1)) if zoom < 1 else im
            out.append(ndimage.affine_transform(src, M, offset=offset, output_shape=(h, w),
                                                order=1, mode="nearest").astype(np.float32))
        return out

    y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    return [None if im is None else np.ascontiguousarray(im[y:y + h, x:x + w], dtype=np.float32) for im in imgs]


def _corrupt_prev(prev: np.ndarray, rng: np.random.Generator, max_shift: float = 1.0) -> np.ndarray:
    """Light drift, blur, and noise to simulate an imperfect previous reconstruction."""
    out = prev.copy()
    if max_shift > 0 and rng.random() < 0.4:
        dy = float(rng.uniform(-max_shift, max_shift))
        dx = float(rng.uniform(-max_shift, max_shift))
        out = ndimage.shift(out, (dy, dx), order=1, mode="nearest")
    if rng.random() < 0.4:
        sigma = float(rng.uniform(0.15, 0.5))
        out = ndimage.gaussian_filter(out, sigma=sigma)
    if rng.random() < 0.4:
        noise = float(rng.uniform(0.001, 0.008))
        out = out + rng.normal(0.0, noise, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def sample_seq_mask(shape, rng: np.random.Generator) -> np.ndarray:
    """Bias toward large gaps (torn/aborted/k=8..32) where the previous frame is essential."""
    from scar import RECIPES, make_mask
    r = rng.random()
    if r < 0.30:
        return sample_mask(shape, rng)
    if r < 0.65:
        recipe = "torn" if rng.random() < 0.5 else "aborted_scan"
        return make_mask(shape, list(RECIPES[recipe]), seed=int(rng.integers(2**31)))
    pattern = "regular" if rng.random() < 0.5 else "random"
    k = int(rng.choice([4, 8, 12, 16, 24, 32]))
    m = scan_mask(shape, pattern, k, rng)
    m[0, :] = False
    m[-1, :] = False
    return m


def _measured_stats(img: np.ndarray, valid: np.ndarray, sd_eps: float = 0.02) -> tuple[float, float]:
    n = float(valid.sum())
    if n < 16:
        return 0.5, 0.25
    mu = float((img * valid).sum() / n)
    var = float((((img - mu) * valid) ** 2).sum() / n)
    return mu, max(float(np.sqrt(var)), sd_eps)


class SequenceDamageDataset(Dataset):
    """Yields (inp, valid, target, extra_cond, mu, sd) for temporal diffusion fine-tuning."""

    def __init__(
        self,
        split: str = "train",
        crop: int = 128,
        samples_per_epoch: int = 2000,
        seed: int = 0,
        aug: AugConfig | None = None,
        sd_eps: float = 0.02,
        p_drop_ctx: float = 0.25,
        p_single: float = 0.10,
        p_corrupt_prev: float = 0.4,
        max_shift: float = 1.0,
        include_seq2: bool = True,
    ):
        self.crop = crop
        self.n = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.aug = aug
        self.sd_eps = sd_eps
        self.p_drop_ctx = p_drop_ctx
        self.p_single = p_single
        self.p_corrupt_prev = p_corrupt_prev
        self.max_shift = max_shift

        # Cache all sequence images in RAM
        cache: dict[Path, np.ndarray] = {}

        def _get(p: Path) -> np.ndarray:
            if p not in cache:
                cache[p] = normalise(read_image(p))[0]
            return cache[p]

        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []  # (curr, prev1, prev2)
        runs = load_sequences(split, min_len=2, include_seq2=include_seq2)
        for _, items in runs:
            imgs = [_get(p) for _, p in items]
            for i in range(1, len(imgs)):
                if imgs[i].shape != imgs[i - 1].shape:
                    continue
                p2 = imgs[i - 2] if (i >= 2 and imgs[i - 2].shape == imgs[i].shape) else None
                self.samples.append((imgs[i], imgs[i - 1], p2))

        self.singles = [_get(p) for p in clean_paths(split)] if p_single > 0 else []
        if not self.samples:
            raise RuntimeError(f"No contiguous sequence pairs found for split={split!r}")

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = self.rng
        use_single = self.singles and (rng.random() < self.p_single)
        if use_single:
            curr = self.singles[int(rng.integers(len(self.singles)))]
            prev1 = prev2 = None
        else:
            curr, prev1, prev2 = self.samples[int(rng.integers(len(self.samples)))]
            if rng.random() < self.p_drop_ctx:
                prev1 = prev2 = None
            elif prev2 is not None and rng.random() < 0.2:
                prev2 = None

        H, W = curr.shape
        c = self.crop
        mask_full = sample_seq_mask((H, W), rng)
        valid_full = (~mask_full).astype(np.float32)
        mu, sd = _measured_stats(curr, valid_full, self.sd_eps)

        curr_c, prev1_c, prev2_c = _augment_stack([curr, prev1, prev2], c, rng, self.aug)
        # Draw a crop of the unrotated full-frame mask (keeps missing lines horizontal)
        y, x = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        valid_c = np.ascontiguousarray(valid_full[y:y + c, x:x + c])

        if prev1_c is not None and rng.random() < self.p_corrupt_prev:
            prev1_c = _corrupt_prev(prev1_c, rng, max_shift=self.max_shift)
        if prev2_c is not None and rng.random() < self.p_corrupt_prev:
            prev2_c = _corrupt_prev(prev2_c, rng, max_shift=self.max_shift)

        # Align prev using the *full* frame when possible? We align on the crop's measured pixels
        # (if crop has too few measured pixels, align_prev falls back gracefully).
        extra = make_extra_cond(prev1_c, prev2_c, curr_c, valid_c, mu, sd)
        return (
            torch.from_numpy(curr_c * valid_c)[None],
            torch.from_numpy(valid_c)[None],
            torch.from_numpy(curr_c)[None],
            torch.from_numpy(extra),
            torch.tensor([mu], dtype=torch.float32),
            torch.tensor([sd], dtype=torch.float32),
        )


# ----------------------------------------------------------------------------
# temporal model loading, loss & sampling
# ----------------------------------------------------------------------------

def load_pretrained_for_temporal(ckpt_path: str | Path, cond_ch: int = 5, dropout: float | None = None):
    """Load a single-frame DiffUNet checkpoint and zero-init the extra stem channels."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = dict(ckpt["arch"])
    old_in = 1 + int(arch.get("cond_ch", 2))
    arch["cond_ch"] = cond_ch
    if dropout is not None:
        arch["dropout"] = dropout
    model = DiffUNet(**arch)

    sd = dict(ckpt["model"])
    old_w = sd.pop("stem.weight")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert missing == ["stem.weight"] and not unexpected, f"mismatch: {missing}, {unexpected}"
    with torch.no_grad():
        model.stem.weight.zero_()
        k = min(old_in, old_w.shape[1], model.stem.weight.shape[1])
        model.stem.weight[:, :k].copy_(old_w[:, :k])
    return model, arch, float(ckpt.get("sd_eps", 0.02))


def temporal_diffusion_loss(model, img, valid, target, extra_cond, mu=None, sd=None, sd_eps=0.02):
    """v-prediction MSE on missing pixels with extra_cond (B, 3, H, W)."""
    if mu is not None and sd is not None:
        mu = mu.view(-1, 1, 1, 1)
        sd = sd.view(-1, 1, 1, 1)
    else:
        mu, sd = standardise(img, valid, eps=sd_eps)
    x0 = (target - mu) / sd
    known = (img - mu) / sd * valid
    cond = torch.cat([known, valid, extra_cond], dim=1)
    t = torch.rand(x0.shape[0], device=x0.device)
    a, s = (v.view(-1, 1, 1, 1) for v in alpha_sigma(t))
    eps = torch.randn_like(x0)
    x_t = valid * known + (1 - valid) * (a * x0 + s * eps)
    v = a * eps - s * x0
    pred = model(x_t, cond, t)
    miss = 1 - valid
    return (((pred - v) ** 2) * miss).sum() / miss.sum().clamp(min=1)


@torch.no_grad()
def temporal_sample(
    model,
    img: np.ndarray,
    valid: np.ndarray,
    prev1: np.ndarray | None = None,
    prev2: np.ndarray | None = None,
    n: int = 8,
    steps: int = 25,
    eta: float = 0.0,
    batch: int = 16,
    multiple: int = 16,
    seed: int | None = None,
    sd_eps: float = 0.02,
) -> torch.Tensor:
    """DDIM sampling for a temporal DiffUNet (cond_ch=5). Returns (n, H, W) CPU tensor."""
    device = next(model.parameters()).device
    H, W = img.shape
    img_t = torch.as_tensor(img, dtype=torch.float32)
    valid_t = torch.as_tensor(valid, dtype=torch.float32)
    ph, pw = (-H) % multiple, (-W) % multiple

    x = F.pad(torch.stack([img_t * valid_t, valid_t])[None], (0, pw, 0, ph), mode="reflect")
    mu_t, sd_t = standardise(x[:, :1], x[:, 1:], eps=sd_eps)
    mu_f, sd_f = float(mu_t.item()), float(sd_t.item())

    extra_np = make_extra_cond(prev1, prev2, img, valid, mu_f, sd_f)
    extra_p = F.pad(torch.from_numpy(extra_np)[None], (0, pw, 0, ph), mode="reflect").to(device)

    x = x.to(device)
    mu_t, sd_t = mu_t.to(device), sd_t.to(device)
    img_p, valid_p = x[:, :1], x[:, 1:]
    known = (img_p - mu_t) / sd_t * valid_p
    cond = torch.cat([known, valid_p, extra_p], dim=1)

    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()

    outs = []
    for start in range(0, n, batch):
        k = min(batch, n - start)
        c = cond.expand(k, -1, -1, -1)
        v_ = valid_p.expand(k, -1, -1, -1)
        kn = known.expand(k, -1, -1, -1)
        xt = torch.randn((k, 1, H + ph, W + pw), generator=gen).to(device)
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            a, s = (float(u) for u in alpha_sigma(t))
            an, sn = (float(u) for u in alpha_sigma(tn))
            xt = v_ * kn + (1 - v_) * xt
            vhat = model(xt, c, torch.full((k,), t, device=device))
            x0 = a * xt - s * vhat
            if sn <= 1e-8:
                xt = x0
                break
            e = s * xt + a * vhat
            ce = eta * (sn / s) * math.sqrt(max(1.0 - (a / an) ** 2, 0.0))
            noise = torch.randn(xt.shape, generator=gen).to(device) if ce > 0 else 0.0
            xt = an * x0 + math.sqrt(max(sn ** 2 - ce ** 2, 0.0)) * e + ce * noise
        xt = v_ * kn + (1 - v_) * xt
        outs.append(xt[:, 0, :H, :W] * sd_t[0, 0] + mu_t[0, 0])
    return torch.cat(outs).cpu()


@torch.no_grad()
def temporal_predict(
    model,
    img: np.ndarray,
    valid: np.ndarray,
    prev1: np.ndarray | None = None,
    prev2: np.ndarray | None = None,
    n: int = 8,
    steps: int = 25,
    eta: float = 0.0,
    batch: int = 16,
    seed: int | None = None,
    recon: str = "median",
    sd_eps: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (recon, std) as float32 (H, W) numpy arrays in [0, 1] space."""
    xs = temporal_sample(model, img, valid, prev1=prev1, prev2=prev2, n=n, steps=steps,
                         eta=eta, batch=batch, seed=seed, sd_eps=sd_eps)
    if recon == "mean":
        rec = xs.mean(0).numpy()
    elif recon == "median":
        rec = xs.median(0).values.numpy()
    elif recon == "sample":
        rec = xs[0].numpy()
    else:
        raise ValueError(f"unknown recon mode {recon!r}")
    std = xs.std(0, unbiased=n > 1).numpy() if n > 1 else np.zeros_like(rec)
    std = (1.0 - valid.astype(np.float32)) * std
    return np.clip(rec, 0.0, 1.0).astype(np.float32), std.astype(np.float32)
