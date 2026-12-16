"""Loading images, normalising them and generating random damage on the fly."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]          # repository root (hackathon/inpainting/data.py)
sys.path.insert(0, str(ROOT))
from scar import RECIPES, make_mask, random_specs, read_image  # noqa: E402

# Damage recipes used for the val/test sets: also drawn during training so the model sees
# the same kinds of damage (the masks themselves are always new random draws).
EVAL_RECIPES = ["afm_scan", "undersampled_2x", "undersampled_4x", "aborted_scan",
                "detector_dust", "torn", "structured_lines", "pixel_dropouts"]


# ----------------------------------------------------------------------------
# images <-> model space
# ----------------------------------------------------------------------------

def to_gray(a: np.ndarray) -> np.ndarray:
    """(H,W) stays, (H,W,C) -> first channel (the 2022 TIFFs are grey repeated 3 times)."""
    return a[..., 0] if a.ndim == 3 else a


def dtype_max(a: np.ndarray) -> float:
    return float(np.iinfo(a.dtype).max) if np.issubdtype(a.dtype, np.integer) else 1.0


def normalise(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw image -> float32 grey in [0, 1] (divided by the dtype maximum) and that maximum."""
    m = dtype_max(a)
    return to_gray(a).astype(np.float32) / m, m


def denormalise(x: np.ndarray, like: np.ndarray, scale: float) -> np.ndarray:
    """Model-space (H,W) -> same shape and dtype as `like`."""
    out = x.astype(np.float64) * scale
    if np.issubdtype(like.dtype, np.integer):
        info = np.iinfo(like.dtype)
        out = np.clip(np.round(out), info.min, info.max)
    out = out.astype(like.dtype)
    if like.ndim == 3:
        out = np.repeat(out[..., None], like.shape[-1], axis=-1)
    return out


def read_mask(path: str | Path) -> np.ndarray:
    m = read_image(path)
    if m.ndim == 3:
        m = m[..., 0]
    return m > (m.max() / 2 if m.max() > 1 else 0.5)   # True = damaged


# ----------------------------------------------------------------------------
# random damage
# ----------------------------------------------------------------------------

def sample_mask(shape, rng: np.random.Generator, min_cov=0.02, max_cov=0.85) -> np.ndarray:
    """A random damage mask (True = missing), mixing three sources:
    random scar.py combinations, the evaluation recipes, and strong undersampling (up to 1 row in 6)."""
    m = None
    for _ in range(10):
        r = rng.random()
        if r < 0.45:
            specs = random_specs(rng, k=(1, 3))
        elif r < 0.75:
            specs = list(RECIPES[str(rng.choice(EVAL_RECIPES))])
        else:
            specs = [("regular_rows", {"interval": int(rng.integers(2, 7)),
                                       "offset": int(rng.integers(0, 2)), "keep_every": True})]
            if rng.random() < 0.5:
                specs += random_specs(rng, k=(1, 1))
        m = make_mask(shape, specs, seed=int(rng.integers(2**31)))
        if min_cov <= m.mean() <= max_cov:
            return m
    return m


# ----------------------------------------------------------------------------
# datasets
# ----------------------------------------------------------------------------

def clean_paths(split: str, manifest=ROOT / "data" / "split_manifest.csv") -> list[Path]:
    with open(manifest, newline="") as fh:
        return [ROOT / r["clean_path"] for r in csv.DictReader(fh) if r["split"] == split]


class RandomDamageDataset(Dataset):
    """Clean images + fresh random damage at every draw: (input, valid, target[, mu, sd])."""

    def __init__(self, paths, crop=128, samples_per_epoch=1000, seed=0, aug=None,
                 return_stats=False, sd_eps=0.02):
        """aug: None = flips + crop only (as before), or an augment.AugConfig (rotation, zoom...).
        return_stats: also return mean and std of the measured pixels of the full frame (diffusion)."""
        self.images = [normalise(read_image(p))[0] for p in paths]
        self.crop = crop
        self.n = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.aug = aug
        self.return_stats = return_stats
        self.sd_eps = sd_eps

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = self.rng
        img = self.images[int(rng.integers(len(self.images)))]
        if self.aug is not None:
            return self._augmented(img, rng)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1, :]
        mask = sample_mask(img.shape, rng)          # damage made on the full frame, then cropped
        valid_full = (~mask).astype(np.float32)
        H, W = img.shape
        c = self.crop
        y, x = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        crop = np.ascontiguousarray(img[y:y + c, x:x + c])
        valid = np.ascontiguousarray(valid_full[y:y + c, x:x + c])
        return self._pack(crop, valid, img, valid_full)

    def _augmented(self, full, rng):
        from .augment import augment
        c = self.crop
        img = augment(full, c, rng, self.aug)
        # damage drawn on a frame the size of the original image (same statistics as the
        # val/test damage), never rotated: lines stay in the scan direction
        H, W = full.shape
        mask = sample_mask((H, W), rng)
        valid_full = (~mask).astype(np.float32)
        y, x = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        valid = np.ascontiguousarray(valid_full[y:y + c, x:x + c])
        # stats from the full frame and its mask, as at inference: augment() only flips,
        # rotates, zooms and crops (no intensity change), so the value distribution is kept
        return self._pack(img, valid, full, valid_full)

    def _measured_stats(self, img, valid):
        """Mean and std of the measured pixels of a full frame (the diffusion model's scaling)."""
        n = float(valid.sum())
        if n < 16:
            return 0.5, 0.25
        mu = float((img * valid).sum() / n)
        var = float((((img - mu) * valid) ** 2).sum() / n)
        return mu, max(float(np.sqrt(var)), self.sd_eps)

    def _pack(self, crop, valid, full, valid_full):
        out = (torch.from_numpy(crop * valid)[None], torch.from_numpy(valid)[None],
               torch.from_numpy(crop)[None])
        if not self.return_stats:
            return out
        mu, sd = self._measured_stats(full, valid_full)
        return (*out, torch.tensor([mu], dtype=torch.float32), torch.tensor([sd], dtype=torch.float32))


def _seed_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)


def scarred_rows(manifest: str | Path) -> list[dict]:
    """Rows of a scar.py manifest with absolute paths for the scarred image, mask and clean source."""
    manifest = Path(manifest)
    base = manifest.parent
    rows = []
    with open(manifest, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({**r,
                         "scarred_path": base / r["output"],
                         "mask_path": base / r["mask"],
                         "clean_path": ROOT / r["source"],
                         "stem": Path(r["output"]).stem})
    return rows
