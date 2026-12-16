"""Augmentation of clean scanning-microscope images (before any damage is added).

Only transforms that keep the image physically plausible for a raster scan:
  - flips: horizontal (scanning right-to-left) and vertical (lines in reverse order). Exact.
  - a small free rotation (+/- max_angle degrees) and a mild zoom, applied together as one
    affine resampling, sampled so the window never leaves the image (no empty corners).
  - a random crop position.

Left out on purpose (measured on our training images, see hackathon/README.md):
  - quarter turns: the data is anisotropic (rows differ ~1.9x more from line to line than
    pixels within a line: drift, line jumps, streaks along the fast axis). A 90 degree turn
    makes those streaks vertical, which never happens on the instrument.
  - contrast / brightness: every image is already stretched to the full [0, 1] range, so a gain
    only saturates pixels (13 % on average) and adds nothing.

Interpolation smooths the pixel noise a little, so part of the draws (1 - p_affine) keep the
original pixels exactly, and the zoom range stays narrow. Zooming out blurs first (anti-alias).
The damage mask is drawn afterwards and never rotated, so missing lines stay along the scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class AugConfig:
    p_flip: float = 0.5         # each of horizontal / vertical flip
    p_affine: float = 0.5       # small rotation + zoom (otherwise exact crop)
    max_angle: float = 10.0     # degrees
    zoom_min: float = 0.85      # < 1: zoom out (wider field)
    zoom_max: float = 1.2       # > 1: zoom in (magnified)


def _affine(img, out_shape, angle, zoom, rng):
    """Window of `out_shape` from `img`, rotated by `angle` (rad) and magnified by `zoom`.

    The zoom is raised if needed so the rotated window fits inside the image.
    Returns (output, effective zoom, centre y, centre x)."""
    H, W = img.shape
    h, w = out_shape
    ca, sa = abs(np.cos(angle)), abs(np.sin(angle))
    hu, hv = (h - 1) / 2, (w - 1) / 2
    # half-extent of the rotated window in source pixels, at zoom 1, along y and x
    ay, ax = hu * ca + hv * sa, hu * sa + hv * ca
    zoom = max(zoom, ay / ((H - 1) / 2), ax / ((W - 1) / 2))
    ey, ex = min(ay / zoom, (H - 1) / 2), min(ax / zoom, (W - 1) / 2)   # min: float round-off
    if zoom < 1:                                     # downsampling: blur against aliasing
        img = ndimage.gaussian_filter(img, sigma=0.5 * (1 / zoom - 1))
    cy = rng.uniform(ey, H - 1 - ey)
    cx = rng.uniform(ex, W - 1 - ex)
    # output (u, v) -> source (y, x) = centre + R(angle) @ ((u, v) - half) / zoom
    cos, sin = np.cos(angle), np.sin(angle)
    M = np.array([[cos, -sin], [sin, cos]]) / zoom
    offset = np.array([cy, cx]) - M @ np.array([hu, hv])
    out = ndimage.affine_transform(img, M, offset=offset, output_shape=(h, w), order=1, mode="nearest")
    return out, zoom, cy, cx


def augment(img: np.ndarray, out_shape, rng: np.random.Generator, cfg: AugConfig | None = None,
            return_params: bool = False):
    """Clean image in [0, 1] (H, W) -> augmented float32 image of `out_shape` (h, w) <= (H, W).

    return_params=True also returns a dict describing what was done (for a manifest)."""
    cfg = cfg or AugConfig()
    if isinstance(out_shape, int):
        out_shape = (out_shape, out_shape)
    h, w = out_shape
    p = {"flip_h": bool(rng.random() < cfg.p_flip), "flip_v": bool(rng.random() < cfg.p_flip)}
    if p["flip_h"]:
        img = img[:, ::-1]
    if p["flip_v"]:
        img = img[::-1, :]
    H, W = img.shape

    if rng.random() < cfg.p_affine:
        angle = rng.uniform(-cfg.max_angle, cfg.max_angle)
        zoom = float(np.exp(rng.uniform(np.log(cfg.zoom_min), np.log(cfg.zoom_max))))
        out, zoom, cy, cx = _affine(np.ascontiguousarray(img, dtype=np.float32), (h, w),
                                    np.deg2rad(angle), zoom, rng)
        p.update(angle=round(float(angle), 3), zoom=round(float(zoom), 4))
    else:
        y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        out = img[y:y + h, x:x + w]
        cy, cx = y + (h - 1) / 2, x + (w - 1) / 2
        p.update(angle=0.0, zoom=1.0)
    p.update(centre_y=round(float(cy), 2), centre_x=round(float(cx), 2))
    out = np.ascontiguousarray(out, dtype=np.float32)
    return (out, p) if return_params else out


# ----------------------------------------------------------------------------
# command line (shared by train.py, train_diffusion.py and make_augmented_dataset.py)
# ----------------------------------------------------------------------------

def add_aug_args(ap, flag: bool = True) -> None:
    g = ap.add_argument_group("augmentation" + (" (off unless --aug)" if flag else ""))
    if flag:
        g.add_argument("--aug", action="store_true", help="flips, small rotation, zoom and crop")
    g.add_argument("--aug-affine", type=float, default=AugConfig.p_affine,
                   help="probability of rotation + zoom (else exact pixels)")
    g.add_argument("--aug-angle", type=float, default=AugConfig.max_angle, help="max rotation (degrees)")
    g.add_argument("--aug-zoom", type=float, nargs=2, default=[AugConfig.zoom_min, AugConfig.zoom_max],
                   metavar=("MIN", "MAX"), help="zoom range (<1 out, >1 in)")


def aug_from_args(a) -> AugConfig | None:
    if not getattr(a, "aug", True):
        return None
    return AugConfig(p_affine=a.aug_affine, max_angle=a.aug_angle,
                     zoom_min=a.aug_zoom[0], zoom_max=a.aug_zoom[1])
