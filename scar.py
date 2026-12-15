#!/usr/bin/env python3
"""
scar.py - batch "scarring" (synthetic damage / missing-data masks) for microscopy images.

Turns clean images into damaged ones (missing pixels, lost scan lines, holes, dust)
so you can train and test image restoration / inpainting methods.

Mask convention used everywhere in this file:  True = DAMAGED / MISSING pixel.
Masks written to disk are 255 = damaged, 0 = kept (use --keep-convention to invert).

Quick start
-----------
  # every image in a folder, three methods combined into one scar per image
  python scar.py in_dir out_dir -m lakes -m blobs -m "lines:orientation=mixed;n_lines=40"

  # one output per method (good for comparing methods)
  python scar.py in_dir out_dir --mode each -m lakes -m random_rows -m fibonacci

  # a named recipe
  python scar.py in_dir out_dir --recipe afm_scan

  # random combinations of 1-3 methods with jittered parameters, 5 variants per image
  python scar.py in_dir out_dir --mode random --k 1-3 --variants 5 --max-coverage 0.5

  python scar.py --list          # show methods, defaults and recipes

Python API
----------
  from scar import make_mask, apply_scar, scar_array
  mask = make_mask(img.shape[:2], [("lakes", {}), ("random_rows", {"fraction": 0.2})], seed=0)
  scarred = apply_scar(img, mask, fill="nan")
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.draw import line as draw_line

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _scale(shape, ref=1000.0):
    """Pixel-size defaults refer to a 1000x1000 px image; rescale them to the actual size."""
    return min(shape) / ref


def _sc(v, s, lo=1):
    return max(lo, int(round(v * s)))


def _axis_len(shape, direction):
    return shape[0] if direction in ("horizontal", "rows", "h") else shape[1]


def _set_lines(mask, idx, direction):
    idx = np.unique(np.asarray(idx, dtype=int))
    idx = idx[(idx >= 0) & (idx < _axis_len(mask.shape, direction))]
    if direction in ("horizontal", "rows", "h"):
        mask[idx, :] = True
    else:
        mask[:, idx] = True
    return mask


# ----------------------------------------------------------------------------
# mask methods: fn(shape, rng, **params) -> bool (H, W), True = damaged
# ----------------------------------------------------------------------------

def m_cut(shape, rng, frac=0.8, side="below"):
    """Lose everything past a straight cut (e.g. scan aborted / tip crash).
    side: below | above | left | right. frac: position of the cut (0-1)."""
    H, W = shape
    m = np.zeros(shape, bool)
    r, c = int(frac * H), int(frac * W)
    if side == "below":
        m[r:, :] = True
    elif side == "above":
        m[:r, :] = True
    elif side == "right":
        m[:, c:] = True
    elif side == "left":
        m[:, :c] = True
    else:
        raise ValueError(f"cut: unknown side {side!r}")
    return m


def m_lakes(shape, rng, n_lakes=10, size_range=(10, 220), aspect_range=(0.5, 4.0),
            roughness=0.8, n_harmonics=34, relative=True):
    """Clustered lakes with ragged/torn borders.
    size_range is the semi-major axis in px for a 1000 px image (scaled if relative)."""
    H, W = shape
    s = _scale(shape) if relative else 1.0
    lo, hi = _sc(size_range[0], s), _sc(size_range[1], s)
    hi = max(hi, lo + 1)
    m = np.zeros(shape, bool)
    cy_c = rng.integers(H // 4, max(H // 4 + 1, 3 * H // 4))
    cx_c = rng.integers(W // 4, max(W // 4 + 1, 3 * W // 4))
    spread = max(H, W) // 4
    for _ in range(n_lakes):
        cy = int(np.clip(rng.normal(cy_c, spread), 0, H - 1))
        cx = int(np.clip(rng.normal(cx_c, spread), 0, W - 1))
        a = int(rng.integers(lo, hi + 1))
        aspect = rng.uniform(*aspect_range)
        b = max(1, int(a / aspect))
        angle = rng.uniform(0, np.pi)
        freqs = rng.integers(2, n_harmonics + 2, size=n_harmonics)
        amps = rng.uniform(0, roughness / n_harmonics, size=n_harmonics)
        phases = rng.uniform(0, 2 * np.pi, size=n_harmonics)
        # only evaluate inside the bounding box (identical result, much faster)
        R = int(np.ceil(max(a, b) * (1 + amps.sum()))) + 1
        y0, y1 = max(0, cy - R), min(H, cy + R + 1)
        x0, x1 = max(0, cx - R), min(W, cx + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dy, dx = yy - cy, xx - cx
        ca, sa = np.cos(angle), np.sin(angle)
        u = ca * dx + sa * dy
        v = -sa * dx + ca * dy
        dist = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        cand = dist <= 1.0 + amps.sum()          # only these pixels can be inside
        theta = np.arctan2(v[cand], u[cand])
        env = np.ones_like(theta)
        for amp, fr, ph in zip(amps, freqs, phases):
            env += amp * np.sin(fr * theta + ph)
        env = np.maximum(env, 0.05)  # roughness > 1 could otherwise give negative radius
        inside = np.zeros_like(cand)
        inside[cand] = dist[cand] <= env
        m[y0:y1, x0:x1] |= inside
    return m


def m_lines(shape, rng, n_lines=80, thickness=4, orientation="horizontal", relative=True):
    """Random straight lines: horizontal | vertical | diagonal | mixed."""
    H, W = shape
    t = _sc(thickness, _scale(shape)) if relative else int(thickness)
    m = np.zeros(shape, bool)
    for _ in range(n_lines):
        o = rng.choice(["horizontal", "vertical", "diagonal"]) if orientation == "mixed" else orientation
        if o == "horizontal":
            m[rng.integers(0, H), :] = True
        elif o == "vertical":
            m[:, rng.integers(0, W)] = True
        elif o == "diagonal":
            rr, cc = draw_line(rng.integers(0, H), rng.integers(0, W),
                               rng.integers(0, H), rng.integers(0, W))
            m[rr, cc] = True
        else:
            raise ValueError(f"lines: unknown orientation {o!r}")
    if t > 1:
        if orientation == "horizontal":
            st = np.ones((t, 1), bool)        # thicken across the line only
        elif orientation == "vertical":
            st = np.ones((1, t), bool)
        else:
            st = np.ones((t, t), bool)
        m = binary_dilation(m, structure=st)
    return m


def m_blobs(shape, rng, n_blobs=300, size_range=(1, 24), relative=True):
    """Many small discs: dead-pixel clusters / dust / contamination."""
    H, W = shape
    s = _scale(shape) if relative else 1.0
    lo, hi = _sc(size_range[0], s), _sc(size_range[1], s)
    hi = max(hi, lo)
    m = np.zeros(shape, bool)
    for _ in range(n_blobs):
        cy, cx = int(rng.integers(0, H)), int(rng.integers(0, W))
        r = int(rng.integers(lo, hi + 1))
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1] |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return m


def m_pixel_runs(shape, rng, fraction_lines=0.3, length_range=(5, 15), gap_range=(20, 80),
                 direction="horizontal", thickness=1):
    """Short runs of missing pixels along scan lines: e.g. 10 px missing, normal pixels,
    then 12 px missing somewhere further along, and so on (partial line dropouts).
    fraction_lines: share of lines that get runs (1.0 = every line).
    length_range: length of each missing run in px (inclusive).
    gap_range: normal pixels between two runs in px (inclusive).
    direction: horizontal (along rows) | vertical (along columns). thickness: lines per run."""
    m = np.zeros(shape, bool)
    horiz = direction in ("horizontal", "rows", "h")
    n_lines, line_len = (shape[0], shape[1]) if horiz else (shape[1], shape[0])
    k = int(round(n_lines * fraction_lines))
    lo, hi = int(length_range[0]), int(length_range[1])
    glo, ghi = int(gap_range[0]), int(gap_range[1])
    t = max(1, int(thickness))
    for line in rng.choice(n_lines, k, replace=False):
        pos = int(rng.integers(0, ghi + 1))               # random start, so lines don't line up
        while pos < line_len:
            L = int(rng.integers(lo, hi + 1))
            if horiz:
                m[line:line + t, pos:pos + L] = True
            else:
                m[pos:pos + L, line:line + t] = True
            pos += L + int(rng.integers(glo, ghi + 1))
    return m


def m_random_rows(shape, rng, fraction=0.3):
    """Exactly round(fraction*H) random full rows missing (scan-line dropout)."""
    n = int(round(shape[0] * fraction))
    return _set_lines(np.zeros(shape, bool), rng.choice(shape[0], n, replace=False), "rows")


def m_random_cols(shape, rng, fraction=0.1):
    n = int(round(shape[1] * fraction))
    return _set_lines(np.zeros(shape, bool), rng.choice(shape[1], n, replace=False), "cols")


def m_regular_rows(shape, rng, interval=4, offset=0, keep_every=False):
    """Periodic rows. keep_every=False: drop every interval-th row (1/interval missing).
    keep_every=True: KEEP only every interval-th row (undersampled scan, 1-1/interval missing)."""
    m = np.zeros(shape, bool)
    m[offset::interval, :] = True
    return ~m if keep_every else m


def m_regular_cols(shape, rng, interval=4, offset=0, keep_every=False):
    m = np.zeros(shape, bool)
    m[:, offset::interval] = True
    return ~m if keep_every else m


def m_fibonacci(shape, rng, num_terms=8, direction="horizontal", repeats=5, random_offset=False):
    """Lines at Fibonacci offsets (0,1,2,3,5,8,13,...) repeated `repeats` times, evenly spaced."""
    fib = [0, 1]
    while len(fib) < num_terms:
        fib.append(fib[-1] + fib[-2])
    terms = sorted(set(fib[:num_terms]))
    L = _axis_len(shape, direction)
    width = terms[-1] + 1
    period = max(width, L // repeats)
    start0 = int(rng.integers(0, period)) if random_offset else max(0, (L - period * (repeats - 1) - width) // 2)
    idx = [start0 + i * period + t for i in range(repeats) for t in terms]
    return _set_lines(np.zeros(shape, bool), idx, direction)


def m_geometric(shape, rng, a=1, r=2, num_terms=8, direction="horizontal", repeats=5, random_offset=False):
    """Lines at geometric offsets a*r^i (1,2,4,8,...) repeated exactly `repeats` times."""
    terms = sorted(set(int(a * r ** i) for i in range(num_terms)))
    L = _axis_len(shape, direction)
    period = max(1, L // repeats)
    start0 = int(rng.integers(0, period)) if random_offset else 0
    idx = [start0 + i * period + t for i in range(repeats) for t in terms]
    return _set_lines(np.zeros(shape, bool), idx, direction)


def m_from_file(shape, rng, path, invert=False, threshold=0.5):
    """Load a fixed mask (.npy / image). Default: nonzero = damaged. Use invert=True for
    masks saved with 1 = keep. Resized (nearest) if needed."""
    p = Path(path)
    arr = np.load(p) if p.suffix == ".npy" else read_image(p)
    arr = np.asarray(arr, float)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.max() > 1:
        arr = arr / arr.max()
    m = arr > threshold
    if invert:
        m = ~m
    if m.shape != tuple(shape):
        from skimage.transform import resize
        m = resize(m, shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
    return m


METHODS = {
    "cut": m_cut,
    "lakes": m_lakes,
    "lines": m_lines,
    "blobs": m_blobs,
    "random_rows": m_random_rows,
    "random_cols": m_random_cols,
    "pixel_runs": m_pixel_runs,
    "regular_rows": m_regular_rows,
    "regular_cols": m_regular_cols,
    "fibonacci": m_fibonacci,
    "geometric": m_geometric,
    "from_file": m_from_file,
}

DESCRIPTION = {
    "cut": "everything past a straight cut is lost (aborted scan, tip crash)",
    "lakes": "large clustered holes with torn borders (contamination, damage)",
    "lines": "random straight lines (scratches, glitches, dropped lines)",
    "blobs": "many small round spots (dust, dead pixels)",
    "random_rows": "random scan lines missing, exact fraction",
    "random_cols": "random columns missing, exact fraction",
    "pixel_runs": "short runs of missing pixels along scan lines (e.g. 10 px gone, normal, 12 px gone...)",
    "regular_rows": "every n-th row missing (or only every n-th kept = undersampling)",
    "regular_cols": "every n-th column missing (or only every n-th kept)",
    "fibonacci": "line groups at Fibonacci spacing (0,1,2,3,5,8,13...)",
    "geometric": "line groups at doubling spacing (1,2,4,8,...)",
    "from_file": "your own fixed mask from a .npy or image file",
}

# parameter samplers for --mode random (diversity for training data)
SAMPLERS = {
    "cut": lambda g: {"frac": float(g.uniform(0.6, 0.95)),
                      "side": str(g.choice(["below", "above", "left", "right"]))},
    "lakes": lambda g: {"n_lakes": int(g.integers(2, 12)),
                        "size_range": (int(g.integers(10, 40)), int(g.integers(60, 220))),
                        "roughness": float(g.uniform(0.2, 0.8))},
    "lines": lambda g: {"n_lines": int(g.integers(10, 80)), "thickness": int(g.integers(1, 6)),
                        "orientation": str(g.choice(["horizontal", "vertical", "diagonal", "mixed"]))},
    "blobs": lambda g: {"n_blobs": int(g.integers(50, 400)),
                        "size_range": (1, int(g.integers(6, 30)))},
    "random_rows": lambda g: {"fraction": float(g.uniform(0.05, 0.4))},
    "random_cols": lambda g: {"fraction": float(g.uniform(0.05, 0.3))},
    "pixel_runs": lambda g: {"fraction_lines": float(g.uniform(0.1, 0.6)),
                             "length_range": (int(g.integers(2, 8)), int(g.integers(10, 25))),
                             "gap_range": (int(g.integers(10, 30)), int(g.integers(40, 120))),
                             "direction": str(g.choice(["horizontal", "vertical"]))},
    "regular_rows": lambda g: {"interval": int(g.integers(2, 8)), "offset": int(g.integers(0, 2))},
    "regular_cols": lambda g: {"interval": int(g.integers(2, 8)), "offset": int(g.integers(0, 2))},
    "fibonacci": lambda g: {"num_terms": int(g.integers(5, 9)), "repeats": int(g.integers(3, 8)),
                            "direction": str(g.choice(["horizontal", "vertical"])), "random_offset": True},
    "geometric": lambda g: {"num_terms": int(g.integers(4, 8)), "repeats": int(g.integers(3, 8)),
                            "direction": str(g.choice(["horizontal", "vertical"])), "random_offset": True},
}

RECIPES = {
    # SPM / AFM-like damage
    "afm_scan": [("random_rows", {"fraction": 0.10}),
                 ("lines", {"orientation": "horizontal", "n_lines": 15, "thickness": 3})],
    "undersampled_2x": [("regular_rows", {"interval": 2})],
    "undersampled_4x": [("regular_rows", {"interval": 4, "keep_every": True})],
    "aborted_scan": [("cut", {"frac": 0.75, "side": "below"}), ("random_rows", {"fraction": 0.05})],
    # STEM / detector-like damage
    "detector_dust": [("blobs", {})],
    "torn": [("lakes", {})],
    "stem_mixed": [("lakes", {"n_lakes": 4}), ("blobs", {"n_blobs": 150}),
                   ("lines", {"orientation": "mixed", "n_lines": 20, "thickness": 3})],
    # area + line damage, all at once
    "everything": [("cut", {"frac": 0.8}), ("lines", {}), ("lakes", {}), ("blobs", {})],
    # structured line patterns
    "structured_lines": [("fibonacci", {}), ("geometric", {"direction": "vertical"})],
    # partial line dropouts: short missing runs on many scan lines
    "pixel_dropouts": [("pixel_runs", {"fraction_lines": 0.5, "length_range": (8, 14)})],
}


# ----------------------------------------------------------------------------
# core API
# ----------------------------------------------------------------------------

def make_mask(shape, specs, seed=None):
    """Union of several methods. specs: list of (method_name, params_dict)."""
    rng = np.random.default_rng(seed)
    shape = tuple(int(x) for x in shape[:2])
    m = np.zeros(shape, bool)
    for name, params in specs:
        if name not in METHODS:
            raise KeyError(f"unknown method {name!r}; choose from {sorted(METHODS)}")
        m |= METHODS[name](shape, rng, **params)
    return m


def random_specs(rng, k=(1, 3), pool=None):
    pool = list(pool or SAMPLERS)
    n = int(rng.integers(k[0], k[1] + 1))
    names = rng.choice(pool, size=min(n, len(pool)), replace=False)
    return [(str(nm), SAMPLERS[str(nm)](rng)) for nm in names]


def apply_scar(img, mask, fill="black", value=0.0, rng=None):
    """Return a damaged copy of img. mask: (H, W) bool, True = damaged.
    fill: black (default) | white | zero | nan | mean | min | max | value | noise. Works on (H,W), (H,W,C) and (N,H,W)."""
    a = np.asarray(img)
    out = a.astype(np.float64)
    if a.ndim == 2:
        idx = mask
    elif a.ndim == 3 and a.shape[-1] > 4:            # (N, H, W) stack / multi-channel SPM
        idx = np.broadcast_to(mask[None], a.shape)
    else:                                            # (H, W, C) colour
        idx = np.broadcast_to(mask[..., None], a.shape)
    valid = out[~idx]
    if fill == "black":      # darkest value: 0 for integer images, data minimum for float images
        out[idx] = 0 if np.issubdtype(a.dtype, np.integer) else np.nanmin(out)
    elif fill == "white":    # brightest value present in the image
        out[idx] = np.nanmax(out)
    elif fill == "zero":
        out[idx] = 0
    elif fill == "nan":
        out[idx] = np.nan
    elif fill == "mean":
        out[idx] = np.nanmean(valid) if valid.size else 0
    elif fill == "min":
        out[idx] = np.nanmin(valid) if valid.size else 0
    elif fill == "max":
        out[idx] = np.nanmax(valid) if valid.size else 0
    elif fill == "value":
        out[idx] = value
    elif fill == "noise":
        rng = rng or np.random.default_rng()
        mu, sd = (np.nanmean(valid), np.nanstd(valid)) if valid.size else (0, 1)
        out[idx] = rng.normal(mu, sd, size=int(idx.sum()))
    else:
        raise ValueError(f"unknown fill {fill!r}")
    if a.ndim == 3 and a.shape[-1] in (2, 4):          # keep the alpha channel untouched
        out[..., -1] = a[..., -1]
    if fill == "nan":   # NaN needs floats; pick one that holds every original value exactly
        if np.issubdtype(a.dtype, np.floating):
            return out.astype(a.dtype)
        small = a.dtype.itemsize <= 2          # 8/16-bit integers fit exactly in float32
        return out.astype(np.float32 if small else np.float64)
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        return np.clip(np.round(out), info.min, info.max).astype(a.dtype)
    return out.astype(a.dtype)


def scar_array(img, specs, seed=None, fill="black"):
    """Convenience: build mask for img and apply it. Returns (scarred, mask)."""
    shape = spatial_shape(img)
    mask = make_mask(shape, specs, seed)
    return apply_scar(img, mask, fill=fill, rng=np.random.default_rng(seed)), mask


def spatial_shape(a):
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] > 4:
        return a.shape[1:]
    return a.shape[:2]


def compress_rows(img, mask):
    """Drop fully-missing rows (what an undersampled scan actually records). Returns (img, kept_rows)."""
    full = mask.all(axis=1)
    kept = np.where(~full)[0]
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[-1] > 4:
        return a[:, kept, :], kept
    return a[kept], kept


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def read_image(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p)
    if ext in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    im = Image.open(p)
    if im.mode in ("P", "LA", "PA", "CMYK", "YCbCr"):
        im = im.convert("RGBA" if "A" in im.mode else "RGB")
    return np.asarray(im)


def lossless_ext(arr, ext):
    """Pick a file type that stores `arr` bit-exactly. PNG only for 8-bit (gray/RGB/RGBA)
    and 16-bit gray; everything else (float, int16/32, 16-bit colour, NaN) goes to TIFF.
    JPG is never written because it is lossy."""
    ext = ext.lower()
    if ext in (".npy", ".tif", ".tiff"):
        return ext
    a = np.asarray(arr)
    png_ok = (a.dtype == np.uint8 and (a.ndim == 2 or (a.ndim == 3 and a.shape[-1] in (3, 4)))) or \
             (a.dtype == np.uint16 and a.ndim == 2)
    return ".png" if png_ok else ".tif"


def read_tiff_meta(path):
    """Physical pixel size (resolution tags) of a TIFF, so it can be written back unchanged."""
    try:
        import tifffile
        with tifffile.TiffFile(path) as t:
            tags = t.pages[0].tags
            if "XResolution" in tags and "YResolution" in tags:
                meta = {"resolution": (tags["XResolution"].value, tags["YResolution"].value)}
                if "ResolutionUnit" in tags:
                    meta["resolutionunit"] = tags["ResolutionUnit"].value
                return meta
    except Exception:  # noqa: BLE001
        pass
    return {}


def write_image(path, arr, tiff_meta=None, verify=True):
    """Save without any loss: same size, same bit depth, same values. If the requested file type
    cannot hold the data exactly, a lossless one is used instead. Returns the path written.
    verify=True reads the file back and checks it is identical to `arr`."""
    p = Path(path)
    ext = lossless_ext(arr, p.suffix)
    p = p.with_suffix(ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr)
    if ext == ".npy":
        np.save(p, a)
    elif ext in (".tif", ".tiff"):
        import tifffile
        kw = dict(tiff_meta or {})
        if a.ndim == 3 and a.shape[-1] in (3, 4) and a.dtype in (np.uint8, np.uint16):
            kw["photometric"] = "rgb"
        elif a.ndim >= 2:
            kw.setdefault("photometric", "minisblack")
        try:
            tifffile.imwrite(p, a, **kw)
        except Exception:  # noqa: BLE001  - unusual metadata: write pixels only
            tifffile.imwrite(p, a)
    else:
        from PIL import Image
        Image.fromarray(a).save(p, compress_level=6)   # PNG is lossless at every level
    if verify:
        back = read_image(p)
        same = back.shape == a.shape and back.dtype == a.dtype and \
            np.array_equal(back, a, equal_nan=np.issubdtype(a.dtype, np.floating))
        if not same:
            raise IOError(f"lossless check failed for {p}: saved file differs from the data")
    return p


def to_uint8(a):
    a = np.asarray(a, float)
    lo, hi = np.nanpercentile(a, 0.5), np.nanpercentile(a, 99.5)
    a = np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)
    return np.nan_to_num(a * 255).astype(np.uint8)


def resize_to(a, size):
    from skimage.transform import resize
    H, W = (size, size) if isinstance(size, int) else size
    if a.ndim == 3 and a.shape[-1] > 4:
        tgt = (a.shape[0], H, W)
    else:
        tgt = (H, W) + a.shape[2:]
    out = resize(a.astype(float), tgt, order=1, preserve_range=True, anti_aliasing=True)
    if np.issubdtype(a.dtype, np.integer):
        return np.round(out).astype(a.dtype)
    return out.astype(a.dtype)


def preview(path, original, scarred, mask, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show2d(a):
        a = np.asarray(a, float)
        if a.ndim == 3 and a.shape[-1] > 4:
            a = a[0]
        if a.ndim == 3:
            a = a[..., :3]
            lo, hi = np.nanmin(a), np.nanmax(a)
            return np.nan_to_num((a - lo) / (hi - lo + 1e-12)), None
        return a, "gray"

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for axi, (im, t) in zip(ax, [(original, "original"), (scarred, "scarred"), (mask, "mask (white = damaged)")]):
        d, cmap = show2d(im)
        axi.imshow(d, cmap=cmap, interpolation="nearest")
        axi.set_title(t)
        axi.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _split_top(s, sep):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def parse_spec(text):
    """'lines:orientation=mixed;n_lines=40;size_range=(10,220)' -> ('lines', {...}).
    ',' also works as separator outside brackets."""
    name, _, rest = text.partition(":")
    name = name.strip()
    params = {}
    if rest.strip():
        parts = []
        for chunk in _split_top(rest, ";"):
            parts += _split_top(chunk, ",")
        for kv in parts:
            if not kv.strip():
                continue
            k, _, v = kv.partition("=")
            v = v.strip()
            try:
                params[k.strip()] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                params[k.strip()] = v
    return name, params


def _range(text):
    a, _, b = str(text).partition("-")
    return int(a), int(b or a)


def _tag(specs):
    return "+".join(n for n, _ in specs)


def _jsonable(specs):
    return [[n, {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}] for n, p in specs]


def list_methods():
    import inspect
    print("METHODS (True/255 = damaged)\n")
    for n, f in METHODS.items():
        sig = inspect.signature(f)
        defaults = ", ".join(k if v.default is inspect.Parameter.empty else f"{k}={v.default!r}"
                             for k, v in list(sig.parameters.items())[2:])
        print(f"  {n:13s} {defaults}")
        print(f"  {'':13s} <- {DESCRIPTION[n]}")
    print("\nRECIPES\n")
    for n, specs in RECIPES.items():
        print(f"  {n:17s} " + " + ".join(f"{m}{p if p else ''}" for m, p in specs))


def gallery(img_path, out_path, seed=0, fill="black"):
    """One panel per method (defaults) plus every recipe, on a single image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = read_image(img_path)
    shape = spatial_shape(img)
    entries = [(n, [(n, {})]) for n in METHODS if n != "from_file"] + \
              [(f"recipe: {n}", sp) for n, sp in RECIPES.items()]
    cols = 5
    rows = int(np.ceil(len(entries) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for axi in ax.ravel():
        axi.axis("off")
    for axi, (title, sp) in zip(ax.ravel(), entries):
        mask = make_mask(shape, sp, seed=seed)
        s = apply_scar(img, mask, fill=fill)
        d = np.asarray(s, float)
        if d.ndim == 3 and d.shape[-1] > 4:
            d = d[0]
        if d.ndim == 3:
            d = d[..., :3] / (np.nanmax(d) or 1)
        axi.imshow(d, cmap=None if d.ndim == 3 else "gray", interpolation="nearest")
        axi.set_title(f"{title}\n{mask.mean():.1%} damaged", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="image file or folder")
    ap.add_argument("output", nargs="?", help="output folder")
    ap.add_argument("-m", "--method", action="append", default=[],
                    help="method spec, repeatable: name or name:key=val;key=val")
    ap.add_argument("--recipe", action="append", default=[], help=f"named recipe(s): {', '.join(RECIPES)}")
    ap.add_argument("--recipe-file", help="JSON file: {\"name\": [[method, {params}], ...], ...}")
    ap.add_argument("--mode", choices=["combine", "each", "random"], default="combine",
                    help="combine: union of all given methods (default); each: one output per method/recipe; "
                         "random: random method combos with jittered params")
    ap.add_argument("--k", default="1-3", help="random mode: number of methods per combo, e.g. 2 or 1-3")
    ap.add_argument("--pool", default="", help="random mode: comma list of methods to draw from (default all)")
    ap.add_argument("--variants", type=int, default=1, help="outputs per image per spec (different seeds)")
    ap.add_argument("--max-coverage", type=float, default=None, help="resample if damaged fraction exceeds this")
    ap.add_argument("--min-coverage", type=float, default=None, help="resample if damaged fraction is below this")
    ap.add_argument("--fill", default="black",
                    choices=["black", "white", "zero", "nan", "mean", "min", "max", "value", "noise"],
                    help="value given to damaged pixels: black (default), white, zero, nan, mean, min, max, "
                         "value (with --fill-value) or noise")
    ap.add_argument("--fill-value", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0, help="base seed (outputs are reproducible)")
    ap.add_argument("--resize", default=None,
                    help="resize before scarring, e.g. 256 or 256x512 (changes your pixels: only use if your model needs it)")
    ap.add_argument("--format", default="same",
                    help="output format: same | png | tif | npy. Saving is always lossless: if the format cannot hold "
                         "the data exactly (e.g. float or 16-bit colour in PNG, any JPG) TIFF/PNG is used instead")
    ap.add_argument("--keep-convention", action="store_true", help="write masks as 255 = kept, 0 = damaged")
    ap.add_argument("--save-mask-npy", action="store_true", help="also save the boolean mask as .npy")
    ap.add_argument("--compressed", action="store_true",
                    help="also save row-compressed image with fully missing rows removed (only when such rows exist)")
    ap.add_argument("--preview", action="store_true", help="save original|scarred|mask preview PNGs")
    ap.add_argument("--recursive", action="store_true", help="search input folder recursively")
    ap.add_argument("--list", action="store_true", help="list methods and recipes and exit")
    ap.add_argument("--gallery", metavar="OUT_PNG",
                    help="render every method + recipe on the INPUT image into one PNG and exit")
    a = ap.parse_args(argv)

    if a.list:
        list_methods()
        return 0
    if a.gallery:
        if not a.input:
            ap.error("--gallery needs an input image")
        gallery(a.input, a.gallery, seed=a.seed, fill=a.fill)
        print(f"gallery -> {a.gallery}")
        return 0
    if not a.input or not a.output:
        ap.error("input and output are required (or use --list / --gallery)")

    recipes = dict(RECIPES)
    if a.recipe_file:
        for n, specs in json.loads(Path(a.recipe_file).read_text()).items():
            recipes[n] = [(m, dict(p)) for m, p in specs]

    method_specs = [parse_spec(s) for s in a.method]
    for n, _ in method_specs:
        if n not in METHODS:
            ap.error(f"unknown method {n!r}. Use --list.")
    recipe_specs = []
    for r in a.recipe:
        if r not in recipes:
            ap.error(f"unknown recipe {r!r}. Use --list.")
        recipe_specs.append((r, recipes[r]))

    # list of (label, specs or None for random)
    jobs = []
    if a.mode == "random":
        jobs = [("random", None)]
    elif a.mode == "each":
        jobs, seen = [], {}
        for n, sp in [(n, [(n, p)]) for n, p in method_specs] + recipe_specs:
            seen[n] = seen.get(n, 0) + 1          # same method twice with other settings -> lakes, lakes_2
            jobs.append((n if seen[n] == 1 else f"{n}_{seen[n]}", sp))
    else:
        combined = list(method_specs)
        for _, sp in recipe_specs:
            combined += sp
        label = "+".join([r for r, _ in recipe_specs] + [n for n, _ in method_specs])
        jobs = [(label, combined)]
    if a.mode != "random" and not any(sp for _, sp in jobs):
        ap.error("give at least one -m/--method or --recipe (or use --mode random)")

    inp, out = Path(a.input), Path(a.output)
    if inp.is_dir():
        it = inp.rglob("*") if a.recursive else inp.iterdir()
        files = sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXTS)
    else:
        files = [inp]
    if not files:
        ap.error(f"no images found in {inp}")

    k = _range(a.k)
    pool = [p.strip() for p in a.pool.split(",") if p.strip()] or None
    size = None
    if a.resize:
        h, _, w = a.resize.lower().partition("x")
        size = (int(h), int(w or h))

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fi, f in enumerate(files):
        try:
            img = read_image(f)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {f.name}: {e}", file=sys.stderr)
            continue
        if size:
            img = resize_to(img, size)
        shape = spatial_shape(img)
        stem = f.stem
        ext = f.suffix.lower() if a.format == "same" else "." + a.format.lstrip(".")
        tmeta = read_tiff_meta(f) if (f.suffix.lower() in (".tif", ".tiff") and not size) else {}

        for label, specs in jobs:
            for v in range(a.variants):
                seed = (a.seed * 1_000_003 + zlib.crc32(f"{stem}|{label}|{v}".encode())) % (2**32)
                tries = 0
                while True:
                    rng = np.random.default_rng(seed + tries)
                    sp = random_specs(rng, k, pool) if specs is None else specs
                    mask = make_mask(shape, sp, seed=int(rng.integers(2**32)))
                    cov = float(mask.mean())
                    ok = (a.max_coverage is None or cov <= a.max_coverage) and \
                         (a.min_coverage is None or cov >= a.min_coverage)
                    tries += 1
                    if ok or tries >= 50:
                        break
                if not ok:
                    print(f"[warn] {stem} {label}: coverage {cov:.3f} outside limits after 50 tries",
                          file=sys.stderr)
                scarred = apply_scar(img, mask, fill=a.fill, value=a.fill_value,
                                     rng=np.random.default_rng(seed))
                tag = (_tag(sp) if specs is None else label) or "scar"
                name = f"{stem}__{tag}" + (f"__v{v}" if a.variants > 1 else "")
                saved = write_image(out / f"{name}{ext}", scarred, tiff_meta=tmeta)
                mimg = (~mask if a.keep_convention else mask).astype(np.uint8) * 255
                write_image(out / "masks" / f"{name}_mask.png", mimg)
                if a.save_mask_npy:
                    np.save(out / "masks" / f"{name}_mask.npy", mask)
                kept_rows = ""
                if a.compressed and mask.all(axis=1).any():
                    comp, kept = compress_rows(scarred, mask)
                    write_image(out / "compressed" / f"{name}_compressed{ext}", comp, tiff_meta=tmeta)
                    np.save(out / "compressed" / f"{name}_kept_rows.npy", kept)
                    kept_rows = len(kept)
                if a.preview:
                    preview(out / "previews" / f"{name}.png", img, scarred, mask,
                            f"{stem} | {tag} | coverage {cov:.1%}")
                rows.append({"source": str(f), "output": saved.name, "mask": f"masks/{name}_mask.png",
                             "label": label, "variant": v, "seed": seed, "coverage": round(cov, 5),
                             "shape": "x".join(map(str, shape)), "dtype": str(scarred.dtype), "fill": a.fill,
                             "kept_rows": kept_rows, "specs": json.dumps(_jsonable(sp))})
        print(f"[{fi + 1}/{len(files)}] {f.name}")

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["source"])
        w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} scarred images -> {out}  (all saved losslessly and checked; "
          f"manifest.csv has methods, params, seeds, coverage)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
