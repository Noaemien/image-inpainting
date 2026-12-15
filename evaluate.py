#!/usr/bin/env python3
"""
evaluate.py - score reconstructed images against the ground truth.

For every reconstructed image it loads the clean ground-truth image and the mask, and computes
on the MISSING pixels (where the mask is white) - these are the numbers to report:

  Accuracy      MSE, MAE, NRMSE, max error, PSNR        (how close each pixel is)
  Structure     SSIM, Pearson correlation                (does it follow the real pattern)
  Sharpness     gradient correlation                     (edges kept, not blurred)
  Realism       value-distribution distance              (same heights/intensities as real data)
                spectrum error (whole image)             (same texture / lattice frequencies)

The main accuracy/structure metrics are also given on the whole image, for reference only:
they look better because most pixels were measured and never changed.

With --uncertainty (per-pixel std or similar):
  uncertainty_vs_error_Pearson   high = the method is unsure exactly where it is wrong
  coverage_90                    share of missing pixels whose error is within 1.645 x std
                                 (ideal 0.90; lower = overconfident, higher = too cautious)

Usage
-----
  # 1) whole folder, using the manifest.csv written by scar.py
  python evaluate.py --manifest scarred/manifest.csv --recon my_reconstructions/

     my_reconstructions/ must contain one file per scarred image, with the same name
     as the scarred image (any lossless extension: .tif .png .npy).

  # 2) one image
  python evaluate.py --gt images/19.tif --recon recon/19__lakes.tif --mask scarred/masks/19__lakes_mask.png

  # 3) two folders with identical file names (+ optional mask folder with <name>_mask.png)
  python evaluate.py --gt clean/ --recon recon/ --mask masks/

Optional: --uncertainty <folder or file> with a per-pixel uncertainty map (e.g. std) for each
reconstruction, same file name. Adds the correlation between uncertainty and the real error
(higher = the method knows where it is wrong).

Results: printed summary + a CSV (default: evaluation.csv next to the reconstructions).

Python
------
  from evaluate import compute_metrics
  scores = compute_metrics(ground_truth, reconstruction, mask)   # mask: True = missing
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity

EXTS = (".tif", ".tiff", ".png", ".npy", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------

def load(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p)
    if ext in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    return np.asarray(Image.open(p))


def load_mask(path, shape):
    m = load(path)
    if m.ndim == 3:
        m = m[..., 0]
    m = m > (m.max() / 2 if m.max() > 1 else 0.5)
    if m.shape != tuple(shape):
        raise ValueError(f"mask {Path(path).name} is {m.shape}, image is {shape}")
    return m


def find_file(folder, stem):
    """File in `folder` whose name (without extension) is `stem`."""
    for ext in EXTS:
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _channels_last(a):
    """(C,H,W) stacks -> (H,W,C); (H,W) and (H,W,C) unchanged."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3 and a.shape[0] < a.shape[-1] and a.shape[-1] > 4:
        a = np.moveaxis(a, 0, -1)
    return a


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

def _corr(a, b):
    """Pearson correlation; 0 when the prediction is flat but the truth is not (no information)."""
    a, b = np.ravel(a), np.ravel(b)
    if a.size < 2:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa == 0 and sb == 0:
        return 1.0 if np.allclose(a, b) else 0.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _gray(a):
    return a.mean(axis=-1) if a.ndim == 3 else a


def _radial_psd(img):
    f = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    p = np.abs(f) ** 2
    H, W = img.shape
    y, x = np.indices((H, W))
    r = np.hypot(y - H // 2, x - W // 2).astype(int)
    n = min(H, W) // 2
    sums = np.bincount(r.ravel(), p.ravel(), minlength=n + 1)[1:n]   # skip the DC term
    counts = np.bincount(r.ravel(), minlength=n + 1)[1:n]
    return sums / np.maximum(counts, 1)


def _spectrum_error(gt2d, rec2d):
    """Mean |log10 PSD_gt - log10 PSD_rec| over spatial frequencies. 0 = identical texture;
    blurred fills lose high frequencies and score worse."""
    a, b = _radial_psd(gt2d), _radial_psd(rec2d)
    eps = 1e-12 * max(a.max(), 1e-30)
    return float(np.mean(np.abs(np.log10(a + eps) - np.log10(b + eps))))


def compute_metrics(gt, recon, mask=None, uncertainty=None, data_range=None):
    """Return a dict of metrics.

    gt, recon   : arrays of the same shape: (H,W), (H,W,C) or (C,H,W)
    mask        : (H,W) bool, True = missing pixel. None = whole image.
    uncertainty : optional (H,W) or same shape as recon, e.g. per-pixel std.
    data_range  : max - min of the ground truth by default (needed for PSNR and SSIM).
    """
    gt, recon = _channels_last(gt), _channels_last(recon)
    if gt.shape != recon.shape:
        raise ValueError(f"shape mismatch: ground truth {gt.shape} vs reconstruction {recon.shape}")
    if np.isnan(recon).any():
        raise ValueError("reconstruction contains NaN: fill every missing pixel")
    H, W = gt.shape[:2]
    if mask is None:
        mask = np.ones((H, W), bool)
    mask = np.asarray(mask, bool)
    if mask.shape != (H, W):
        raise ValueError(f"mask shape {mask.shape} does not match image {(H, W)}")
    if data_range is None:
        data_range = float(np.nanmax(gt) - np.nanmin(gt)) or 1.0

    multichannel = gt.ndim == 3
    _, ssim_map = structural_similarity(gt, recon, data_range=data_range, full=True,
                                        channel_axis=-1 if multichannel else None)
    if multichannel:
        ssim_map = ssim_map.mean(axis=-1)

    def block(sel, prefix, extra=False):
        g, r = gt[sel], recon[sel]
        keys = ["MSE", "PSNR", "SSIM", "Pearson"] + (["MAE", "NRMSE", "max_error"] if extra else [])
        if g.size == 0:
            return {f"{prefix}{k}": np.nan for k in keys}
        d = g - r
        mse = float(np.mean(d ** 2))
        psnr = float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))
        pearson = _corr(g, r)
        res = {f"{prefix}MSE": mse, f"{prefix}PSNR": psnr,
               f"{prefix}SSIM": float(ssim_map[sel].mean()), f"{prefix}Pearson": pearson}
        if extra:
            res[f"{prefix}MAE"] = float(np.mean(np.abs(d)))
            res[f"{prefix}NRMSE"] = float(np.sqrt(mse) / data_range)
            res[f"{prefix}max_error"] = float(np.max(np.abs(d)))
        return res

    out = {"missing_fraction": float(mask.mean())}
    out.update(block(mask, "", extra=True))                  # the numbers to report
    out.update(block(np.ones_like(mask), "full_"))           # reference only

    # sharpness: are the edges inside the gaps real, or blurred away?
    g2, r2 = _gray(gt), _gray(recon)
    gg = np.hypot(*np.gradient(g2))
    gr = np.hypot(*np.gradient(r2))
    a, b = gg[mask], gr[mask]
    out["gradient_Pearson"] = _corr(a, b)

    # realism: same distribution of values (heights / intensities) in the gaps, as a fraction of the range
    out["distribution_distance"] = (float(wasserstein_distance(gt[mask].ravel(), recon[mask].ravel()) / data_range)
                                    if mask.any() else np.nan)

    # realism: same texture / lattice frequencies (radial power spectrum, whole image, log10 units)
    out["spectrum_error"] = _spectrum_error(g2, r2)

    if uncertainty is not None:
        u = _channels_last(uncertainty)
        if u.ndim == 3:
            u = u.mean(axis=-1)
        err = np.abs(gt - recon)
        if err.ndim == 3:
            err = err.mean(axis=-1)
        if u.shape != (H, W):
            raise ValueError(f"uncertainty shape {u.shape} does not match image {(H, W)}")
        uu, ee = u[mask], err[mask]
        out["uncertainty_vs_error_Pearson"] = _corr(uu, ee)
        out["coverage_90"] = float(np.mean(ee <= 1.645 * uu)) if uu.size else np.nan
    return out


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _pairs_from_manifest(manifest, recon_dir, gt_dir=None, unc=None):
    manifest = Path(manifest)
    base = manifest.parent
    pairs = []
    with open(manifest, newline="") as fh:
        for row in csv.DictReader(fh):
            stem = Path(row["output"]).stem
            gt = Path(row["source"])
            if not gt.exists():
                cand = [Path(gt_dir) / gt.name] if gt_dir else []
                cand += [base / gt.name, base.parent / gt, base.parent / "images" / gt.name]
                gt = next((c for c in cand if c.exists()), gt)
            mask = base / row["mask"]
            rec = find_file(recon_dir, stem)
            u = find_file(unc, stem) if unc and Path(unc).is_dir() else (Path(unc) if unc else None)
            extra = {k: row[k] for k in ("label", "coverage", "seed") if k in row}
            pairs.append((stem, gt, rec, mask, u, extra))
    return pairs


def _pairs_from_folders(gt, recon, mask=None, unc=None):
    gt, recon = Path(gt), Path(recon)
    if gt.is_file():
        return [(recon.stem, gt, recon, Path(mask) if mask else None, Path(unc) if unc else None, {})]
    pairs = []
    for g in sorted(p for p in gt.iterdir() if p.suffix.lower() in EXTS):
        r = find_file(recon, g.stem)
        m = find_file(mask, f"{g.stem}_mask") if mask else None
        u = find_file(unc, g.stem) if unc else None
        pairs.append((g.stem, g, r, m, u, {}))
    return pairs


def _fmt(v):
    if isinstance(v, float):
        return "inf" if np.isinf(v) else ("" if np.isnan(v) else f"{v:.6g}")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="manifest.csv written by scar.py")
    ap.add_argument("--recon", required=True, help="reconstructed image file or folder")
    ap.add_argument("--gt", help="ground-truth image file or folder (not needed with --manifest)")
    ap.add_argument("--mask", help="mask file or folder (<name>_mask.png); white = missing. "
                                   "Without a mask, metrics are computed on the whole image")
    ap.add_argument("--uncertainty", help="optional uncertainty map file or folder (same names as reconstructions)")
    ap.add_argument("--out", help="CSV with per-image results (default: <recon>/evaluation.csv)")
    a = ap.parse_args(argv)

    if a.manifest:
        pairs = _pairs_from_manifest(a.manifest, a.recon, a.gt, a.uncertainty)
    elif a.gt:
        pairs = _pairs_from_folders(a.gt, a.recon, a.mask, a.uncertainty)
    else:
        ap.error("give --manifest, or --gt (file or folder)")

    rows, problems = [], []
    for name, gt_p, rec_p, mask_p, unc_p, extra in pairs:
        if rec_p is None or not Path(rec_p).exists():
            problems.append(f"{name}: no reconstruction found")
            continue
        if not Path(gt_p).exists():
            problems.append(f"{name}: ground truth {gt_p} not found")
            continue
        try:
            gt = load(gt_p)
            rec = load(rec_p)
            shape = _channels_last(gt).shape[:2]
            mask = load_mask(mask_p, shape) if mask_p and Path(mask_p).exists() else None
            unc = load(unc_p) if unc_p and Path(unc_p).exists() else None
            m = compute_metrics(gt, rec, mask, unc)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: {e}")
            continue
        rows.append({"image": name, "ground_truth": Path(gt_p).name,
                     "reconstruction": Path(rec_p).name, **extra, **m})

    for p in problems:
        print(f"[skip] {p}", file=sys.stderr)
    if not rows:
        print("nothing evaluated", file=sys.stderr)
        return 1

    out = Path(a.out) if a.out else (Path(a.recon) if Path(a.recon).is_dir() else Path(a.recon).parent) / "evaluation.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: _fmt(r.get(k, "")) for k in keys} for r in rows])

    def mean(k):
        v = np.array([r[k] for r in rows if k in r and not np.isnan(r[k])], float)
        if not v.size:
            return "n/a"
        fin = v[np.isfinite(v)]
        if not fin.size:
            return "inf"                      # perfect reconstruction (PSNR)
        return f"{fin.mean():.4g}" + (f" ({(~np.isfinite(v)).sum()} inf)" if fin.size < v.size else "")

    print(f"\nEvaluated {len(rows)} image(s)" + (f", skipped {len(problems)}" if problems else ""))
    print("\nMEAN over images                missing pixels   whole image (reference)")
    for k in ("MSE", "PSNR", "SSIM", "Pearson"):
        print(f"  {k:28s}  {mean(k):>14s}   {mean('full_' + k):>14s}")
    for k, label in (("MAE", "MAE"), ("NRMSE", "NRMSE"), ("max_error", "max error"),
                     ("gradient_Pearson", "gradient correlation"),
                     ("distribution_distance", "distribution distance"),
                     ("spectrum_error", "spectrum error (whole image)")):
        print(f"  {label:28s}  {mean(k):>14s}")
    if any("uncertainty_vs_error_Pearson" in r for r in rows):
        print(f"  {'uncertainty vs error':28s}  {mean('uncertainty_vs_error_Pearson'):>14s}")
        print(f"  {'coverage 90 % (ideal 0.90)':28s}  {mean('coverage_90'):>14s}")
    print("\n  higher is better: PSNR, SSIM, Pearson, gradient correlation, uncertainty vs error")
    print("  lower is better : MSE, MAE, NRMSE, max error, distribution distance, spectrum error")
    print(f"\nper-image results -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
