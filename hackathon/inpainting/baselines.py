"""Classic inpainting without learning, on the images of a scar.py manifest: the baselines a trained
model has to beat. Writes reconstructions in the same layout as predict.py, to score with evaluate.py.

    python -m hackathon.inpainting.baselines --manifest data/scarred/test/manifest.csv --out runs/baselines
    python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/baselines/interp/recon
    python -m hackathon.inpainting.baselines --by-label runs/baselines/interp/recon/evaluation.csv

Methods:
    interp      linear interpolation along each column between the measured pixels (across missing
                rows), constant past the last measured pixel; columns with nothing measured are
                filled along the rows
    nearest     value of the nearest measured pixel
    biharmonic  smooth fill solving the biharmonic equation in each hole (scikit-image)
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt

from .data import denormalise, normalise, read_image, read_mask, scarred_rows

METHODS = ("interp", "nearest", "biharmonic")


def _interp_lines(img, missing):
    """Linear interpolation along axis 0 for every column; NaN where a column has nothing measured."""
    out = np.full(img.shape, np.nan, np.float32)
    x = np.arange(img.shape[0])
    for c in range(img.shape[1]):
        ok = ~missing[:, c]
        if ok.any():
            out[:, c] = np.interp(x, x[ok], img[ok, c])
    return out


def interp(img, missing):
    out = _interp_lines(img, missing)
    holes = np.isnan(out)
    if holes.any():                                        # whole columns missing: fill along the rows
        rows = _interp_lines(img.T, missing.T).T
        out[holes] = rows[holes]
    if np.isnan(out).any():
        out[np.isnan(out)] = img[~missing].mean() if (~missing).any() else 0.5
    return out


def nearest(img, missing):
    _, (iy, ix) = distance_transform_edt(missing, return_indices=True)
    return img[iy, ix]


def biharmonic(img, missing):
    from skimage.restoration import inpaint_biharmonic
    return inpaint_biharmonic(img, missing).astype(np.float32)


FILL = {"interp": interp, "nearest": nearest, "biharmonic": biharmonic}


def by_label(csv_path, metrics=("missing_fraction", "PSNR", "SSIM", "gradient_Pearson", "distribution_distance")):
    """Mean of an evaluation.csv per damage label, sorted by PSNR."""
    groups = {}
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r.get("label", "all"), []).append(r)

    def mean(rs, k):
        v = [float(r[k]) for r in rs if r.get(k) not in (None, "", "inf", "nan")]
        return sum(v) / len(v) if v else float("nan")

    table = sorted(((lab, len(rs), *[mean(rs, k) for k in metrics]) for lab, rs in groups.items()),
                   key=lambda t: t[3])
    print(f"{'label':18s} {'n':>4s} " + " ".join(f"{k[:12]:>12s}" for k in metrics))
    for lab, n, *vals in table:
        print(f"{lab:18s} {n:4d} " + " ".join(f"{v:12.4g}" for v in vals))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest")
    ap.add_argument("--out", default="runs/baselines")
    ap.add_argument("--methods", default="interp,nearest,biharmonic", help=f"comma list from {','.join(METHODS)}")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick tests)")
    ap.add_argument("--by-label", metavar="EVALUATION_CSV", help="only print the means per damage label of a CSV")
    a = ap.parse_args(argv)

    if a.by_label:
        by_label(a.by_label)
        return
    if not a.manifest:
        ap.error("--manifest is required (or --by-label)")
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    for m in methods:
        if m not in FILL:
            ap.error(f"unknown method {m!r}")

    rows = scarred_rows(a.manifest)[: a.limit or None]
    for m in methods:
        (Path(a.out) / m / "recon").mkdir(parents=True, exist_ok=True)
    spent = dict.fromkeys(methods, 0.0)
    for i, r in enumerate(rows, 1):
        raw = read_image(r["scarred_path"])
        img, vmax = normalise(raw)
        missing = read_mask(r["mask_path"])
        for m in methods:
            t = time.time()
            rec = FILL[m](img, missing)
            spent[m] += time.time() - t
            rec_raw = denormalise(np.clip(rec, 0, 1), raw, vmax)
            rec_raw[~missing] = raw[~missing]                # measured pixels stay bit-identical
            tifffile.imwrite(Path(a.out) / m / "recon" / f"{r['stem']}.tif", rec_raw)
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}  " + "  ".join(f"{m} {spent[m] / i:.2f} s/image" for m in methods), flush=True)
    print("reconstructions -> " + ", ".join(str(Path(a.out) / m / "recon") for m in methods))


if __name__ == "__main__":
    main()
