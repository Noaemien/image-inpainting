"""Hybrid of the diffusion model and the biharmonic fill: diffusion near the measured pixels,
biharmonic deep inside large holes, blended by the distance to the nearest measured pixel.

    weight of biharmonic w(d) = clip((d - start) / width, 0, max_w)       d = distance in pixels

`start`, `width` and `max_w` are chosen on the val set (best mean PSNR on the missing pixels), then
applied once to the test set. The diffusion std is kept, rescaled by one factor fitted on val so
that 90 % of the hybrid errors fall within +-1.645 std.

    python -m hackathon.inpainting.hybrid \
        --val-manifest data/scarred/val/manifest.csv --val-diff runs/diffusion_aug/pred_val \
        --val-bih runs/baselines_val/biharmonic/recon \
        --test-manifest data/scarred/test/manifest.csv --test-diff runs/diffusion_aug/pred_test \
        --test-bih runs/baselines/biharmonic/recon --out runs/hybrid
    python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/hybrid/recon \
        --uncertainty runs/hybrid/std

--val-diff / --test-diff are predict_diffusion.py output folders (recon/ and std/ inside).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import tifffile

from .data import denormalise, dtype_max, normalise, read_image, read_mask, scarred_rows
from .predict import distance_to_measured


def weight(dist, start, width, max_w):
    return np.clip((dist - start) / max(width, 1e-6), 0.0, max_w)


def _load(r, diff_dir, bih_dir, with_gt=True):
    raw = read_image(r["scarred_path"])
    vmax = dtype_max(raw)
    missing = read_mask(r["mask_path"])
    diff = normalise(read_image(Path(diff_dir) / "recon" / f"{r['stem']}.tif"))[0]
    bih = normalise(read_image(Path(bih_dir) / f"{r['stem']}.tif"))[0]
    std = tifffile.imread(Path(diff_dir) / "std" / f"{r['stem']}.tif").astype(np.float32)
    std = (std[..., 0] if std.ndim == 3 else std) / vmax
    gt = normalise(read_image(r["clean_path"]))[0] if with_gt else None
    return raw, vmax, missing, diff, bih, std, gt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--val-diff", required=True)
    ap.add_argument("--val-bih", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--test-diff", required=True)
    ap.add_argument("--test-bih", required=True)
    ap.add_argument("--out", default="runs/hybrid")
    a = ap.parse_args(argv)

    # ---- val: keep only the missing pixels of every image, then grid-search the blend
    print("loading val ...", flush=True)
    val = []
    for r in scarred_rows(a.val_manifest):
        _, _, missing, diff, bih, std, gt = _load(r, a.val_diff, a.val_bih)
        if not missing.any():
            continue
        rng = float(gt.max() - gt.min()) or 1.0
        val.append((gt[missing], diff[missing], bih[missing], std[missing],
                    distance_to_measured(missing)[missing], rng))
    print(f"{len(val)} val images")

    def score(start, width, max_w):
        ps = []
        for g, d, b, _, dist, rng in val:
            w = weight(dist, start, width, max_w)
            mse = float(np.mean((g - ((1 - w) * d + w * b)) ** 2))
            ps.append(10 * np.log10(rng ** 2 / mse) if mse > 0 else np.nan)
        return float(np.nanmean(ps))

    base_diff, base_bih = score(0, 1, 0.0), score(-1e9, 1, 1.0)
    grid = list(itertools.product([0, 1, 2, 4, 8, 16], [1, 4, 8, 16, 32], [0.25, 0.5, 0.75, 1.0]))
    results = sorted(((score(*p), p) for p in grid), reverse=True)
    best_psnr, (start, width, max_w) = results[0]
    print(f"val PSNR: diffusion {base_diff:.2f}  biharmonic {base_bih:.2f}  "
          f"best hybrid {best_psnr:.2f}  (start {start}, width {width}, max weight {max_w})")
    for p, prm in results[:5]:
        print(f"   {p:.3f}  start {prm[0]:>2}  width {prm[1]:>2}  max {prm[2]}")

    # std scale of the hybrid on val: 90 % of |error| / std within 1.645
    ratios = []
    for g, d, b, s, dist, _ in val:
        w = weight(dist, start, width, max_w)
        ratios.append(np.abs(g - ((1 - w) * d + w * b)) / np.maximum(s, 1e-8))
    scale = float(np.quantile(np.concatenate(ratios), 0.9) / 1.645)
    print(f"hybrid std scale (fitted on val) = {scale:.3f}")

    out = Path(a.out)
    (out / "recon").mkdir(parents=True, exist_ok=True)
    (out / "std").mkdir(parents=True, exist_ok=True)
    (out / "hybrid.json").write_text(json.dumps(
        {"start": start, "width": width, "max_weight": max_w, "std_scale": scale,
         "val_psnr": {"diffusion": base_diff, "biharmonic": base_bih, "hybrid": best_psnr}}, indent=2))

    # ---- test: apply once
    rows = scarred_rows(a.test_manifest)
    for r in rows:
        raw, vmax, missing, diff, bih, std, _ = _load(r, a.test_diff, a.test_bih, with_gt=False)
        w = weight(distance_to_measured(missing), start, width, max_w) * missing
        rec_raw = denormalise(np.clip((1 - w) * diff + w * bih, 0, 1), raw, vmax)
        rec_raw[~missing] = raw[~missing]
        tifffile.imwrite(out / "recon" / f"{r['stem']}.tif", rec_raw)
        tifffile.imwrite(out / "std" / f"{r['stem']}.tif", (std * scale * vmax).astype(np.float32))
    print(f"{len(rows)} test images -> {out / 'recon'}, {out / 'std'}")


if __name__ == "__main__":
    main()
