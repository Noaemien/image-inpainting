"""Reconstruct every image of a scar.py manifest and write an uncertainty (std) map for each.

    # 1. calibrate the uncertainty on the val set (needs the clean images)
    python -m hackathon.inpainting.predict --ckpt runs/unet/best.pt --manifest data/scarred/val/manifest.csv \
           --out runs/unet/pred_val --calibrate
    # 2. predict the test set with that calibration
    python -m hackathon.inpainting.predict --ckpt runs/unet/best.pt --manifest data/scarred/test/manifest.csv \
           --out runs/unet/pred_test
    # 3. score
    python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/unet/pred_test/recon \
           --uncertainty runs/unet/pred_test/std

Reconstructions have the same shape, dtype and name as the scarred image (.tif);
std maps are float32 .tif in the image's own units.

Calibration (--calibrate) rescales the std so that the truth falls within +-1.645 std on 90 % of
the missing pixels. By default one factor is used for every pixel ("global"). With
"--calibration-mode distance" the factor depends on how far each missing pixel
is from the nearest measured pixel (1, 2, 3-4, 5-8, 9-16, 17-32, >32 px), each fitted on val so that
coverage is 90 % at every distance (--monotone forces factors to never decrease with distance).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import distance_transform_edt

from .data import denormalise, normalise, read_image, read_mask, scarred_rows
from .model import ProbUNet, pick_device, predict

Z90 = 1.645                                      # +-1.645 std holds 90 % of a Gaussian
DIST_EDGES = [0.0, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5]   # lower edge of each distance bin (px)
DIST_LABELS = ["1", "2", "3-4", "5-8", "9-16", "17-32", ">32"]


def load_model(ckpt_path, device="auto"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ProbUNet(in_ch=ckpt["in_ch"], base=ckpt["base"])
    model.load_state_dict(ckpt["model"])
    return model.to(pick_device(device)).eval()


# ----------------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------------

def distance_to_measured(missing):
    """Euclidean distance (px) from each pixel to the nearest measured pixel (0 on measured pixels)."""
    if not missing.any():
        return np.zeros(missing.shape)
    if missing.all():                            # nothing measured: everything is "far"
        return np.full(missing.shape, float(max(missing.shape)))
    return distance_transform_edt(missing)


def _bin_index(dist):
    return np.clip(np.searchsorted(DIST_EDGES, dist, side="right") - 1, 0, len(DIST_EDGES) - 1)


def _isotonic(values, weights):
    """Weighted pool-adjacent-violators: closest non-decreasing sequence."""
    blocks = [[v, w, 1] for v, w in zip(values, weights)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v1, w1, n1 = blocks[i]
            v2, w2, n2 = blocks.pop(i + 1)
            blocks[i] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
            i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, _, n in blocks for _ in range(n)]


def fit_calibration(ratios, dists, mode="distance", min_count=500, monotone=False):
    """ratios = |error| / raw std on missing pixels, dists = their distance to a measured pixel."""
    global_scale = float(np.quantile(ratios, 0.90) / Z90)
    cal = {"mode": mode, "std_scale": global_scale}
    if mode == "global":
        return cal
    idx = _bin_index(dists)
    raw, counts = [], []
    for b in range(len(DIST_EDGES)):
        sel = ratios[idx == b]
        counts.append(int(sel.size))
        raw.append(float(np.quantile(sel, 0.90) / Z90) if sel.size >= min_count else None)
    # bins with too few pixels borrow from their neighbour (or the global factor)
    filled = list(raw)
    for b in range(len(filled)):
        if filled[b] is None:
            filled[b] = filled[b - 1] if b else global_scale
    # optional: force non-decreasing factors. Off by default: the network already widens its own std
    # far from the data, so the correction it needs can go down with distance.
    scales = _isotonic(filled, [max(c, 1) for c in counts]) if monotone else filled
    cal.update({"edges": DIST_EDGES, "labels": DIST_LABELS, "scales": scales, "raw_scales": raw,
                "counts": counts})
    return cal


def scale_map(cal, dist):
    """Per-pixel std multiplier from a calibration dict (old files with only std_scale still work)."""
    if not cal:
        return 1.0
    if cal.get("mode") == "distance":
        return np.asarray(cal["scales"])[_bin_index(dist)]
    return cal["std_scale"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", action="store_true",
                    help="fit the std scale factor on this manifest (needs ground truth) and save it")
    ap.add_argument("--calibration", help="calibration.json (default: next to the checkpoint)")
    ap.add_argument("--calibration-mode", choices=["distance", "global"], default="global",
                    help="with --calibrate: one factor per distance-to-measured-pixel bin, or one overall")
    ap.add_argument("--monotone", action="store_true",
                    help="with distance calibration: force factors to never decrease with distance")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    a = ap.parse_args(argv)

    torch.set_num_threads(os.cpu_count() or 1)
    model = load_model(a.ckpt, a.device)
    print(f"model on {next(model.parameters()).device}")
    cal_path = Path(a.calibration) if a.calibration else Path(a.ckpt).parent / "calibration.json"
    cal = None
    if not a.calibrate and cal_path.exists():
        cal = json.loads(cal_path.read_text())
        print(f"using {cal.get('mode', 'global')} calibration from {cal_path}")

    out = Path(a.out)
    (out / "recon").mkdir(parents=True, exist_ok=True)
    (out / "std").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ratios, dists = [], []

    rows = scarred_rows(a.manifest)
    for i, r in enumerate(rows, 1):
        raw = read_image(r["scarred_path"])
        img, vmax = normalise(raw)
        missing = read_mask(r["mask_path"])
        recon, std = predict(model, img, (~missing).astype(np.float32))
        recon, std = recon.numpy(), std.numpy()

        if a.calibrate and missing.any():
            gt, _ = normalise(read_image(r["clean_path"]))
            ratio = np.abs(recon - gt)[missing] / np.maximum(std[missing], 1e-8)
            dist = distance_to_measured(missing)[missing]
            keep = rng.choice(ratio.size, size=min(ratio.size, 20000), replace=False)
            ratios.append(ratio[keep])
            dists.append(dist[keep])

        rec_raw = denormalise(recon, raw, vmax)
        rec_raw[~missing] = raw[~missing]          # measured pixels stay bit-identical
        tifffile.imwrite(out / "recon" / f"{r['stem']}.tif", rec_raw)
        np.save(out / "std" / f"{r['stem']}.npy", (std * vmax).astype(np.float32))
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", flush=True)

    if a.calibrate:
        cal = fit_calibration(np.concatenate(ratios), np.concatenate(dists), a.calibration_mode,
                              monotone=a.monotone)
        cal["fitted_on"] = str(a.manifest)
        cal_path.write_text(json.dumps(cal, indent=2))
        print(f"calibrated ({cal['mode']}) -> {cal_path}")
        print(f"  global std scale = {cal['std_scale']:.3f}")
        if cal["mode"] == "distance":
            print("  distance (px)   pixels   scale")
            for lab, n, s in zip(cal["labels"], cal["counts"], cal["scales"]):
                print(f"  {lab:>12s}  {n:8d}   {s:.3f}")

    # write the (scaled) std maps as float32 TIFFs, the format evaluate.py reads
    for r in rows:
        f = out / "std" / f"{r['stem']}.npy"
        missing = read_mask(r["mask_path"])
        tifffile.imwrite(f.with_suffix(".tif"),
                         (np.load(f) * scale_map(cal, distance_to_measured(missing))).astype(np.float32))
        f.unlink()
    print(f"reconstructions -> {out / 'recon'}\nstd maps        -> {out / 'std'}")


if __name__ == "__main__":
    main()
