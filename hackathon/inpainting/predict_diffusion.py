"""Reconstruct every image of a scar.py manifest with the diffusion model: N draws per image,
reconstruction = their mean (or median, or one draw), uncertainty = their std.

    # 1. calibrate the uncertainty on the val set (needs the clean images)
    python -m hackathon.inpainting.predict_diffusion --ckpt runs/diffusion/best.pt \
           --manifest data/scarred/val/manifest.csv --out runs/diffusion/pred_val --calibrate
    # 2. predict the test set with that calibration
    python -m hackathon.inpainting.predict_diffusion --ckpt runs/diffusion/best.pt \
           --manifest data/scarred/test/manifest.csv --out runs/diffusion/pred_test
    # 3. score
    python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/diffusion/pred_test/recon \
           --uncertainty runs/diffusion/pred_test/std

Outputs and calibration work exactly as in hackathon/inpainting/predict.py (same files, same calibration.json).
Cost: n_samples x steps network passes per image (16 x 50 = 800 by default).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

from .data import denormalise, normalise, read_image, read_mask, scarred_rows
from .diffusion import DiffUNet, predict
from .model import pick_device
from .predict import distance_to_measured, fit_calibration, scale_map


def load_model(ckpt_path, device="auto"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = DiffUNet(**ckpt["arch"])
    model.load_state_dict(ckpt["model"])
    model.sd_eps = float(ckpt.get("sd_eps", 1e-3))
    return model.to(pick_device(device)).eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=16, help="draws per image")
    ap.add_argument("--steps", type=int, default=25, help="DDIM sampling steps")
    ap.add_argument("--eta", type=float, default=0.0, help="0 = deterministic DDIM, 1 = DDPM-like noise")
    ap.add_argument("--batch", type=int, default=16, help="draws run together on the device")
    ap.add_argument("--recon", choices=["mean", "median", "sample"], default="median",
                    help="what to write as reconstruction: median of the draws (best overall PSNR/SSIM/specE), "
                         "mean (slightly higher uncR), or one draw (sharpest texture)")
    ap.add_argument("--calibrate", action="store_true",
                    help="fit the std scale factor on this manifest (needs ground truth) and save it")
    ap.add_argument("--calibration", help="calibration.json (default: next to the checkpoint)")
    ap.add_argument("--calibration-mode", choices=["distance", "global"], default="global")
    ap.add_argument("--monotone", action="store_true",
                    help="with distance calibration: force factors to never decrease with distance")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick tests)")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    a = ap.parse_args(argv)

    torch.set_num_threads(os.cpu_count() or 1)
    model = load_model(a.ckpt, a.device)
    print(f"model on {next(model.parameters()).device}  |  {a.n_samples} draws x {a.steps} steps, recon = {a.recon}")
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
    if a.limit:
        rows = rows[:a.limit]
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        raw = read_image(r["scarred_path"])
        img, vmax = normalise(raw)
        missing = read_mask(r["mask_path"])
        recon, std = predict(model, img, (~missing).astype(np.float32), n=a.n_samples, steps=a.steps,
                             eta=a.eta, batch=a.batch, seed=i, recon=a.recon,
                             sd_eps=getattr(model, "sd_eps", 1e-3))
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
        if i % 20 == 0 or i == len(rows):
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  ({el / i:.1f} s/image, ~{el / i * (len(rows) - i) / 60:.0f} min left)",
                  flush=True)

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
