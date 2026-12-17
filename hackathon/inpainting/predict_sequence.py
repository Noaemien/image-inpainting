"""Reconstruct every image of a scar.py manifest with a temporal DiffUNet (cond_ch=5).

When a test/val image has a contiguous previous frame (delta_idx == 1) in the same
split, feeds prev1 (and prev2 if available) to the model; otherwise runs single-frame
(zero context channels). Mirrors predict_diffusion.py's output layout and calibration.

    # 1. calibrate uncertainty on val
    python -m hackathon.inpainting.predict_sequence --ckpt runs/diffusion_seq_v2/best.pt \
           --manifest data/scarred/val/manifest.csv --split val \
           --out runs/diffusion_seq_v2/pred_val --calibrate --calibration-mode distance
    # 2. predict test using that calibration
    python -m hackathon.inpainting.predict_sequence --ckpt runs/diffusion_seq_v2/best.pt \
           --manifest data/scarred/test/manifest.csv --split test \
           --out runs/diffusion_seq_v2/pred_test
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
from .diffusion import DiffUNet
from .model import pick_device
from .predict import distance_to_measured, fit_calibration, scale_map
from .sequence import load_sequences, temporal_predict


def build_prev_map(split: str) -> dict[str, tuple[Path, Path | None]]:
    mp: dict[str, tuple[Path, Path | None]] = {}
    for _, items in load_sequences(split, min_len=2):
        for i in range(1, len(items)):
            p1 = items[i - 1][1]
            p2 = items[i - 2][1] if i >= 2 else None
            mp[str(items[i][1].resolve())] = (p1, p2)
    return mp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default=None, help="split name for previous-frame lookup (inferred from manifest path if omitted)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--recon", choices=["mean", "median", "sample"], default="median")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calibration", help="calibration.json (default: next to checkpoint)")
    ap.add_argument("--calibration-mode", choices=["distance", "global"], default="distance")
    ap.add_argument("--monotone", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    split = a.split
    if split is None:
        mp = Path(a.manifest)
        split = mp.parent.name if mp.parent.name in ("train", "val", "test") else "test"

    torch.set_num_threads(os.cpu_count() or 1)
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = DiffUNet(**ckpt["arch"])
    model.load_state_dict(ckpt["model"], strict=True)
    sd_eps = float(ckpt.get("sd_eps", 0.02))
    model = model.to(pick_device(a.device)).eval()

    prev_map = build_prev_map(split)
    print(f"model on {next(model.parameters()).device} | split={split} ({len(prev_map)} frames with prev) | "
          f"{a.n_samples} draws x {a.steps} steps, recon={a.recon}")

    cal_path = Path(a.calibration) if a.calibration else Path(a.ckpt).parent / "calibration.json"
    cal = None
    if not a.calibrate and cal_path.exists():
        cal = json.loads(cal_path.read_text())
        print(f"using {cal.get('mode', 'global')} calibration from {cal_path}")

    out = Path(a.out)
    (out / "recon").mkdir(parents=True, exist_ok=True)
    (out / "std").mkdir(parents=True, exist_ok=True)

    rows = scarred_rows(a.manifest)
    if a.limit:
        rows = rows[:a.limit]

    rng = np.random.default_rng(0)
    ratios, dists = [], []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        raw = read_image(r["scarred_path"])
        img, vmax = normalise(raw)
        missing = read_mask(r["mask_path"])
        valid = (~missing).astype(np.float32)

        p1 = p2 = None
        pair = prev_map.get(str(Path(r["clean_path"]).resolve()))
        if pair is not None:
            p1 = normalise(read_image(pair[0]))[0]
            if pair[1] is not None:
                p2 = normalise(read_image(pair[1]))[0]

        recon, std = temporal_predict(
            model, img * valid, valid, prev1=p1, prev2=p2,
            n=a.n_samples, steps=a.steps, eta=a.eta, batch=a.batch,
            seed=i, recon=a.recon, sd_eps=sd_eps,
        )

        if a.calibrate and missing.any():
            gt, _ = normalise(read_image(r["clean_path"]))
            ratio = np.abs(recon - gt)[missing] / np.maximum(std[missing], 1e-8)
            dist = distance_to_measured(missing)[missing]
            keep = rng.choice(ratio.size, size=min(ratio.size, 20000), replace=False)
            ratios.append(ratio[keep])
            dists.append(dist[keep])

        rec_raw = denormalise(recon, raw, vmax)
        rec_raw[~missing] = raw[~missing]
        tifffile.imwrite(out / "recon" / f"{r['stem']}.tif", rec_raw)
        np.save(out / "std" / f"{r['stem']}.npy", (std * vmax).astype(np.float32))
        if i % 50 == 0 or i == len(rows):
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  ({el / i:.2f} s/image, ~{el / i * (len(rows) - i) / 60:.0f} min left)", flush=True)

    if a.calibrate and ratios:
        cal = fit_calibration(np.concatenate(ratios), np.concatenate(dists), a.calibration_mode, monotone=a.monotone)
        cal["fitted_on"] = str(a.manifest)
        cal_path.write_text(json.dumps(cal, indent=2))
        print(f"calibrated ({cal['mode']}) -> {cal_path}  (global scale = {cal['std_scale']:.3f})")
        if cal["mode"] == "distance":
            for lab, n, s in zip(cal["labels"], cal["counts"], cal["scales"]):
                print(f"  {lab:>8s}  {n:8d}  {s:.3f}")

    for r in rows:
        f = out / "std" / f"{r['stem']}.npy"
        missing = read_mask(r["mask_path"])
        tifffile.imwrite(f.with_suffix(".tif"),
                         (np.load(f) * scale_map(cal, distance_to_measured(missing))).astype(np.float32))
        f.unlink()
    print(f"reconstructions -> {out / 'recon'}\nstd maps        -> {out / 'std'}")


if __name__ == "__main__":
    main()
