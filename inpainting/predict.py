"""Reconstruct every image of a scar.py manifest and write an uncertainty (std) map for each.

    # 1. calibrate the uncertainty on the val set (needs the clean images)
    python -m inpainting.predict --ckpt runs/unet/best.pt --manifest data/scarred/val/manifest.csv \
           --out runs/unet/pred_val --calibrate
    # 2. predict the test set with that calibration
    python -m inpainting.predict --ckpt runs/unet/best.pt --manifest data/scarred/test/manifest.csv \
           --out runs/unet/pred_test
    # 3. score
    python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/unet/pred_test/recon \
           --uncertainty runs/unet/pred_test/std

Reconstructions have the same shape, dtype and name as the scarred image (.tif);
std maps are float32 .tif in the image's own units. Calibration multiplies the std by one factor
so that the truth falls within +-1.645 std on 90 % of the missing pixels.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tifffile
import torch

from .data import denormalise, normalise, read_image, read_mask, scarred_rows
from .model import ProbUNet, pick_device, predict


def load_model(ckpt_path, device="auto"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ProbUNet(in_ch=ckpt["in_ch"], base=ckpt["base"])
    model.load_state_dict(ckpt["model"])
    return model.to(pick_device(device)).eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", action="store_true",
                    help="fit the std scale factor on this manifest (needs ground truth) and save it")
    ap.add_argument("--calibration", help="calibration.json (default: next to the checkpoint)")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    a = ap.parse_args(argv)

    torch.set_num_threads(os.cpu_count() or 1)
    model = load_model(a.ckpt, a.device)
    print(f"model on {next(model.parameters()).device}")
    cal_path = Path(a.calibration) if a.calibration else Path(a.ckpt).parent / "calibration.json"
    scale = 1.0
    if not a.calibrate and cal_path.exists():
        scale = json.loads(cal_path.read_text())["std_scale"]
        print(f"using std scale {scale:.3f} from {cal_path}")

    out = Path(a.out)
    (out / "recon").mkdir(parents=True, exist_ok=True)
    (out / "std").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ratios = []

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
            ratios.append(rng.choice(ratio, size=min(ratio.size, 20000), replace=False))

        rec_raw = denormalise(recon, raw, vmax)
        rec_raw[~missing] = raw[~missing]          # measured pixels stay bit-identical
        tifffile.imwrite(out / "recon" / f"{r['stem']}.tif", rec_raw)
        np.save(out / "std" / f"{r['stem']}.npy", (std * vmax).astype(np.float32))
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", flush=True)

    if a.calibrate:
        scale = float(np.quantile(np.concatenate(ratios), 0.90) / 1.645)
        cal_path.write_text(json.dumps({"std_scale": scale, "fitted_on": str(a.manifest)}, indent=2))
        print(f"calibrated std scale = {scale:.3f} -> {cal_path}")

    # write the (scaled) std maps as float32 TIFFs, the format evaluate.py reads
    for f in sorted((out / "std").glob("*.npy")):
        tifffile.imwrite(f.with_suffix(".tif"), np.load(f) * scale)
        f.unlink()
    print(f"reconstructions -> {out / 'recon'}\nstd maps        -> {out / 'std'}")


if __name__ == "__main__":
    main()
