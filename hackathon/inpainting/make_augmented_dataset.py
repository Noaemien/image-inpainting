"""Write an augmented copy of a clean split to disk (images + manifest.csv).

Each clean image gives --copies new images, made with the same plausible transforms as
`--aug` during training (flips, small rotation, mild zoom, crop; see augment.py). Output images
keep the size, bit depth and colour layout of their source, so scar.py and the training code
read them like the originals.

    python -m hackathon.inpainting.make_augmented_dataset                       # train, 4 copies
    python -m hackathon.inpainting.make_augmented_dataset --copies 8 --include-original
    python -m hackathon.inpainting.make_augmented_dataset --aug-angle 5 --aug-zoom 0.9 1.1

Then e.g. damage them with the starter kit:
    python scar.py data/augmented/train data/augmented_scarred/train --recipe afm_scan

Only augment the training split: augmented val/test images would no longer measure the
model on real data. Same --seed = same dataset.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

from .augment import AugConfig, add_aug_args, aug_from_args, augment
from .data import ROOT, denormalise, normalise, read_image

sys.path.insert(0, str(ROOT))
from scar import read_tiff_meta, write_image  # noqa: E402

FIELDS = ["filename", "path", "source", "session", "split", "copy",
          "flip_h", "flip_v", "angle", "zoom", "centre_y", "centre_x", "shape"]


def split_rows(split: str, manifest=ROOT / "data" / "split_manifest.csv") -> list[dict]:
    with open(manifest, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


def parse_size(s: str):
    if s == "same":
        return None
    h, w = (int(v) for v in s.lower().split("x"))
    return h, w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--out", default=None, help="output folder (default data/augmented/<split>)")
    ap.add_argument("--copies", type=int, default=4, help="augmented images per clean image")
    ap.add_argument("--include-original", action="store_true", help="also copy each original (copy 0)")
    ap.add_argument("--size", default="same",
                    help="'same' (size of each source) or HxW, e.g. 128x128 (must fit in every source)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clean images (tests)")
    ap.add_argument("--seed", type=int, default=0)
    add_aug_args(ap, flag=False)
    a = ap.parse_args(argv)

    if a.split != "train":
        print(f"warning: augmenting '{a.split}': use it only as extra data, never to report scores.")
    out = Path(a.out) if a.out else ROOT / "data" / "augmented" / a.split
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty: remove it or pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    cfg = aug_from_args(a)
    size = parse_size(a.size)
    rows = split_rows(a.split)
    if a.limit:
        rows = rows[:a.limit]

    records = []
    for i, r in enumerate(rows):
        src = ROOT / r["clean_path"]
        raw = read_image(src)
        img, scale = normalise(raw)
        shape = size or img.shape
        if shape[0] > img.shape[0] or shape[1] > img.shape[1]:
            sys.exit(f"--size {a.size} is larger than {src.name} {img.shape}")
        name = src.name[: -len(src.suffix)]
        meta = read_tiff_meta(src) if src.suffix.lower() in (".tif", ".tiff") else {}
        rec = {"source": r["clean_path"], "session": r["session"], "split": a.split}

        if a.include_original:
            dst = out / src.name
            shutil.copy2(src, dst)
            records.append({**rec, "filename": dst.name, "copy": 0, "flip_h": False, "flip_v": False,
                            "angle": 0.0, "zoom": 1.0, "centre_y": (img.shape[0] - 1) / 2,
                            "centre_x": (img.shape[1] - 1) / 2, "shape": f"{img.shape[0]}x{img.shape[1]}",
                            "path": str(dst.relative_to(ROOT)).replace("\\", "/") if dst.is_relative_to(ROOT) else str(dst)})

        rng = np.random.default_rng([a.seed, i])
        for k in range(1, a.copies + 1):
            for _ in range(20):           # an untouched full-size copy is useless: draw again
                x, p = augment(img, shape, rng, cfg, return_params=True)
                if p["flip_h"] or p["flip_v"] or p["angle"] != 0 or tuple(shape) != img.shape:
                    break
            arr = denormalise(np.clip(x, 0, 1), raw, scale)
            dst = write_image(out / f"{name}__aug{k:02d}{src.suffix}", arr, tiff_meta=meta)
            records.append({**rec, **p, "filename": dst.name, "copy": k, "shape": f"{shape[0]}x{shape[1]}",
                            "path": str(dst.relative_to(ROOT)).replace("\\", "/") if dst.is_relative_to(ROOT) else str(dst)})
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"  {i + 1}/{len(rows)} clean images -> {len(records)} files")

    with open(out / "manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(records)
    n_aff = sum(1 for r in records if r["copy"] and r["angle"] != 0)
    print(f"done: {len(records)} images in {out} ({n_aff} rotated/zoomed, the others flips/crops only)")
    print(f"manifest: {out / 'manifest.csv'}  |  settings: {cfg}")


if __name__ == "__main__":
    main()
