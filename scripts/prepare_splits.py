#!/usr/bin/env python3
"""Create a clean, session-grouped train/val/test split from dataset/extracted/Images.

Groups time-lapse sequences and acquisition sessions together so consecutive frames
never leak across splits, excludes non-image files and exact pixel duplicates, and
writes data/split_manifest.csv.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

SRC_DIR = Path("dataset/extracted/Images")
OUT_ROOT = Path("data/clean")
MANIFEST_PATH = Path("data/split_manifest.csv")

VALID_EXTS = {".png", ".tif", ".tiff"}
EXACT_DUPLICATES_TO_SKIP = {
    "2022-04-22_15-40-56__0003r.tiff",  # pixel-identical to 2022-04-22_15-40-51__0002r.tiff
}


def assign_session_and_split(filename: str) -> tuple[str, str]:
    """Return (session_id, split) for a valid image filename."""
    # 1. 2020 overnight time-lapse PNG sequences (200x300, uint16)
    if filename.endswith(".png"):
        date = filename[:10]
        if date in ("2020-06-09", "2020-06-10", "2020-06-11"):
            return ("timelapse_2020-06-09_to_11", "train")
        if date in ("2020-06-04", "2020-06-05"):
            return ("timelapse_2020-06-04_to_05", "val")
        if date in ("2020-06-16", "2020-06-17"):
            return ("timelapse_2020-06-16_to_17", "test")
        raise ValueError(f"Unexpected PNG date: {filename}")

    # 2. 3-digit gwy.tiff sequences (200x300, uint16)
    if re.match(r"^\d{3}\.gwy\.tiff$", filename):
        return ("gwy_3digit_main", "train")
    if re.match(r"^\d{3}\.gwy \(2\)\.tiff$", filename):
        return ("gwy_3digit_seq2", "train")

    # 3. 2-digit gwy.tiff sequence (256x256, uint16)
    if re.match(r"^\d{2}\.gwy\.tiff$", filename):
        return ("gwy_2digit", "test")

    # 4. 2022 TIFF sessions (256x256x3 grayscale-repeated, uint8)
    if filename.startswith("2022-"):
        date = filename[:10]
        session = f"tiff_{date}"
        if date <= "2022-04-19":
            return (session, "train")
        if date == "2022-04-20":
            return (session, "val")
        return (session, "test")

    raise ValueError(f"Unclassified file: {filename}")


def read_shape_dtype(path: Path) -> tuple[tuple[int, ...], str]:
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(path)
    else:
        arr = np.array(Image.open(path))
    return arr.shape, str(arr.dtype)


def main() -> None:
    if not SRC_DIR.is_dir():
        raise FileNotFoundError(f"Source directory not found: {SRC_DIR}")

    # Fresh output dirs so re-runs are deterministic
    for split in ("train", "val", "test"):
        d = OUT_ROOT / split
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    split_counts: Counter[str] = Counter()
    session_splits: dict[str, set[str]] = {}

    for src in sorted(SRC_DIR.iterdir()):
        if not src.is_file():
            continue
        name = src.name
        if src.suffix.lower() not in VALID_EXTS:
            skipped.append((name, "non_image"))
            continue
        if name in EXACT_DUPLICATES_TO_SKIP:
            skipped.append((name, "exact_duplicate"))
            continue

        session, split = assign_session_and_split(name)
        shape, dtype = read_shape_dtype(src)

        dst = OUT_ROOT / split / name
        shutil.copy2(src, dst)

        split_counts[split] += 1
        session_splits.setdefault(session, set()).add(split)
        rows.append(
            {
                "filename": name,
                "split": split,
                "session": session,
                "shape": str(shape),
                "dtype": dtype,
                "source_path": str(src),
                "clean_path": str(dst),
            }
        )

    # Sanity check: no session appears in more than one split
    leaked = {s: sp for s, sp in session_splits.items() if len(sp) > 1}
    assert not leaked, f"Session leakage detected: {leaked}"

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "split",
                "session",
                "shape",
                "dtype",
                "source_path",
                "clean_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    total = sum(split_counts.values())
    print(f"Prepared {total} unique images across {len(session_splits)} sessions (zero leakage).")
    for split in ("train", "val", "test"):
        n = split_counts[split]
        print(f"  {split:5s}: {n:4d} ({100.0 * n / total:5.1f}%)")
    print(f"Skipped {len(skipped)} files: {skipped}")
    print(f"Wrote manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
