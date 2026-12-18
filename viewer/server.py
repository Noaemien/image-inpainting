#!/usr/bin/env python3
"""Interactive web viewer for probabilistic microscopy inpainting (challenge 1.2/1.3).

Run from the repository root:
    .venv/bin/python viewer/server.py
    .venv/bin/python viewer/server.py --checkpoint runs/unet_b32/best.pt --port 8765

What it does:
  * browses the val/test scarred manifests by damage type (label, coverage, specs)
  * shows damaged input, mask and clean ground truth
  * runs the probabilistic U-Net or conditional diffusion model on the selected image
    (diffusion draws are streamed one by one so the running mean/std can be inspected)
  * also supports saved prediction folders (recon/ + std/) and a nearest-neighbour baseline
  * scores the missing pixels with the official evaluate.py metrics and uncertainty calibration
  * ranks scan lines by uncertainty to pick which lines to skip in the next frame, and can
    simulate that next frame by re-running the model with only the chosen lines masked
"""

import argparse
import base64
import csv
import json
import math
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(VIEWER_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hackathon.inpainting.data import (  # noqa: E402
    ROOT,
    denormalise,
    dtype_max,
    normalise,
    read_image,
    read_mask,
    scarred_rows,
)
from hackathon.inpainting.diffusion import DiffUNet, sample as diffusion_sample  # noqa: E402
from hackathon.inpainting.sequence import load_sequences, temporal_sample  # noqa: E402
from hackathon.inpainting.model import ProbUNet, pick_device, predict as unet_predict  # noqa: E402
from hackathon.inpainting.rows import enforce_max_gap, longest_gap, max_gap_rows  # noqa: E402
from hackathon.inpainting.predict import (  # noqa: E402
    DIST_LABELS,
    _bin_index,
    distance_to_measured,
)
import evaluate as official_eval  # noqa: E402

INDEX_HTML_PATH = os.path.join(VIEWER_DIR, "index.html")
MANIFEST_PATHS = {
    "val": ROOT / "data" / "scarred" / "val" / "manifest.csv",
    "test": ROOT / "data" / "scarred" / "test" / "manifest.csv",
}
PREDICTION_ROOTS = [ROOT / "runs", ROOT / "outputs" / "runs", ROOT / "outputs"]

_rows_cache = {}
_prev_map_cache = {}
_seq_nav_cache = {}


def get_prev_paths(split):
    """Map resolved clean_path -> (prev1_path, prev2_path) within contiguous runs."""
    if split not in _prev_map_cache:
        mp = {}
        for _, items in load_sequences(split, min_len=2):
            for i in range(1, len(items)):
                p_cur = str(items[i][1].resolve())
                p1 = items[i - 1][1]
                p2 = items[i - 2][1] if i >= 2 else None
                mp[p_cur] = (p1, p2)
        _prev_map_cache[split] = mp
    return _prev_map_cache[split]


def get_seq_neighbors(split):
    """Map resolved clean_path -> (prev_clean_str, next_clean_str, pos_in_run, run_len)."""
    if split not in _seq_nav_cache:
        nav = {}
        for _, items in load_sequences(split, min_len=2):
            L = len(items)
            for i, (_, p) in enumerate(items):
                cur = str(p.resolve())
                pv = str(items[i - 1][1].resolve()) if i > 0 else None
                nx = str(items[i + 1][1].resolve()) if i + 1 < L else None
                nav[cur] = (pv, nx, i + 1, L)
        _seq_nav_cache[split] = nav
    return _seq_nav_cache[split]


# ----------------------------------------------------------------------------
# manifests / dataset
# ----------------------------------------------------------------------------

def get_rows(split):
    """Rows of a scarred manifest (cached), each annotated with `split` and `idx`."""
    if split not in MANIFEST_PATHS or not MANIFEST_PATHS[split].exists():
        raise FileNotFoundError(
            f"manifest for split {split!r} not found ({MANIFEST_PATHS.get(split)}). "
            "Build data/ with scripts/prepare_splits.py first."
        )
    if split not in _rows_cache:
        rows = []
        for i, r in enumerate(scarred_rows(MANIFEST_PATHS[split])):
            r = dict(r)
            r["idx"] = i
            r["split"] = split
            rows.append(r)
        _rows_cache[split] = rows
    return _rows_cache[split]


def row_meta(r):
    try:
        cov = float(r.get("coverage", "") or 0.0)
    except (TypeError, ValueError):
        cov = 0.0
    return {
        "split": r["split"],
        "idx": r["idx"],
        "stem": r["stem"],
        "label": r.get("label", ""),
        "coverage": cov,
        "shape": r.get("shape", ""),
        "dtype": r.get("dtype", ""),
        "fill": r.get("fill", ""),
        "seed": r.get("seed", ""),
        "specs": r.get("specs", ""),
    }


def split_catalog(split):
    rows = get_rows(split)
    prev_map = get_prev_paths(split)
    nav = get_seq_neighbors(split)
    # (clean_path_str, label) -> idx for stepping to prev/next frame with same damage label
    lookup = {(str(Path(r["clean_path"]).resolve()), r.get("label", "")): r["idx"] for r in rows}
    counts = {}
    n_seq = 0
    for r in rows:
        lab = r.get("label", "") or "?"
        counts[lab] = counts.get(lab, 0) + 1
    items = []
    for r in rows:
        m = row_meta(r)
        key = str(Path(r["clean_path"]).resolve())
        pair = prev_map.get(key)
        prev_count = 0 if pair is None else (2 if pair[1] is not None else 1)
        if prev_count > 0:
            n_seq += 1
        nb = nav.get(key)
        lab = r.get("label", "")
        seq_prev_idx = lookup.get((nb[0], lab)) if (nb and nb[0]) else None
        seq_next_idx = lookup.get((nb[1], lab)) if (nb and nb[1]) else None
        items.append({
            "idx": m["idx"],
            "stem": m["stem"],
            "label": m["label"],
            "coverage": m["coverage"],
            "shape": m["shape"],
            "dtype": m["dtype"],
            "prev_count": prev_count,
            "seq_prev_idx": seq_prev_idx,
            "seq_next_idx": seq_next_idx,
        })
    return {"items": items, "counts": counts, "n": len(items), "n_seq": n_seq}


def discover_checkpoints():
    """Relative paths of candidate .pt / .pth checkpoints under the repository."""
    skip_dirs = {".venv", ".git", "__pycache__", "node_modules", "viewer"}
    found = []
    for root, dirs, files in os.walk(ROOT):
        rel_root = os.path.relpath(root, ROOT)
        depth = 0 if rel_root == "." else rel_root.count(os.sep) + 1
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        if depth >= 4:
            dirs[:] = []
        for f in files:
            if f.endswith((".pt", ".pth")) and not f.endswith(".py"):
                full = os.path.join(root, f)
                found.append(os.path.relpath(full, ROOT))
    return sorted(found)


def discover_predictions():
    """Saved prediction folders: any directory with a `recon/` child (e.g. runs/*/pred_test)."""
    found = {}
    for base in PREDICTION_ROOTS:
        if not base.exists():
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            if os.path.basename(root) != "recon":
                continue
            pred_dir = os.path.dirname(root)
            rel = os.path.relpath(pred_dir, ROOT)
            if rel in found:
                continue
            image_exts = (".tif", ".tiff", ".png", ".npy", ".jpg", ".jpeg", ".bmp")
            n_files = len([
                f for f in files
                if not f.startswith(".") and f.lower().endswith(image_exts)
            ])
            if n_files == 0:
                continue
            std_dir = os.path.join(pred_dir, "std")
            has_std = os.path.isdir(std_dir) and len(
                [f for f in os.listdir(std_dir) if not f.startswith(".")]
            ) > 0
            eval_csv = None
            for cand in (os.path.join(pred_dir, "evaluation.csv"),
                         os.path.join(root, "evaluation.csv")):
                if os.path.isfile(cand):
                    eval_csv = os.path.relpath(cand, ROOT)
                    break
            found[rel] = {
                "name": rel,
                "n_files": n_files,
                "has_std": bool(has_std),
                "has_eval": bool(eval_csv),
                "eval_csv": eval_csv,
                "mtime": int(os.path.getmtime(root)),
            }
    out = list(found.values())
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def resolve_prediction_dir(name):
    base = os.path.realpath(ROOT)
    cand = os.path.realpath(os.path.join(ROOT, name))
    if not (cand == base or cand.startswith(base + os.sep)):
        raise ValueError("Prediction run path escapes the repository.")
    if not os.path.isdir(os.path.join(cand, "recon")):
        raise FileNotFoundError(f"Not a prediction folder (missing recon/): {name}")
    return Path(cand)


def prediction_summary(name):
    run_dir = resolve_prediction_dir(name)
    csv_path = None
    for cand in (run_dir / "evaluation.csv", run_dir / "recon" / "evaluation.csv"):
        if cand.is_file():
            csv_path = cand
            break
    if csv_path is None:
        raise FileNotFoundError("No evaluation.csv in this prediction folder.")
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("evaluation.csv is empty.")

    def to_float(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    metric_cols = [c for c in rows[0].keys() if c not in (
        "image", "ground_truth", "reconstruction", "label", "coverage", "seed"
    )]

    def summarize(sub):
        out = {"n": len(sub)}
        for col in metric_cols:
            vals = [to_float(r.get(col)) for r in sub]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            out[col] = (sum(vals) / len(vals)) if vals else None
        return out

    by_label = {}
    for r in rows:
        lab = r.get("label", "") or "?"
        by_label.setdefault(lab, []).append(r)
    return {
        "name": name,
        "csv": os.path.relpath(csv_path, ROOT),
        "n": len(rows),
        "mean": sanitize(summarize(rows)),
        "by_label": {k: sanitize(summarize(v)) for k, v in sorted(by_label.items())},
    }


# ----------------------------------------------------------------------------
# JSON / array encoding
# ----------------------------------------------------------------------------

def sanitize(obj):
    """Make numpy scalars / non-finite floats JSON-safe."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def encode_map(arr, lo=None, hi=None, clip_q=None):
    """Quantize a 2-D array to uint16 and return JSON metadata + base64 payload."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., 0]
    finite = np.isfinite(a)
    vals = a[finite]
    if lo is None:
        lo = float(vals.min()) if vals.size else 0.0
    if hi is None:
        hi = float(vals.max()) if vals.size else 1.0
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        hi = lo + 1.0
    q = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    q = np.where(finite, q, 0.0)
    u16 = np.round(q * 65535.0).astype("<u2")
    clip_lo, clip_hi = lo, hi
    if clip_q is not None and vals.size:
        clip_hi = max(lo, float(np.quantile(vals, clip_q)))
        clip_hi = min(clip_hi, hi)
    return {
        "shape": [int(a.shape[0]), int(a.shape[1])],
        "lo": lo,
        "hi": hi,
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "data": base64.b64encode(u16.tobytes()).decode("ascii"),
    }


def _gray2d(a):
    a = np.asarray(a)
    return a[..., 0] if a.ndim == 3 else a


# ----------------------------------------------------------------------------
# metrics / payloads
# ----------------------------------------------------------------------------

def calibration_by_distance(mask, err_raw, std_raw):
    """Coverage_90 = share of missing pixels with |error| <= 1.645 * std, per distance bin."""
    if std_raw is None:
        return None
    dist = distance_to_measured(mask)
    idx = _bin_index(dist)
    out = []
    for b, lab in enumerate(DIST_LABELS):
        sel = mask & (idx == b)
        n = int(sel.sum())
        row = {"label": lab, "count": n}
        if n:
            e = err_raw[sel]
            u = std_raw[sel]
            row["coverage_90"] = sanitize(float(np.mean(e <= 1.645 * u)))
            row["mean_std"] = sanitize(float(np.mean(u)))
            row["mean_err"] = sanitize(float(np.mean(e)))
        out.append(row)
    return out


def _metrics_payload(gt_raw, rec_raw, mask, std_raw, err_raw):
    metrics = sanitize(official_eval.compute_metrics(gt_raw, rec_raw, mask, std_raw))
    cal = calibration_by_distance(mask, err_raw, std_raw)
    return metrics, cal


def build_payload(like_raw, gt_raw, mask, vmax, rec_model, std_model):
    """Turn model-space recon/std into raw-unit maps + metrics + calibration."""
    rec_raw = denormalise(rec_model, like_raw, vmax)
    rec_raw = np.asarray(rec_raw)
    rec_raw[~mask] = np.asarray(like_raw)[~mask]
    std_raw = None
    if std_model is not None:
        std_raw = np.asarray(std_model, dtype=np.float32) * float(vmax)
        std_raw = np.where(mask, std_raw, 0.0).astype(np.float32)
    gt_g = _gray2d(gt_raw).astype(np.float64)
    rec_g = _gray2d(rec_raw).astype(np.float64)
    err = np.abs(gt_g - rec_g)
    err[~mask] = 0.0
    metrics, cal = _metrics_payload(gt_raw, rec_raw, mask, std_raw, err)
    maps = {
        "recon": encode_map(rec_g, lo=0.0, hi=float(vmax)),
        "error": encode_map(err, lo=0.0, clip_q=0.995),
    }
    if std_raw is not None:
        maps["std"] = encode_map(std_raw, lo=0.0, clip_q=0.995)
    payload = {
        "maps": maps,
        "metrics": metrics,
        "calibration": cal,
        "vmax": float(vmax),
    }
    arrays = {"std": std_raw, "err": err, "recon": rec_g}
    return payload, arrays


def saved_payload(rec_raw, std_raw, gt_raw, mask):
    """Payload from reconstruction / std arrays already in raw image units (saved run)."""
    vmax = dtype_max(gt_raw)
    gt_g = _gray2d(gt_raw).astype(np.float64)
    rec_g = _gray2d(rec_raw).astype(np.float64)
    err = np.abs(gt_g - rec_g)
    err[~mask] = 0.0
    if std_raw is not None:
        std_raw = np.asarray(std_raw, dtype=np.float32)
        if std_raw.ndim == 3:
            std_raw = std_raw[..., 0]
        std_raw = np.where(mask, std_raw, 0.0).astype(np.float32)
    metrics, cal = _metrics_payload(gt_raw, rec_raw, mask, std_raw, err)
    maps = {
        "recon": encode_map(rec_g, lo=0.0, hi=float(vmax)),
        "error": encode_map(err, lo=0.0, clip_q=0.995),
    }
    if std_raw is not None:
        maps["std"] = encode_map(std_raw, lo=0.0, clip_q=0.995)
    payload = {"maps": maps, "metrics": metrics, "calibration": cal, "vmax": float(vmax)}
    arrays = {"std": std_raw, "err": err, "recon": rec_g}
    return payload, arrays


def nearest_fill(img, missing):
    """Nearest-neighbour baseline in normalized model space."""
    if not missing.any():
        return img.copy()
    if missing.all():
        return np.zeros_like(img)
    idx = distance_transform_edt(missing, return_distances=False, return_indices=True)
    nearest = img[idx[0], idx[1]]
    out = img.copy()
    out[missing] = nearest[missing]
    return out


def load_item_maps(row):
    raw = read_image(row["scarred_path"])
    gt_raw = read_image(row["clean_path"])
    missing = read_mask(row["mask_path"])
    img, vmax = normalise(raw)
    return raw, gt_raw, missing, img, vmax


def item_payload(row):
    raw, gt_raw, missing, img, vmax = load_item_maps(row)
    gt_g = _gray2d(gt_raw).astype(np.float64)
    maps = {
        "scarred": encode_map(_gray2d(raw).astype(np.float64), lo=0.0, hi=float(vmax)),
        "clean": encode_map(gt_g, lo=0.0, hi=float(vmax)),
        "mask": encode_map(missing.astype(np.float64), lo=0.0, hi=1.0),
    }
    meta = row_meta(row)
    split = row["split"]
    key = str(Path(row["clean_path"]).resolve())
    pair = get_prev_paths(split).get(key)
    nb = get_seq_neighbors(split).get(key)
    rows = get_rows(split)
    lab = row.get("label", "")
    lookup = {(str(Path(r["clean_path"]).resolve()), r.get("label", "")): r["idx"] for r in rows}
    if pair is not None:
        p1_raw = read_image(pair[0])
        p1_g = _gray2d(p1_raw).astype(np.float64)
        p1_vmax = dtype_max(p1_raw)
        maps["prev1"] = encode_map(p1_g, lo=0.0, hi=float(p1_vmax))
        meta["prev_count"] = 2 if pair[1] is not None else 1
        meta["prev_names"] = [pair[0].name] + ([pair[1].name] if pair[1] is not None else [])
    else:
        meta["prev_count"] = 0
        meta["prev_names"] = []
    if nb is not None:
        meta["seq_pos"] = nb[2]
        meta["seq_len"] = nb[3]
        meta["seq_prev_idx"] = lookup.get((nb[0], lab)) if nb[0] else None
        meta["seq_next_idx"] = lookup.get((nb[1], lab)) if nb[1] else None
    else:
        meta["seq_pos"] = None
        meta["seq_len"] = None
        meta["seq_prev_idx"] = None
        meta["seq_next_idx"] = None
    return {"meta": meta, "maps": maps, "vmax": float(vmax)}


# ----------------------------------------------------------------------------
# model manager
# ----------------------------------------------------------------------------

class ModelManager:
    def __init__(self, device_name="auto"):
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.device_name = device_name
        self.model = None
        self.model_info = None
        self.last = None  # context of the last inference for next-frame simulation

    def load(self, checkpoint):
        with self.lock:
            t0 = time.time()
            if not checkpoint:
                raise ValueError("No checkpoint path given.")
            path = checkpoint if os.path.isabs(checkpoint) else os.path.join(ROOT, checkpoint)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            if not isinstance(sd, dict):
                raise ValueError("Checkpoint does not contain a state dict.")
            is_diff = isinstance(ckpt, dict) and (ckpt.get("kind") in ("diffusion", "diffusion_seq") or "arch" in ckpt)
            device = pick_device(self.device_name)
            if is_diff:
                arch_in = ckpt.get("arch") or {}
                arch = {
                    "cond_ch": int(arch_in.get("cond_ch", 2)),
                    "base": int(arch_in.get("base", 32)),
                    "depth": int(arch_in.get("depth", 4)),
                    "dropout": float(arch_in.get("dropout", 0.0)),
                }
                model = DiffUNet(**arch)
                model.load_state_dict(sd, strict=True)
                kind = "diffusion_seq" if (ckpt.get("kind") == "diffusion_seq" or arch["cond_ch"] == 5) else "diffusion"
                extra = {"arch": arch, "sd_eps": float(ckpt.get("sd_eps", 1e-3))}
            else:
                down_idx = set()
                for k in sd.keys():
                    parts = k.split(".")
                    if len(parts) > 2 and parts[0] == "down" and parts[1].isdigit():
                        down_idx.add(int(parts[1]))
                base = int(ckpt.get("base", 32)) if isinstance(ckpt, dict) else 32
                if "down.0.0.weight" in sd:
                    base = int(sd["down.0.0.weight"].shape[0])
                depth = max(down_idx) if down_idx else 4
                in_ch = int(ckpt.get("in_ch", 2)) if isinstance(ckpt, dict) else 2
                model = ProbUNet(in_ch=in_ch, base=base, depth=depth)
                model.load_state_dict(sd, strict=True)
                kind = "unet"
                extra = {"arch": {"in_ch": in_ch, "base": base, "depth": depth}}
            model = model.to(device).eval()
            n_params = sum(p.numel() for p in model.parameters())
            epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
            self.model = model
            self.last = None
            self.model_info = {
                "source": os.path.relpath(path, ROOT) if os.path.realpath(path).startswith(os.path.realpath(ROOT)) else path,
                "kind": kind,
                "params": n_params,
                "epoch": epoch,
                "device": str(device),
                "load_seconds": round(time.time() - t0, 2),
                **extra,
            }
            return self.model_info


# ----------------------------------------------------------------------------
# inference streams (generators of JSON events)
# ----------------------------------------------------------------------------

MAX_SAMPLES = 32
MAX_STEPS = 200


def model_run_events(manager, img, valid, like_raw, gt_raw, mask, vmax, params, prev1=None, prev2=None):
    """Yield (event_dict, arrays_dict) for each draw; yields cancelled if stopped.

    `img` is the normalized damaged image (H,W); `valid` is 1 on measured pixels;
    `like_raw` is the raw-typed image used for denormalisation / measured-pixel copy;
    `mask` is True on missing pixels used for metrics.
    """
    if manager.model is None:
        raise RuntimeError("Load a model first.")
    model = manager.model
    model_info = manager.model_info
    kind = model_info["kind"]
    t_start = time.perf_counter()

    if kind == "unet":
        t0 = time.perf_counter()
        rec_t, std_t = unet_predict(model, img, valid)
        payload, arrays = build_payload(
            like_raw, gt_raw, mask, vmax, rec_t.numpy(), std_t.numpy()
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        yield {
            "type": "draw",
            "draw": 1,
            "n": 1,
            "ms": ms,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            **payload,
        }, arrays
        return

    n = max(1, min(int(params.get("n_samples", 16)), MAX_SAMPLES))
    steps = max(1, min(int(params.get("steps", 25)), MAX_STEPS))
    eta = max(0.0, min(float(params.get("eta", 0.0)), 1.0))
    recon_mode = str(params.get("recon", "median"))
    if recon_mode not in ("mean", "median", "sample"):
        recon_mode = "median"
    seed = int(params.get("seed", 0))
    sd_eps = float(model_info.get("sd_eps", 1e-3))
    draws = []
    for k in range(n):
        if manager.cancel_event.is_set():
            yield {"type": "cancelled", "draw": k}, None
            return
        t0 = time.perf_counter()
        if kind == "diffusion_seq":
            draw = temporal_sample(
                model, img, valid, prev1=prev1, prev2=prev2, n=1, steps=steps, eta=eta,
                batch=1, seed=seed + k, sd_eps=sd_eps
            )[0].numpy()
        else:
            draw = diffusion_sample(
                model, img, valid, n=1, steps=steps, eta=eta, batch=1, seed=seed + k, sd_eps=sd_eps
            )[0].numpy()
        draws.append(draw)
        stack = np.stack(draws)
        if recon_mode == "sample":
            rec_model = stack[0]
        elif recon_mode == "median":
            rec_model = np.median(stack, axis=0)
        else:
            rec_model = stack.mean(axis=0)
        std_model = stack.std(axis=0, ddof=1) if len(draws) > 1 else np.zeros_like(rec_model)
        payload, arrays = build_payload(like_raw, gt_raw, mask, vmax, rec_model, std_model)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        yield {
            "type": "draw",
            "draw": k + 1,
            "n": n,
            "ms": ms,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            **payload,
        }, arrays


def stream_infer(manager, split, idx, source, params, run=None):
    """Generator for /api/infer: yields SSE event dicts."""
    rows = get_rows(split)
    if idx < 0 or idx >= len(rows):
        raise ValueError(f"index {idx} out of range for split {split} ({len(rows)} items)")
    row = rows[idx]
    meta = row_meta(row)
    yield {"type": "start", "meta": meta, "source": source, "params": params}

    if source == "saved":
        if not run:
            raise ValueError("Choose a saved prediction run first.")
        run_dir = resolve_prediction_dir(run)
        rec_path = official_eval.find_file(run_dir / "recon", row["stem"])
        if rec_path is None:
            raise FileNotFoundError(f"No reconstruction for {row['stem']} in {run}")
        rec_raw = official_eval.load(rec_path)
        std_path = None
        if (run_dir / "std").is_dir():
            std_path = official_eval.find_file(run_dir / "std", row["stem"])
        std_raw = official_eval.load(std_path) if std_path is not None else None
        gt_raw = read_image(row["clean_path"])
        mask = read_mask(row["mask_path"])
        # recon from file should already have measured pixels; enforce faithful measured data
        raw_s = read_image(row["scarred_path"])
        if rec_raw.shape == raw_s.shape:
            rec_raw = rec_raw.copy()
            rec_raw[~mask] = raw_s[~mask]
        payload, arrays = saved_payload(rec_raw, std_raw, gt_raw, mask)
        yield {"type": "draw", "draw": 1, "n": 1, "ms": None, "total_ms": None, **payload}
        result = {
            **payload,
            "timing_ms": None,
            "params": {},
            "source": "saved",
            "run": run,
            "kind": "saved",
        }
        manager.last = {
            "split": split,
            "idx": idx,
            "std": arrays["std"],
            "err": arrays["err"],
            "missing": mask,
            "clean_raw": gt_raw,
            "vmax": dtype_max(gt_raw),
            "source": "saved",
            "run": run,
        }
        yield {"type": "done", "result": result}
        return

    raw, gt_raw, mask, img, vmax = load_item_maps(row)
    valid = (~mask).astype(np.float32)

    if source == "baseline":
        t0 = time.perf_counter()
        rec_model = nearest_fill(img, mask)
        payload, arrays = build_payload(raw, gt_raw, mask, vmax, rec_model, None)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        yield {"type": "draw", "draw": 1, "n": 1, "ms": total_ms, "total_ms": total_ms, **payload}
        result = {
            **payload,
            "timing_ms": total_ms,
            "params": {},
            "source": "baseline",
            "kind": "baseline",
        }
        manager.last = {
            "split": split,
            "idx": idx,
            "std": None,
            "err": arrays["err"],
            "missing": mask,
            "clean_raw": gt_raw,
            "vmax": vmax,
            "source": "baseline",
        }
        yield {"type": "done", "result": result}
        return

    if source != "model":
        raise ValueError(f"unknown source {source!r}")
    if manager.model is None:
        raise RuntimeError("Load a model first (or use the baseline / a saved prediction run).")

    kind = manager.model_info["kind"]
    if kind in ("diffusion", "diffusion_seq"):
        params = {
            "n_samples": max(1, min(int(params.get("n_samples", 8)), MAX_SAMPLES)),
            "steps": max(1, min(int(params.get("steps", 25)), MAX_STEPS)),
            "eta": max(0.0, min(float(params.get("eta", 0.0)), 1.0)),
            "recon": params.get("recon", "mean"),
            "seed": int(params.get("seed", 0)),
        }
    else:
        params = {}

    prev1 = prev2 = None
    if kind == "diffusion_seq":
        pair = get_prev_paths(split).get(str(Path(row["clean_path"]).resolve()))
        if pair is not None:
            p1_path, p2_path = pair
            prev1 = normalise(read_image(p1_path))[0]
            if p2_path is not None:
                prev2 = normalise(read_image(p2_path))[0]

    last_evt = None
    last_arrays = None
    for evt, arrays in model_run_events(manager, img, valid, raw, gt_raw, mask, vmax, params, prev1=prev1, prev2=prev2):
        if evt.get("type") == "cancelled":
            yield evt
            return
        yield evt
        last_evt, last_arrays = evt, arrays
    if last_evt is None:
        raise RuntimeError("inference produced no result")
    result = {
        "maps": last_evt["maps"],
        "metrics": last_evt["metrics"],
        "calibration": last_evt["calibration"],
        "vmax": last_evt["vmax"],
        "timing_ms": last_evt["total_ms"],
        "params": params,
        "source": "model",
        "kind": kind,
    }
    manager.last = {
        "split": split,
        "idx": idx,
        "std": last_arrays["std"],
        "err": last_arrays["err"],
        "missing": mask,
        "clean_raw": gt_raw,
        "vmax": vmax,
        "source": "model",
    }
    yield {"type": "done", "result": result}


def plan_skip_lines(std, missing, direction, budget, strategy, seed, max_gap=0.0):
    """Rank scan lines by mean uncertainty on currently missing pixels and pick skipped ones.

    `max_gap` (fraction of the line count, 0 = off) caps the longest run of skipped lines; fewer
    lines than the budget are skipped if the budget cannot meet it.
    """
    std = np.asarray(std, dtype=np.float64)
    missing = np.asarray(missing, dtype=bool)
    if direction not in ("rows", "cols"):
        direction = "rows"
    if direction == "cols":
        axis = 0
        n_lines = missing.shape[1]
    else:
        axis = 1
        n_lines = missing.shape[0]
    cnt = missing.sum(axis=axis)
    ssum = (std * missing).sum(axis=axis)
    scores = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.inf)
    candidates = np.where(cnt > 0)[0]
    k = int(round(max(0.0, min(float(budget), 1.0)) * n_lines))
    k = max(0, min(k, int(candidates.size)))
    rng = np.random.default_rng(int(seed))
    if k == 0:
        chosen = np.array([], dtype=int)
    elif strategy == "random":
        chosen = rng.choice(candidates, size=k, replace=False)
    else:
        order = candidates[np.argsort(scores[candidates], kind="stable")]
        chosen = order[:k]
    gap = max_gap_rows(float(max_gap), n_lines)
    if gap > 0 and chosen.size:
        known = np.ones(n_lines, dtype=bool)
        known[chosen] = False
        if strategy == "random":
            priority = rng.random(n_lines)
        else:
            priority = np.where(np.isfinite(scores), scores, 0.0)       # higher uncertainty = keep scanning
        known = enforce_max_gap(known, gap, priority, locked=cnt == 0)
        chosen = np.flatnonzero(~known)
    line_mask = np.zeros(missing.shape, dtype=bool)
    if direction == "cols":
        line_mask[:, chosen] = True
    else:
        line_mask[chosen, :] = True
    return line_mask, chosen, scores, int(n_lines), int(candidates.size)


def stream_next_frame(manager, direction, budget, strategy, params, seed, max_gap=0.0):
    """Simulate the next frame: mask the chosen lines on the clean image and re-run the model."""
    last = manager.last
    if last is None:
        raise RuntimeError("Run an inference on the current sample first.")
    if last.get("std") is None:
        raise RuntimeError(
            "The current result has no uncertainty map. Run a model or load a saved run with std/."
        )
    if manager.model is None:
        raise RuntimeError("Load a model first to simulate the next frame.")
    std = last["std"]
    missing = last["missing"]
    if std is None:
        raise RuntimeError("No uncertainty map for the current result.")
    line_mask, chosen, scores, n_lines, n_candidates = plan_skip_lines(
        std, missing, direction, budget, strategy, seed, max_gap
    )
    clean_raw = last["clean_raw"]
    clean_norm, vmax = normalise(clean_raw)
    valid = (~line_mask).astype(np.float32)
    info = {
        "direction": direction,
        "budget": float(budget),
        "strategy": strategy,
        "seed": int(seed),
        "lines": n_lines,
        "candidates": n_candidates,
        "skipped": int(chosen.size),
        "skipped_lines": [int(c) for c in chosen],
        "max_gap": float(max_gap),
        "max_gap_lines": max_gap_rows(float(max_gap), n_lines),
        "longest_gap": longest_gap(~line_mask.any(axis=0 if direction == "cols" else 1)),
    }
    yield {"type": "start", "planner": info}

    mask_map = encode_map(line_mask.astype(np.float64), lo=0.0, hi=1.0)
    last_evt = None
    for evt, arrays in model_run_events(
        manager, clean_norm, valid, clean_raw, clean_raw, line_mask, vmax, params
    ):
        if evt.get("type") == "cancelled":
            yield evt
            return
        evt["planner"] = info
        evt["maps"] = {**evt["maps"], "mask": mask_map}
        yield evt
        last_evt = evt
    if last_evt is None:
        raise RuntimeError("next-frame simulation produced no result")
    result = {
        "maps": last_evt["maps"],
        "metrics": last_evt["metrics"],
        "calibration": last_evt["calibration"],
        "vmax": last_evt["vmax"],
        "timing_ms": last_evt["total_ms"],
        "params": params,
        "source": "nextframe",
        "kind": manager.model_info["kind"],
        "planner": info,
    }
    yield {"type": "done", "result": result}


# ----------------------------------------------------------------------------
# HTTP handler
# ----------------------------------------------------------------------------

def make_handler(manager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("[viewer] %s - %s\n" % (self.address_string(), fmt % args))

        def _send_json(self, data, status=HTTPStatus.OK):
            body = json.dumps(sanitize(data)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def _stream_response(self, producer):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(obj):
                msg = f"data: {json.dumps(sanitize(obj))}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()

            manager.cancel_event.set()
            with manager.run_lock:
                manager.cancel_event.clear()
                try:
                    for evt in producer():
                        send(evt)
                except (BrokenPipeError, ConnectionResetError):
                    manager.cancel_event.set()
                except Exception as exc:  # noqa: BLE001
                    try:
                        send({"type": "error", "message": str(exc)})
                    except Exception:
                        pass

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                if not os.path.isfile(INDEX_HTML_PATH):
                    self._send_json({"error": "index.html missing"}, HTTPStatus.NOT_FOUND)
                    return
                with open(INDEX_HTML_PATH, "rb") as fh:
                    body = fh.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/info":
                splits = {}
                for split in ("val", "test"):
                    try:
                        cat = split_catalog(split)
                        splits[split] = {"n": cat["n"], "counts": cat["counts"]}
                    except Exception as exc:  # noqa: BLE001
                        splits[split] = {"n": 0, "counts": {}, "error": str(exc)}
                self._send_json({
                    "device": str(pick_device(manager.device_name)),
                    "checkpoints": discover_checkpoints(),
                    "predictions": discover_predictions(),
                    "splits": splits,
                    "model": manager.model_info,
                    "defaults": {
                        "n_samples": 16, "steps": 25, "eta": 0.0, "recon": "median", "seed": 0,
                    },
                    "root": str(ROOT),
                })
                return

            if parsed.path == "/api/items":
                split = qs.get("split", ["val"])[0]
                try:
                    self._send_json(split_catalog(split))
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/item":
                split = qs.get("split", ["val"])[0]
                try:
                    idx = int(qs.get("idx", ["0"])[0])
                    rows = get_rows(split)
                    if idx < 0 or idx >= len(rows):
                        raise IndexError(f"idx {idx} out of range (0..{len(rows) - 1})")
                    self._send_json(item_payload(rows[idx]))
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/predictions":
                self._send_json({"predictions": discover_predictions()})
                return

            if parsed.path == "/api/predictions/summary":
                run = qs.get("run", [""])[0]
                try:
                    self._send_json(prediction_summary(run))
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/infer":
                split = qs.get("split", ["val"])[0]
                try:
                    idx = int(qs.get("idx", ["0"])[0])
                except ValueError:
                    self._send_json({"error": "bad idx"}, HTTPStatus.BAD_REQUEST)
                    return
                source = qs.get("source", ["model"])[0]
                run = qs.get("run", [None])[0]
                params = {
                    "n_samples": int(qs.get("n_samples", ["8"])[0]),
                    "steps": int(qs.get("steps", ["25"])[0]),
                    "eta": float(qs.get("eta", ["0"])[0]),
                    "recon": qs.get("recon", ["mean"])[0],
                    "seed": int(qs.get("seed", ["0"])[0]),
                }
                if source == "model" and manager.model is None:
                    self._send_json({"error": "Load a model first."}, HTTPStatus.BAD_REQUEST)
                    return
                self._stream_response(
                    lambda: stream_infer(manager, split, idx, source, params, run=run)
                )
                return

            if parsed.path == "/api/nextframe":
                direction = qs.get("direction", ["rows"])[0]
                try:
                    budget = float(qs.get("budget", ["0.25"])[0])
                except ValueError:
                    budget = 0.25
                strategy = qs.get("strategy", ["uncertainty"])[0]
                try:
                    max_gap = float(qs.get("max_gap", ["0.125"])[0])
                except ValueError:
                    max_gap = 0.125
                try:
                    seed = int(qs.get("seed", ["0"])[0])
                except ValueError:
                    seed = 0
                params = {
                    "n_samples": int(qs.get("n_samples", ["8"])[0]),
                    "steps": int(qs.get("steps", ["25"])[0]),
                    "eta": float(qs.get("eta", ["0"])[0]),
                    "recon": qs.get("recon", ["mean"])[0],
                    "seed": int(qs.get("seed", ["0"])[0]),
                }
                if manager.model is None:
                    self._send_json({"error": "Load a model first to simulate the next frame."},
                                    HTTPStatus.BAD_REQUEST)
                    return
                self._stream_response(
                    lambda: stream_next_frame(manager, direction, budget, strategy, params, seed, max_gap)
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/load":
                try:
                    req = self._read_json()
                    info = manager.load(req.get("checkpoint"))
                    self._send_json({"ok": True, "model": info})
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/cancel":
                manager.cancel_event.set()
                self._send_json({"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main():
    parser = argparse.ArgumentParser("Interactive microscopy inpainting viewer")
    parser.add_argument("-c", "--checkpoint", default=None,
                        help="Optional checkpoint to preload on startup")
    parser.add_argument("--device", default="auto",
                        help="auto (cuda > mps > cpu), cuda, mps or cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    manager = ModelManager(device_name=args.device)
    if args.checkpoint:
        print(f"Preloading checkpoint: {args.checkpoint} ...")
        try:
            info = manager.load(args.checkpoint)
            print(f"Loaded: {info}")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not preload checkpoint: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    url = f"http://{args.host}:{args.port}"
    print(f"\nMicroscopy Inpainting Viewer running at {url}\nPress Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
