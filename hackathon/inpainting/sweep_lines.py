"""How few scan lines are enough? Reconstruction quality against the share of rows scanned.

For clean test images, keep only 1 row in k (k = 2, 3, 4, 6, 8, 12, 16 by default), with several
skipping patterns, reconstruct with one or more trained models, and score the missing pixels with
the official evaluate.py metrics. A linear interpolation between the kept rows is scored too, as a
baseline any model has to beat.

    python -m hackathon.inpainting.sweep_lines --ckpt runs/diffusion_aug/best.pt --out runs/sweep_lines
    # compare several models on the same masks
    python -m hackathon.inpainting.sweep_lines --ckpt runs/diffusion_aug/best.pt --ckpt runs/unet_b32/best.pt

Patterns (what is scanned):
    regular  every k-th row, random start row            (plain undersampled scan)
    random   the same number of rows, drawn at random    (random line skipping)
    pixels   the same share of pixels, drawn at random   (sparse / compressed-sensing style scan)

Outputs in --out:
    results.csv   one line per image x pattern x k x method (the run resumes from it if stopped)
    summary.csv   means per pattern x k x method
    summary.md    the same as a Markdown table, plus the fewest rows that reach --target-psnr / --target-ssim
    sweep.png     PSNR, SSIM, gradient correlation and coverage 90 % against the share of rows scanned

The uncertainty uses the calibration.json found next to each checkpoint (fitted on the normal
val damage, not on these masks): coverage here shows whether that calibration still holds when
far fewer rows are measured.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .data import ROOT, clean_paths, normalise, read_image
from .model import ProbUNet, pick_device
from .model import predict as unet_predict
from .predict import distance_to_measured, scale_map

sys.path.insert(0, str(ROOT))
import evaluate as official_eval  # noqa: E402

METRICS = ["missing_fraction", "PSNR", "SSIM", "Pearson", "NRMSE", "gradient_Pearson",
           "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]
PATTERNS = ("regular", "random", "pixels")


# ----------------------------------------------------------------------------
# masks and baseline
# ----------------------------------------------------------------------------

def scan_mask(shape, pattern, k, rng):
    """True = missing. About 1/k of the rows (or pixels) are measured."""
    H, W = shape
    if pattern == "regular":
        kept = np.zeros(H, bool)
        kept[int(rng.integers(k))::k] = True
        return np.repeat(~kept[:, None], W, axis=1)
    if pattern == "random":
        kept = np.zeros(H, bool)
        kept[rng.choice(H, max(1, round(H / k)), replace=False)] = True
        return np.repeat(~kept[:, None], W, axis=1)
    if pattern == "pixels":
        kept = np.zeros(H * W, bool)
        kept[rng.choice(H * W, max(1, round(H * W / k)), replace=False)] = True
        return ~kept.reshape(H, W)
    raise ValueError(f"unknown pattern {pattern!r}")


def baseline(img, missing):
    """Linear interpolation between measured rows (row patterns), nearest measured pixel otherwise."""
    rows_missing = missing.all(axis=1)
    if (missing == rows_missing[:, None]).all():
        kept = np.flatnonzero(~rows_missing)
        out = img.copy()
        for c in range(img.shape[1]):
            out[:, c] = np.interp(np.arange(img.shape[0]), kept, img[kept, c])
        return out
    _, (iy, ix) = distance_transform_edt(missing, return_indices=True)
    return img[iy, ix]


# ----------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------

def load_method(path, device):
    """A trained checkpoint -> (name, predict(img, valid, seed) -> (recon, std), calibration or None)."""
    import json

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cal_path = Path(path).parent / "calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
    name = Path(path).parent.name
    dev = pick_device(device)
    if isinstance(ckpt, dict) and (ckpt.get("kind") == "diffusion" or "arch" in ckpt):
        from .diffusion import DiffUNet
        from .diffusion import predict as diff_predict

        model = DiffUNet(**ckpt["arch"])
        model.load_state_dict(ckpt["model"])
        model = model.to(dev).eval()
        sd_eps = float(ckpt.get("sd_eps", 1e-3))

        def run(img, valid, seed, a):
            r, s = diff_predict(model, img, valid, n=a.n_samples, steps=a.steps, batch=a.batch,
                                seed=seed, recon=a.recon, sd_eps=sd_eps)
            return r.numpy(), s.numpy()
    else:
        model = ProbUNet(in_ch=ckpt["in_ch"], base=ckpt["base"])
        model.load_state_dict(ckpt["model"])
        model = model.to(dev).eval()

        def run(img, valid, seed, a):
            with torch.no_grad():
                r, s = unet_predict(model, img, valid)
            return r.numpy(), s.numpy()
    return name, run, cal


# ----------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------

def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["pattern"], int(r["k"])), []).append(r)
    out = []
    for (method, pattern, k), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        s = {"method": method, "pattern": pattern, "k": k, "rows_scanned_pct": round(100 / k, 1), "n": len(rs)}
        for m in METRICS:
            v = np.array([_f(r.get(m)) for r in rs])
            s[m] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out.append(s)
    return out


def fewest(summary, metric, target):
    """Per method x pattern: the largest k (fewest rows) whose mean metric still reaches target."""
    best = {}
    for s in summary:
        key = (s["method"], s["pattern"])
        if s[metric] >= target and s["k"] > best.get(key, 0):
            best[key] = s["k"]
    return best


def write_summary(summary, out, a):
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in s.items()})

    lines = ["| method | pattern | rows scanned | PSNR (dB) | SSIM | gradient corr. | uncert. vs error | coverage 90 % | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['pattern']} | 1 in {s['k']} ({s['rows_scanned_pct']:g} %) "
                     f"| {s['PSNR']:.2f} | {s['SSIM']:.3f} | {s['gradient_Pearson']:.3f} "
                     f"| {s['uncertainty_vs_error_Pearson']:.3f} | {s['coverage_90']:.3f} | {s['n']} |")
    lines += ["", f"Fewest rows (largest k) whose mean still reaches PSNR >= {a.target_psnr} dB / "
                  f"SSIM >= {a.target_ssim}:", ""]
    fp, fs = fewest(summary, "PSNR", a.target_psnr), fewest(summary, "SSIM", a.target_ssim)
    for key in sorted(set(fp) | set(fs) | {(s["method"], s["pattern"]) for s in summary}):
        kp, ks = fp.get(key), fs.get(key)
        lines.append(f"- {key[0]} / {key[1]}: PSNR target {'1 row in ' + str(kp) if kp else 'never reached'}, "
                     f"SSIM target {'1 row in ' + str(ks) if ks else 'never reached'}")
    (out / "summary.md").write_text("\n".join(lines).replace("nan", "–") + "\n")
    return "\n".join(lines)


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = sorted({s["method"] for s in summary}, key=lambda m: (m == "interp", m))
    patterns = [p for p in PATTERNS if any(s["pattern"] == p for s in summary)]
    colors = dict(zip(methods, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    styles = dict(zip(PATTERNS, ["-", "--", ":"]))
    panels = [("PSNR", "PSNR on missing pixels (dB)"), ("SSIM", "SSIM on missing pixels"),
              ("gradient_Pearson", "gradient correlation"), ("coverage_90", "coverage 90 % (ideal 0.90)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (m, title) in zip(axes.ravel(), panels):
        for meth in methods:
            for p in patterns:
                pts = sorted((s["rows_scanned_pct"], s[m]) for s in summary
                             if s["method"] == meth and s["pattern"] == p and np.isfinite(s[m]))
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, styles[p], marker="o", ms=4, color=colors[meth], label=f"{meth} / {p}")
        if m == "coverage_90":
            ax.axhline(0.9, color="grey", lw=0.8)
        ax.set_xscale("log")
        ticks = sorted({s["rows_scanned_pct"] for s in summary})
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("% of rows scanned (log scale)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sweep.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="trained checkpoint (repeat to compare)")
    ap.add_argument("--out", default="runs/sweep_lines")
    ap.add_argument("--split", default="test", help="clean images to use (never train)")
    ap.add_argument("--n-images", type=int, default=100, help="evenly spread over the split, 0 = all")
    ap.add_argument("--keep", default="2,3,4,6,8,12,16", help="keep 1 row in k, for each k")
    ap.add_argument("--patterns", default="regular,random", help=f"comma list from {','.join(PATTERNS)}")
    ap.add_argument("--n-samples", type=int, default=8, help="diffusion draws per image")
    ap.add_argument("--steps", type=int, default=25, help="diffusion DDIM steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--recon", choices=["mean", "median", "sample"], default="median")
    ap.add_argument("--no-baseline", action="store_true", help="skip the interpolation baseline")
    ap.add_argument("--target-psnr", type=float, default=35.0)
    ap.add_argument("--target-ssim", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ks = [int(k) for k in a.keep.split(",")]
    patterns = [p.strip() for p in a.patterns.split(",") if p.strip()]
    for p in patterns:
        if p not in PATTERNS:
            ap.error(f"unknown pattern {p!r}")

    paths = clean_paths(a.split)
    if a.n_images and a.n_images < len(paths):
        paths = [paths[i] for i in np.unique(np.linspace(0, len(paths) - 1, a.n_images).round().astype(int))]
    methods = [load_method(c, a.device) for c in a.ckpt]
    names = [m[0] for m in methods] + ([] if a.no_baseline else ["interp"])
    if len(set(names)) != len(names):
        ap.error(f"two methods share a name {names}: put the checkpoints in different folders")
    print(f"{len(paths)} {a.split} images x {len(patterns)} patterns x {len(ks)} levels | methods: {', '.join(names)}"
          f" | device {pick_device(a.device)}")
    for name, _, cal in methods:
        print(f"  {name}: {'calibration.json found' if cal else 'no calibration.json (raw std)'}")

    res_path = out / "results.csv"
    rows, done = [], set()
    if res_path.exists():
        with open(res_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        done = {(r["image"], r["pattern"], r["k"], r["method"]) for r in rows}
        print(f"resuming: {len(rows)} results already in {res_path}")
    fields = ["image", "pattern", "k", "rows_scanned_pct", "method", "seconds"] + METRICS
    fh = open(res_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    if not rows:
        writer.writeheader()

    jobs = [(p, k, path) for p in patterns for k in ks for path in paths]
    t0, n_new = time.time(), 0
    for j, (pattern, k, path) in enumerate(jobs, 1):
        todo = [n for n in names if (path.stem, pattern, str(k), n) not in done]
        if not todo:
            continue
        gt, _ = normalise(read_image(path))
        # same mask for every method: the seed depends on the image, the pattern and k only
        seed = (a.seed, sum(map(ord, path.stem)), PATTERNS.index(pattern), k)
        missing = scan_mask(gt.shape, pattern, k, np.random.default_rng(seed))
        valid = (~missing).astype(np.float32)
        dist = distance_to_measured(missing)
        for name, run, cal in methods:
            if name not in todo:
                continue
            t = time.time()
            rec, std = run(gt * valid, valid, j, a)
            rec[~missing] = gt[~missing]
            std = std * scale_map(cal, dist) if cal else std
            m = official_eval.compute_metrics(gt, rec, missing, std)
            rows.append(r := {"image": path.stem, "pattern": pattern, "k": k, "rows_scanned_pct": round(100 / k, 1),
                              "method": name, "seconds": round(time.time() - t, 2), **m})
            writer.writerow(r)
        if "interp" in todo:
            m = official_eval.compute_metrics(gt, baseline(gt, missing), missing)
            rows.append(r := {"image": path.stem, "pattern": pattern, "k": k, "rows_scanned_pct": round(100 / k, 1),
                              "method": "interp", "seconds": 0, **m})
            writer.writerow(r)
        fh.flush()
        n_new += 1
        if n_new % 20 == 0 or j == len(jobs):
            el = time.time() - t0
            print(f"  {j}/{len(jobs)}  {pattern} 1/{k}  ({el / n_new:.1f} s/image, "
                  f"~{el / n_new * (len(jobs) - j) / 60:.0f} min left)", flush=True)
    fh.close()

    summary = summarise(rows)
    print("\n" + write_summary(summary, out, a))
    plot(summary, out)
    print(f"\nresults -> {res_path}\nsummary -> {out / 'summary.md'}, {out / 'summary.csv'}\nplot    -> {out / 'sweep.png'}")


if __name__ == "__main__":
    main()
