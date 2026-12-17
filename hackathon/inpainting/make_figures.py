"""Figures for the presentation, from the saved test predictions (no model is run).

    python -m hackathon.inpainting.make_figures --out hackathon/figures

Needs (all under runs/, see BASELINES.md): hybrid/{recon,std}, diffusion_aug/pred_test/{recon,std},
baselines/{interp,biharmonic}/recon, each with its evaluation.csv from evaluate.py.

    examples.png     clean | damaged | reconstruction | uncertainty | true error, one row per damage type
    large_holes.png  the methods side by side on a torn and a cut-off image
    psnr_by_damage.png  PSNR per damage type and method (dot plot)
    calibration.png  observed against promised coverage of the uncertainty

Examples are representative, not the best ones: for each damage type, the image whose hybrid PSNR is
closest to the median of that type.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile

from .data import dtype_max, normalise, read_image, read_mask, scarred_rows

MANIFEST = "data/scarred/test/manifest.csv"
METHODS = {  # name -> (recon dir, std dir or None)
    "interpolation": ("runs/baselines/interp/recon", None),
    "biharmonic": ("runs/baselines/biharmonic/recon", None),
    "diffusion": ("runs/diffusion_aug/pred_test/recon", "runs/diffusion_aug/pred_test/std"),
    "hybrid": ("runs/hybrid/recon", "runs/hybrid/std"),
}
# reference palette, light mode, categorical slots in fixed order
COLORS = {"interpolation": "#257de0", "biharmonic": "#f47230", "diffusion": "#00b894", "hybrid": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LABELS = {"torn": "torn (large holes)", "aborted_scan": "aborted scan (cut off)", "undersampled_4x": "1 row in 4",
          "undersampled_2x": "1 row in 2", "detector_dust": "detector dust", "pixel_dropouts": "pixel dropouts",
          "structured_lines": "structured lines", "afm_scan": "AFM scan lines"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": "#c2c2c2", "axes.titlecolor": INK, "figure.facecolor": "white"})
    return plt


def load_eval(recon_dir):
    with open(Path(recon_dir) / "evaluation.csv", newline="") as fh:
        return {r["image"]: r for r in csv.DictReader(fh)}


def load_case(row, method):
    raw = read_image(row["scarred_path"])
    vmax = dtype_max(raw)
    rec_dir, std_dir = METHODS[method]
    rec = normalise(read_image(Path(rec_dir) / f"{row['stem']}.tif"))[0]
    std = None
    if std_dir:
        std = tifffile.imread(Path(std_dir) / f"{row['stem']}.tif").astype(np.float32)
        std = (std[..., 0] if std.ndim == 3 else std) / vmax
    return rec, std


def representative(rows, ev, label):
    cand = [r for r in rows if r["label"] == label and r["stem"] in ev]
    ps = np.array([float(ev[r["stem"]]["PSNR"]) for r in cand])
    return cand[int(np.argmin(np.abs(ps - np.median(ps))))]


def gray_limits(gt):
    lo, hi = np.percentile(gt, [1, 99])
    return float(lo), float(hi if hi > lo else lo + 1e-6)


def damaged_rgb(img, missing, lo, hi):
    g = np.clip((img - lo) / (hi - lo), 0, 1)
    rgb = np.repeat(g[..., None], 3, axis=-1)
    rgb[missing] = np.array([0xf4, 0x72, 0x30]) / 255            # missing pixels in orange
    return rgb


def fig_examples(rows, out, plt, labels=("torn", "aborted_scan", "undersampled_4x", "detector_dust")):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ev = load_eval(METHODS["hybrid"][0])
    fig = plt.figure(figsize=(13.5, 2.3 * len(labels) + 0.8))
    gs = fig.add_gridspec(len(labels), 6, width_ratios=[1, 1, 1, 1, 1, 0.05], wspace=0.06, hspace=0.12)
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(5)] for i in range(len(labels))])
    titles = ["clean (truth)", "damaged (orange = missing)", "reconstruction (hybrid)",
              "predicted uncertainty (std)", "true error |reconstruction − truth|"]
    for i, lab in enumerate(labels):
        r = representative(rows, ev, lab)
        gt = normalise(read_image(r["clean_path"]))[0]
        missing = read_mask(r["mask_path"])
        rec, std = load_case(r, "hybrid")
        err = np.abs(rec - gt) * missing
        lo, hi = gray_limits(gt)
        top = float(np.percentile(np.concatenate([err[missing], std[missing]]), 99)) or 1e-6
        panels = [(gt, "gray", lo, hi), (damaged_rgb(gt, missing, lo, hi), None, None, None),
                  (rec, "gray", lo, hi), (std, cmap, 0, top), (err, cmap, 0, top)]
        for j, (im, cm, a, b) in enumerate(panels):
            ax = axes[i, j]
            h = ax.imshow(im, cmap=cm, vmin=a, vmax=b, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=10)
            if j == 4:
                cb = fig.colorbar(h, cax=fig.add_subplot(gs[i, 5]))
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=7)
        p = float(ev[r["stem"]]["PSNR"])
        cov = ev[r["stem"]].get("coverage_90", "")
        axes[i, 0].set_ylabel(f"{LABELS[lab]}\n{p:.1f} dB, coverage {float(cov):.2f}" if cov else LABELS[lab],
                              fontsize=9, color=INK)
    fig.suptitle("Hybrid reconstruction on test images: the uncertainty is high where the error is high\n"
                 "(uncertainty and error share one colour scale per row; examples at the median PSNR of their type)",
                 fontsize=11, color=INK, y=0.995)
    fig.subplots_adjust(top=0.9)
    fig.savefig(out / "examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_large_holes(rows, out, plt, labels=("torn", "aborted_scan")):
    evs = {m: load_eval(METHODS[m][0]) for m in METHODS}
    order = ["interpolation", "biharmonic", "diffusion", "hybrid"]
    fig, axes = plt.subplots(len(labels), 2 + len(order), figsize=(15, 2.7 * len(labels)))
    for i, lab in enumerate(labels):
        r = representative(rows, evs["hybrid"], lab)
        gt = normalise(read_image(r["clean_path"]))[0]
        missing = read_mask(r["mask_path"])
        lo, hi = gray_limits(gt)
        ims = [(gt, "clean (truth)"), (damaged_rgb(gt, missing, lo, hi), "damaged")]
        for m in order:
            ims.append((load_case(r, m)[0], f"{m}\n{float(evs[m][r['stem']]['PSNR']):.1f} dB"))
        for j, (im, t) in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(t, fontsize=9.5, color=INK)
        axes[i, 0].set_ylabel(LABELS[lab], fontsize=10, color=INK)
    fig.suptitle("Large holes: the hybrid keeps the smooth level of biharmonic far from the border "
                 "and the diffusion detail near it (PSNR on the missing pixels)", fontsize=11, color=INK)
    fig.savefig(out / "large_holes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_psnr_by_damage(out, plt):
    order = ["interpolation", "biharmonic", "diffusion", "hybrid"]
    means = {}
    for m in order:
        ev = load_eval(METHODS[m][0])
        for lab in LABELS:
            v = [float(r["PSNR"]) for r in ev.values() if r["label"] == lab and r["PSNR"] not in ("", "inf")]
            means[(m, lab)] = float(np.mean(v))
    labs = sorted(LABELS, key=lambda l: -means[("hybrid", l)])
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    y = np.arange(len(labs))
    dodge = dict(zip(order, [-0.24, -0.08, 0.08, 0.24]))       # one row per method: no dot hides another
    for lab_i, lab in enumerate(labs):
        for m in order:
            ax.plot([27, means[(m, lab)]], [lab_i + dodge[m]] * 2, color=GRID, lw=1, zorder=1)
    for m in order:
        ax.scatter([means[(m, l)] for l in labs], y + dodge[m], s=46, color=COLORS[m], edgecolor="white",
                   linewidth=1.5, zorder=3, label=m)
    for lab_i, lab in enumerate(labs):                         # direct label: the hybrid value only
        ax.annotate(f"{means[('hybrid', lab)]:.1f}", (means[("hybrid", lab)], lab_i + dodge["hybrid"]),
                    xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(27, 47.5)
    ax.invert_yaxis()
    ax.set_yticks(y, [LABELS[l] for l in labs], color=INK)
    ax.set_xlabel("PSNR on the missing pixels (dB), 92 test images per type")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Reconstruction quality by damage type", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "psnr_by_damage.png", dpi=150)
    plt.close(fig)


def fig_calibration(rows, out, plt, per_image=4000):
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    z = norm.ppf((1 + levels) / 2)
    res = {}
    for m in ("diffusion", "hybrid"):
        ratios = []
        for r in rows:
            missing = read_mask(r["mask_path"])
            if not missing.any():
                continue
            gt = normalise(read_image(r["clean_path"]))[0]
            rec, std = load_case(r, m)
            q = np.abs(rec - gt)[missing] / np.maximum(std[missing], 1e-8)
            ratios.append(rng.choice(q, min(q.size, per_image), replace=False))
        q = np.concatenate(ratios)
        res[m] = np.array([(q <= zz).mean() for zz in z])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0.45, 1], [0.45, 1], color="#c2c2c2", lw=1.2, ls="--", zorder=1)
    ax.annotate("perfect calibration", (0.62, 0.64), rotation=38, fontsize=8.5, color=INK2)
    for m in ("diffusion", "hybrid"):
        ax.plot(levels, res[m], "-o", color=COLORS[m], lw=2, ms=6, mec="white", mew=1.5, label=m, zorder=3)
        ax.annotate(m, (levels[-1], res[m][-1]), xytext=(6, -2 if m == "hybrid" else -12),
                    textcoords="offset points", fontsize=9, color=INK)
    i90 = int(np.flatnonzero(levels == 0.9)[0])
    ax.annotate(f"at 90 %: hybrid {res['hybrid'][i90]:.3f}, diffusion {res['diffusion'][i90]:.3f}",
                (0.9, res["hybrid"][i90]), xytext=(-150, 28), textcoords="offset points", fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xlim(0.45, 1.04), ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("promised coverage (interval of ±z·std)")
    ax.set_ylabel("observed share of missing pixels inside")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Is the uncertainty honest? (736 test images)", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="hackathon/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = _style()
    rows = scarred_rows(MANIFEST)
    fig_examples(rows, out, plt)
    fig_large_holes(rows, out, plt)
    fig_psnr_by_damage(out, plt)
    res = fig_calibration(rows, out, plt)
    print("coverage at 50..99 %:", {m: np.round(v, 3).tolist() for m, v in res.items()})
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
