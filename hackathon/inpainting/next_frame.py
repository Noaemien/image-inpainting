"""Challenge 1.3: which rows to scan in the next frame of a time-lapse, and how to rebuild the rest.

Simulates a live scan of a whole session, frame after frame, with a fixed budget of rows per
frame (1 row in k). The first frame is scanned in full; every later frame only gets its budget,
and is rebuilt from those rows and the previous *reconstruction* (never the true previous frame),
so errors can build up as they would on the instrument.

Row selection (same number of rows for all):
    fixed     every k-th row, always the same rows
    shifted   every k-th row, shifted by one row each frame (each row refreshed every k frames)
    guided    a sparse regular backbone (share --backbone of the budget, shifted each frame) is scanned
              first; it shows where the sample changed since the previous reconstruction. The rest of
              the budget goes to the rows with the highest score = estimated change near the row
              + --age-weight x (frames since the row was last scanned) x typical change.
Reconstruction:
    single    this frame's rows only (linear interpolation down each column)
    temporal  previous reconstruction, re-aligned on this frame's rows (integer shift search), plus the
              difference measured on the scanned rows interpolated down each column. Falls back to
              `single` when the scanned rows no longer match the previous frame (scene change).

    python -m hackathon.inpainting.next_frame --session timelapse_2020-06-04_to_05 --tune   # choose guided settings
    python -m hackathon.inpainting.next_frame --session timelapse_2020-06-16_to_17 --keep 8,16 \
           --backbone 0.5 --age-weight 1 --out runs/next_frame

Scores: official evaluate.py metrics on the rows not scanned, every frame but the first.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from .data import ROOT, normalise, read_image
from .rows import enforce_max_gap, max_gap_rows

sys.path.insert(0, str(ROOT))
import evaluate as official_eval  # noqa: E402

SELECTIONS = ("fixed", "shifted", "guided")
RECONS = ("single", "temporal_full", "temporal")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def session_frames(session, manifest=ROOT / "data" / "split_manifest.csv"):
    with open(manifest, newline="") as fh:
        rows = sorted((r for r in csv.DictReader(fh) if r["session"] == session), key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"no image of session {session!r} in {manifest}")
    return [r["filename"] for r in rows], [normalise(read_image(ROOT / r["clean_path"]))[0] for r in rows]


# ----------------------------------------------------------------------------
# reconstruction
# ----------------------------------------------------------------------------

def interp_rows(values, scanned):
    """Fill the rows not scanned by linear interpolation down each column (constant past the ends)."""
    rows = np.flatnonzero(scanned)
    out = np.empty_like(values)
    x = np.arange(values.shape[0])
    for c in range(values.shape[1]):
        out[:, c] = np.interp(x, rows, values[rows, c])
    return out


def best_shift(prior, frame, scanned, max_shift):
    """Integer (dy, dx) that best aligns the prior on the scanned rows of the frame (mean squared error)."""
    rows = np.flatnonzero(scanned)
    best, best_err = (0, 0), np.mean((np.take(prior, rows, 0) - frame[rows]) ** 2)
    for dy, dx in itertools.product(range(-max_shift, max_shift + 1), repeat=2):
        if dy == dx == 0:
            continue
        p = np.roll(prior, (dy, dx), axis=(0, 1))
        err = np.mean((p[rows] - frame[rows]) ** 2)
        if err < best_err:
            best, best_err = (dy, dx), err
    return best


def detail_trust(frame, p, scanned, sigma):
    """How much to trust the detail of the previous frame, per pixel in [0, 1].

    Leave-out check on the scanned rows: every other scanned row is hidden, rebuilt from the others by
    interpolation, and we fit how much of the prior's detail (prior minus its own interpolation) explains
    what the interpolation missed. Least-squares ratio, smoothed over space (sigma px along the rows,
    interpolated between rows), so it is local: high where nothing moved, low where cells changed."""
    from scipy.ndimage import gaussian_filter1d

    rows = np.flatnonzero(scanned)
    if rows.size < 4:
        return np.zeros_like(frame)
    kept = np.zeros_like(scanned)
    kept[rows[0::2]] = True
    held = rows[1::2]
    y = frame[held] - interp_rows(np.where(kept[:, None], frame, 0.0), kept)[held]   # what interpolation missed
    x = p[held] - interp_rows(np.where(kept[:, None], p, 0.0), kept)[held]           # what the prior adds
    if sigma <= 0:                                                                     # one value per frame
        return np.full_like(frame, np.clip((x * y).sum() / max((x * x).sum(), 1e-12), 0, 1))
    xy, xx = np.zeros_like(frame), np.zeros_like(frame)
    xy[held] = gaussian_filter1d(x * y, sigma, axis=1)
    xx[held] = gaussian_filter1d(x * x, sigma, axis=1)
    mask = np.zeros_like(scanned)
    mask[held] = True
    xy, xx = interp_rows(xy, mask), interp_rows(xx, mask)
    return np.clip(xy / np.maximum(xx, 1e-12 + 1e-3 * xx.mean()), 0, 1)


def reconstruct(frame, scanned, prior, mode, max_shift=6, min_corr=0.8, sigma=15):
    """Returns (reconstruction, used_prior).
    temporal = interpolation of this frame's rows + trust x (detail of the re-aligned previous reconstruction)."""
    measured = np.where(scanned[:, None], frame, 0.0)
    single = interp_rows(measured, scanned)
    if mode == "single" or prior is None:
        return single, False
    dy, dx = best_shift(prior, frame, scanned, max_shift)
    p = np.roll(prior, (dy, dx), axis=(0, 1))
    rows = np.flatnonzero(scanned)
    a, b = p[rows].ravel(), frame[rows].ravel()
    if a.std() < 1e-8 or b.std() < 1e-8 or np.corrcoef(a, b)[0, 1] < min_corr:
        return single, False                                                # scene change: forget the past
    detail = p - interp_rows(np.where(scanned[:, None], p, 0.0), scanned)
    if mode == "temporal_full":
        return single + detail, True
    return single + detail_trust(frame, p, scanned, sigma) * detail, True


# ----------------------------------------------------------------------------
# row selection
# ----------------------------------------------------------------------------

def regular_rows(H, n, offset):
    """n rows spread evenly, shifted by `offset` (in rows)."""
    n = max(1, min(n, H))
    pos = (np.arange(n) * H / n + offset) % H
    return np.unique(pos.astype(int))


def select_rows(t, H, k, strategy, frame=None, prior=None, age=None, backbone=0.5, age_weight=1.0, max_gap=0):
    """Boolean (H,) mask of the rows to scan in frame t. `frame` is only read on the backbone rows.

    `max_gap` > 0 caps the longest run of unscanned rows; rows beyond the budget are scanned if needed.
    """
    scanned, score = _select_rows_budget(t, H, k, strategy, frame, prior, age, backbone, age_weight)
    if max_gap > 0:
        scanned = enforce_max_gap(scanned, max_gap, score)
    return scanned


def _select_rows_budget(t, H, k, strategy, frame, prior, age, backbone, age_weight):
    """(scanned, priority) with exactly the budget scanned; priority is None except for guided."""
    budget = max(1, round(H / k))
    scanned = np.zeros(H, bool)
    if strategy == "fixed":
        scanned[regular_rows(H, budget, 0)] = True
        return scanned, None
    if strategy == "shifted" or prior is None:
        scanned[regular_rows(H, budget, t % k)] = True
        return scanned, None

    # guided: 1) backbone, 2) measure the change since the previous reconstruction on it
    n_back = max(2, round(budget * backbone))
    scanned[regular_rows(H, n_back, (t * H / n_back / k) % (H / n_back))] = True
    change = np.abs(np.where(scanned[:, None], frame - prior, 0.0))
    change_rows = interp_rows(change, scanned).mean(axis=1)                 # estimated change per row
    typical = float(np.median(change_rows)) + 1e-8
    score = change_rows + age_weight * typical * (age / k)
    # 3) spend the rest on the highest scores, keeping picked rows at least 2 rows apart
    order = np.argsort(-score)
    for r in order:
        if scanned.sum() >= budget:
            break
        if not scanned[max(0, r - 1): r + 2].any():
            scanned[r] = True
    for r in order:                                                         # budget left: relax the spacing
        if scanned.sum() >= budget:
            break
        scanned[r] = True
    return scanned, score


# ----------------------------------------------------------------------------
# simulation
# ----------------------------------------------------------------------------

def simulate(frames, k, strategy, recon, backbone=0.5, age_weight=1.0, metrics=True, sigma=15, max_gap=0.0):
    """Scan a whole session. Returns one dict per frame (from the second one)."""
    H = frames[0].shape[0]
    prior = frames[0].copy()                                                # first frame scanned in full
    age = np.zeros(H)
    gap = max_gap_rows(max_gap, H)
    out = []
    for t in range(1, len(frames)):
        gt = frames[t]
        rows = select_rows(t, H, k, strategy, gt, prior, age, backbone, age_weight, gap)
        rec, used_prior = reconstruct(gt, rows, prior, recon, sigma=sigma)
        rec = np.clip(rec, 0, 1)
        rec[rows] = gt[rows]
        missing = np.repeat(~rows[:, None], gt.shape[1], axis=1)
        if metrics:
            m = official_eval.compute_metrics(gt, rec, missing)
        else:
            rng = float(gt.max() - gt.min()) or 1.0
            mse = float(np.mean((gt[missing] - rec[missing]) ** 2))
            m = {"PSNR": 10 * np.log10(rng ** 2 / mse) if mse > 0 else np.inf}
        out.append({"t": t, "rows_scanned": int(rows.sum()), "used_prior": used_prior, **m})
        age = np.where(rows, 0, age + 1)
        prior = rec
    return out


def mean(rs, key):
    v = np.array([float(r[key]) for r in rs if key in r], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="timelapse_2020-06-16_to_17")
    ap.add_argument("--keep", default="8,16", help="scan 1 row in k, for each k")
    ap.add_argument("--backbone", type=float, default=0.5, help="guided: share of the budget on the regular backbone")
    ap.add_argument("--age-weight", type=float, default=1.0, help="guided: weight of the time since a row was scanned")
    ap.add_argument("--max-gap", type=float, default=0.125,
                    help="longest run of unscanned rows, as a fraction of the frame height "
                         "(0.125 = H/8, 0.0625 = H/16, 0 = off); extra rows are scanned if the budget is too small")
    ap.add_argument("--tune", action="store_true", help="grid-search --backbone and --age-weight on this session")
    ap.add_argument("--out", default="runs/next_frame")
    a = ap.parse_args(argv)

    names, frames = session_frames(a.session)
    ks = [int(k) for k in a.keep.split(",")]
    print(f"{a.session}: {len(frames)} frames of {frames[0].shape}, first one scanned in full")

    if a.tune:
        print("guided + temporal, mean PSNR on the rows not scanned:")
        for k in ks:
            res = []
            for bb, aw in itertools.product([0.25, 0.5, 0.75], [0.0, 0.5, 1.0, 2.0, 4.0]):
                p = mean(simulate(frames, k, "guided", "temporal", bb, aw, metrics=False, max_gap=a.max_gap), "PSNR")
                res.append((p, bb, aw))
                print(f"  1 in {k:<2d} backbone {bb:.2f}  age weight {aw:.1f}:  {p:.2f} dB", flush=True)
            p, bb, aw = max(res)
            ref = mean(simulate(frames, k, "shifted", "temporal", metrics=False, max_gap=a.max_gap), "PSNR")
            print(f"  -> 1 in {k}: best backbone {bb}, age weight {aw} ({p:.2f} dB; shifted + temporal {ref:.2f} dB)")
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, summary = [], []
    for k in ks:
        for strategy, recon in itertools.product(SELECTIONS, RECONS):
            rs = simulate(frames, k, strategy, recon, a.backbone, a.age_weight, max_gap=a.max_gap)
            for r in rs:
                r.update({"session": a.session, "frame": names[r["t"]], "k": k, "selection": strategy, "recon": recon})
            all_rows += rs
            s = {"k": k, "selection": strategy, "recon": recon,
                 **{m: mean(rs, m) for m in ("PSNR", "SSIM", "gradient_Pearson")},
                 "worst_PSNR": float(np.min([r["PSNR"] for r in rs])),
                 "prior_used": float(np.mean([r["used_prior"] for r in rs]))}
            summary.append(s)
            print(f"1 in {k:<2d} {strategy:8s} {recon:8s}  PSNR {s['PSNR']:6.2f}  SSIM {s['SSIM']:.3f}  "
                  f"grad {s['gradient_Pearson']:.3f}  worst {s['worst_PSNR']:6.2f}  prior used {s['prior_used']:.0%}",
                  flush=True)

    keys = ["session", "frame", "t", "k", "selection", "recon", "rows_scanned", "used_prior", "missing_fraction",
            "PSNR", "SSIM", "Pearson", "NRMSE", "gradient_Pearson", "distribution_distance", "spectrum_error"]
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    lines = [f"Session `{a.session}`, {len(frames)} frames, first one scanned in full; guided: backbone "
             f"{a.backbone}, age weight {a.age_weight}; max unscanned gap {a.max_gap} of the height. Means over frames 2..{len(frames)} on the rows not scanned.", "",
             "| rows scanned | selection | reconstruction | PSNR (dB) | SSIM | gradient corr. | worst frame PSNR | previous frame used |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| 1 in {s['k']} | {s['selection']} | {s['recon']} | {s['PSNR']:.2f} | {s['SSIM']:.3f} | "
                     f"{s['gradient_Pearson']:.3f} | {s['worst_PSNR']:.2f} | {s['prior_used']:.0%} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    plot(all_rows, ks, out)
    print(f"\nresults -> {out / 'results.csv'}\nsummary -> {out / 'summary.md'}\nplot    -> {out / 'next_frame.png'}")


def plot(rows, ks, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [("fixed", "single", "tab:gray", ":"), ("shifted", "single", "tab:blue", ":"),
             ("shifted", "temporal_full", "tab:red", "--"), ("shifted", "temporal", "tab:blue", "-"),
             ("guided", "temporal", "tab:green", "-")]
    fig, axes = plt.subplots(1, len(ks), figsize=(6.5 * len(ks), 4.2), squeeze=False)
    for ax, k in zip(axes[0], ks):
        for strategy, recon, color, style in shown:
            rs = sorted((r for r in rows if int(r["k"]) == k and r["selection"] == strategy and r["recon"] == recon),
                        key=lambda r: int(r["t"]))
            ax.plot([int(r["t"]) + 1 for r in rs], [float(r["PSNR"]) for r in rs], style, color=color,
                    lw=1.5 if style == "-" else 1.0, label=f"{strategy} rows / {recon}")
        ax.set_title(f"1 row in {k} scanned per frame")
        ax.set_xlabel("frame of the session")
        ax.set_ylabel("PSNR on rows not scanned (dB)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "next_frame.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
