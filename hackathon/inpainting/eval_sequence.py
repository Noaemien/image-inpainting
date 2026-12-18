"""Closed-loop next-frame line-skipping evaluation on contiguous test sequences.

    python -m hackathon.inpainting.eval_sequence \
        --seq-ckpt runs/diffusion_seq/best.pt \
        --single-ckpt runs/diffusion_aug_cos500/best.pt \
        --keep 2,4,8 --out runs/eval_sequence

For each contiguous run (delta_idx == 1), frame 0 is scanned completely, then for
every subsequent frame t >= 1 only ~1/k of the rows are scanned and the previous
*reconstruction* (not ground truth) is fed back into the temporal model.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, denormalise, normalise, read_image
from .diffusion import DiffUNet, predict as single_predict
from .model import pick_device
from .rows import enforce_max_gap, longest_gap, max_gap_rows
from .sequence import align_prev, load_sequences, temporal_predict

sys.path.insert(0, str(ROOT))
import evaluate as official_eval  # noqa: E402


def _norm01(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo + 1e-12 else np.zeros_like(v)


def _fill_to_budget(kept: np.ndarray, n_keep: int, rng: np.random.Generator) -> np.ndarray:
    """Adjust boolean mask (keeping border rows 0 and -1) to have exact count n_keep."""
    H = len(kept)
    n_keep = max(2, min(n_keep, H))
    kept[0] = True
    kept[H - 1] = True
    cur = int(kept.sum())
    if cur > n_keep:
        interior = np.flatnonzero(kept)
        interior = interior[(interior > 0) & (interior < H - 1)]
        drop = rng.choice(interior, size=min(cur - n_keep, len(interior)), replace=False)
        kept[drop] = False
    elif cur < n_keep:
        avail = np.flatnonzero(~kept)
        add = rng.choice(avail, size=min(n_keep - cur, len(avail)), replace=False)
        kept[add] = True
    return kept


def _adaptive_score(last_std, prev1, prev2, age, weights) -> np.ndarray:
    """Per-row priority for seq_adaptive: uncertainty + motion + age (higher = scan first)."""
    H = len(age)
    w_u, w_m, w_a = weights
    u_row = _norm01(last_std.mean(axis=1))
    if prev2 is not None:
        m_row = _norm01(np.abs(prev1 - prev2).mean(axis=1))
    else:
        m_row = np.zeros(H, dtype=np.float32)
    a_row = _norm01(age.astype(np.float32))
    return w_u * u_row + w_m * m_row + w_a * a_row


def choose_rows(
    H: int,
    n_keep: int,
    t: int,
    k: int,
    strategy: str,
    rng: np.random.Generator,
    last_std: np.ndarray,
    prev1: np.ndarray,
    prev2: np.ndarray | None,
    age: np.ndarray,
    weights: tuple[float, float, float],
    backbone_frac: float = 0.5,
    max_gap: int = 0,
) -> np.ndarray:
    """Return boolean array of shape (H,) with True = scan this row.

    The budget is exactly n_keep, unless `max_gap` > 0 (longest run of unscanned rows) cannot be
    met with n_keep rows: then extra rows are scanned.
    """
    kept = _choose_rows_budget(H, n_keep, t, k, strategy, rng, last_std, prev1, prev2, age,
                               weights, backbone_frac)
    if max_gap <= 0:
        return kept
    if strategy == "seq_adaptive" and t > 1:
        priority = _adaptive_score(last_std, prev1, prev2, age, weights)
    elif strategy == "seq_random":
        priority = rng.random(H)
    else:
        priority = None
    locked = np.zeros(H, dtype=bool)
    locked[[0, H - 1]] = True
    return enforce_max_gap(kept, max_gap, priority, locked)


def _choose_rows_budget(
    H: int,
    n_keep: int,
    t: int,
    k: int,
    strategy: str,
    rng: np.random.Generator,
    last_std: np.ndarray,
    prev1: np.ndarray,
    prev2: np.ndarray | None,
    age: np.ndarray,
    weights: tuple[float, float, float],
    backbone_frac: float = 0.5,
) -> np.ndarray:
    """Boolean (H,) mask with exactly n_keep rows scanned, before any gap constraint."""
    n_keep = max(2, min(n_keep, H))
    kept = np.zeros(H, dtype=bool)
    kept[0] = True
    kept[H - 1] = True
    if strategy in ("single_reg", "seq_regular"):
        idx = np.linspace(0, H - 1, n_keep).round().astype(int)
        kept[idx] = True
        return _fill_to_budget(kept, n_keep, rng)
    elif strategy in ("copy_prev", "seq_staggered"):
        offset = t % k
        kept[offset::k] = True
        return _fill_to_budget(kept, n_keep, rng)
    elif strategy == "seq_random":
        return _fill_to_budget(kept, n_keep, rng)
    elif strategy == "seq_adaptive":
        # On frame 1 (no prior uncertainty/motion yet), start with evenly spaced rows
        if t == 1:
            idx = np.linspace(0, H - 1, n_keep).round().astype(int)
            kept[idx] = True
            return _fill_to_budget(kept, n_keep, rng)
        # 1) Evenly spaced backbone (prevents giant blind gaps)
        n_back = max(2, int(round(n_keep * backbone_frac)))
        back_idx = np.linspace(0, H - 1, n_back).round().astype(int)
        kept[back_idx] = True
        # 2) Spend the rest of the budget on the highest-priority (uncertainty + motion + age) rows
        rem = n_keep - int(kept.sum())
        if rem > 0:
            score = _adaptive_score(last_std, prev1, prev2, age, weights)
            score[kept] = -1e9
            top = np.argsort(-(score + 1e-6 * np.sin(np.arange(H) * 1.7 + t)))[:rem]
            kept[top] = True
        return _fill_to_budget(kept, n_keep, rng)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")


def load_diff(path: str | Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DiffUNet(**ckpt["arch"])
    model.load_state_dict(ckpt["model"], strict=True)
    sd_eps = float(ckpt.get("sd_eps", 0.02))
    return model.to(device).eval(), sd_eps


def plot_results(rows: list[dict], out_path: Path, ks: list[int]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(rows)
    strategies = [s for s in ["copy_prev", "single_reg", "seq_regular", "seq_staggered", "seq_random", "seq_adaptive"]
                  if s in df["strategy"].unique()]
    colors = {
        "copy_prev": "#888888",
        "single_reg": "#d97706",
        "seq_regular": "#2563eb",
        "seq_staggered": "#0891b2",
        "seq_random": "#7c3aed",
        "seq_adaptive": "#dc2626",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # Panel 1: PSNR vs speedup k
    ax = axes[0]
    for s in strategies:
        sub = df[df["strategy"] == s].groupby("k")["psnr_miss"].mean()
        ax.plot(sub.index, sub.values, marker="o", label=s, color=colors.get(s), linewidth=2)
    ax.set_xlabel("Speedup k (keep 1 in k rows)")
    ax.set_ylabel("PSNR on missing pixels (dB)")
    ax.set_title("Overall missing-pixel PSNR")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: PSNR on top-15% moving pixels vs k
    ax = axes[1]
    for s in strategies:
        sub = df[df["strategy"] == s].groupby("k")["psnr_moving"].mean()
        ax.plot(sub.index, sub.values, marker="s", label=s, color=colors.get(s), linewidth=2)
    ax.set_xlabel("Speedup k (keep 1 in k rows)")
    ax.set_ylabel("PSNR on top-15% moving pixels (dB)")
    ax.set_title("Accuracy on moving regions")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Drift check (PSNR vs frame index t at highest k)
    k_show = ks[-1]
    ax = axes[2]
    df_k = df[df["k"] == k_show]
    for s in strategies:
        sub = df_k[df_k["strategy"] == s].groupby("t")["psnr_miss"].mean()
        ax.plot(sub.index, sub.values, marker=".", label=s, color=colors.get(s), linewidth=1.8)
    ax.set_xlabel("Frame step t in closed-loop rollout")
    ax.set_ylabel("PSNR on missing pixels (dB)")
    ax.set_title(f"Closed-loop stability (k={k_show}x)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq-ckpt", required=True)
    ap.add_argument("--single-ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--keep", default="2,4,8")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--weights", type=float, nargs=3, default=[0.45, 0.35, 0.20],
                    metavar=("W_UNC", "W_MOT", "W_AGE"))
    ap.add_argument("--max-gap", type=float, default=0.125,
                    help="longest run of unscanned rows, as a fraction of the frame height "
                         "(0.125 = H/8, 0.0625 = H/16, 0 = off); extra rows are scanned if the budget is too small")
    ap.add_argument("--out", default="runs/eval_sequence")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    device = pick_device(a.device)
    seq_model, seq_eps = load_diff(a.seq_ckpt, device)
    sgl_model, sgl_eps = load_diff(a.single_ckpt, device)
    ks = [int(x) for x in a.keep.split(",")]
    runs = load_sequences(a.split, min_len=a.min_len)
    print(f"loaded {len(runs)} contiguous runs (min_len={a.min_len}) from {a.split} on {device}")
    print(f"max unscanned gap: {a.max_gap} of the frame height" + (" (off)" if a.max_gap <= 0 else ""))

    # Preload raw & normalized frames
    loaded = []
    for r_id, (sess, items) in enumerate(runs):
        frames = []
        for idx, p in items:
            raw = read_image(p)
            img, vmax = normalise(raw)
            frames.append((idx, raw, img, vmax))
        loaded.append((r_id, sess, frames))

    strategies = ["copy_prev", "single_reg", "seq_regular", "seq_staggered", "seq_random", "seq_adaptive"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()

    for k in ks:
        for r_id, sess, frames in loaded:
            for strat in strategies:
                rng = np.random.default_rng(a.seed + r_id * 100 + k * 10 + strategies.index(strat))
                _, raw0, img0, _ = frames[0]
                H, W = img0.shape
                n_keep = max(1, round(H / k))
                gap = max_gap_rows(a.max_gap, H)
                prev1 = img0.copy()
                prev2 = None
                age = np.zeros(H, dtype=np.int32)
                last_std = np.zeros((H, W), dtype=np.float32)

                for t in range(1, len(frames)):
                    fidx, raw_t, gt, vmax = frames[t]
                    _, _, gt_prev, _ = frames[t - 1]
                    kept = choose_rows(H, n_keep, t, k, strat, rng, last_std, prev1, prev2, age, tuple(a.weights),
                                       max_gap=gap)
                    valid = np.repeat(kept[:, None], W, axis=1).astype(np.float32)
                    miss = valid < 0.5

                    if strat == "copy_prev":
                        rec = align_prev(prev1, gt * valid, valid)
                        std = np.zeros_like(rec)
                    elif strat == "single_reg":
                        rt, st = single_predict(sgl_model, gt * valid, valid, n=a.n_samples,
                                                steps=a.steps, seed=t, recon="median", sd_eps=sgl_eps)
                        rec, std = rt.numpy(), st.numpy()
                    else:
                        rec, std = temporal_predict(seq_model, gt * valid, valid, prev1=prev1, prev2=prev2,
                                                    n=a.n_samples, steps=a.steps, seed=t, recon="median",
                                                    sd_eps=seq_eps)

                    rec = np.clip(rec, 0.0, 1.0).astype(np.float32)
                    rec[~miss] = gt[~miss]

                    # Metrics on missing pixels
                    err2 = (rec - gt) ** 2
                    mse_m = float(err2[miss].mean())
                    psnr_m = 10 * math.log10(1.0 / max(mse_m, 1e-12))
                    mae_m = float(np.abs(rec - gt)[miss].mean())

                    # Top-15% moving missing pixels (relative to true previous frame, affine-aligned)
                    gt_prev_al = align_prev(gt_prev, gt, np.ones_like(valid))
                    motion = np.abs(gt - gt_prev_al)
                    thr = float(np.quantile(motion[miss], 0.85))
                    mov = miss & (motion >= thr)
                    mse_mov = float(err2[mov].mean()) if mov.any() else mse_m
                    psnr_mov = 10 * math.log10(1.0 / max(mse_mov, 1e-12))

                    # Official SSIM on missing pixels
                    rec_raw = denormalise(rec, raw_t, vmax)
                    rec_raw[~miss] = raw_t[~miss]
                    om = official_eval.compute_metrics(raw_t, rec_raw, miss, None)

                    rows.append({
                        "run_id": r_id, "session": sess, "frame_idx": fidx, "t": t, "k": k,
                        "strategy": strat, "scanned_pct": round(100.0 * float(kept.mean()), 2),
                        "rows_scanned": int(kept.sum()), "budget_rows": n_keep, "max_gap_rows": gap,
                        "longest_gap": longest_gap(kept),
                        "psnr_miss": psnr_m, "psnr_moving": psnr_mov,
                        "ssim_miss": float(om.get("SSIM", float("nan"))),
                        "mae_miss": mae_m,
                    })

                    prev2 = prev1
                    prev1 = rec
                    age[~kept] += 1
                    age[kept] = 0
                    last_std = std
            print(f"  k={k}  run {r_id+1}/{len(loaded)} ({sess}, {len(frames)}f)  [{time.time()-t0:.0f}s]", flush=True)

    # Write results.csv
    res_path = out / "results.csv"
    with open(res_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    import pandas as pd
    df = pd.DataFrame(rows)
    summ = df.groupby(["k", "strategy"], sort=False)[["psnr_miss", "psnr_moving", "ssim_miss", "mae_miss",
                                                      "rows_scanned", "longest_gap"]].mean().round(4)
    summ.to_csv(out / "summary.csv")
    try:
        table_txt = summ.to_markdown()
    except Exception:
        table_txt = "```\n" + summ.to_string() + "\n```"
    md = ["# Closed-loop next-frame line-skipping results\n",
          f"Max unscanned gap: {a.max_gap} of the frame height" + (" (off)" if a.max_gap <= 0 else "") + "\n",
          table_txt, "\n"]
    (out / "summary.md").write_text("\n".join(md))
    print("\n" + summ.to_string())
    plot_results(rows, out / "rollout.png", ks)
    print(f"\nsaved -> {res_path}, {out / 'summary.md'}, {out / 'rollout.png'}")


if __name__ == "__main__":
    main()
