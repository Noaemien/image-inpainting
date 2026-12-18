"""Scan-line helpers shared by next-frame selection at inference time."""

from __future__ import annotations

import numpy as np


def max_gap_rows(frac: float, n_lines: int) -> int:
    """Convert a gap fraction of the frame (e.g. 0.125 = H/8) to a row count; 0 means off."""
    if frac <= 0:
        return 0
    return max(1, int(frac * n_lines))


def unknown_runs(kept: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every contiguous run of False in `kept`."""
    runs, start = [], None
    for i, v in enumerate(kept):
        if not v and start is None:
            start = i
        elif v and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(kept) - start))
    return runs


def longest_gap(kept: np.ndarray) -> int:
    runs = unknown_runs(kept)
    return max((n for _, n in runs), default=0)


def enforce_max_gap(
    kept: np.ndarray,
    max_gap: int,
    priority: np.ndarray | None = None,
    locked: np.ndarray | None = None,
) -> np.ndarray:
    """Make sure no run of unknown lines is longer than `max_gap`, keeping the known count if possible.

    Among all placements with the same number of known lines and no gap longer than `max_gap`,
    picks the one that keeps the most of the originally known lines, then the highest total
    `priority` (higher = keep). `locked` lines always stay known. If the count is too small to
    meet `max_gap`, the smallest larger count that can is used.
    """
    kept = np.asarray(kept, dtype=bool).copy()
    H = kept.size
    if max_gap <= 0 or H == 0 or longest_gap(kept) <= max_gap:
        return kept
    G = int(max_gap)
    locked = np.zeros(H, bool) if locked is None else np.asarray(locked, dtype=bool)
    prio = np.zeros(H) if priority is None else np.asarray(priority, dtype=np.float64)
    lo, hi = float(prio.min()), float(prio.max())
    prio = (prio - lo) / (hi - lo) if hi > lo else np.zeros(H)
    # one original line outweighs any sum of priorities; one locked line outweighs everything else
    val = kept.astype(np.float64) + prio / (H + 1) + locked * (2.0 * H + 2)
    n_locked = int(locked.sum())

    n = max(int(kept.sum()), n_locked, 1)
    while n <= H:
        sel = _best_placement(val, n, G)
        if sel is not None and (sel[locked]).all():
            return sel
        n += 1
    return np.ones(H, bool)


def _best_placement(val: np.ndarray, n: int, G: int) -> np.ndarray | None:
    """Pick exactly n lines maximising sum(val) with every unknown run <= G, or None if impossible."""
    H = val.size
    neg = -np.inf
    dp = np.where(np.arange(H) <= G, val, neg)
    back = np.zeros((n, H), dtype=np.int64)
    for j in range(1, n):
        padded = np.concatenate([np.full(G + 1, neg), dp])
        win = np.lib.stride_tricks.sliding_window_view(padded, G + 1)[:H]   # dp[r-G-1 .. r-1]
        arg = win.argmax(axis=1)
        best = win[np.arange(H), arg]
        back[j] = np.arange(H) - G - 1 + arg
        dp = np.where(np.isfinite(best), best + val, neg)
    tail = np.arange(H) >= H - 1 - G
    scores = np.where(tail, dp, neg)
    r = int(scores.argmax())
    if not np.isfinite(scores[r]):
        return None
    sel = np.zeros(H, bool)
    for j in range(n - 1, -1, -1):
        sel[r] = True
        r = int(back[j, r])
    return sel
