import numpy as np
import pytest

from hackathon.inpainting.eval_sequence import choose_rows
from hackathon.inpainting.next_frame import select_rows
from hackathon.inpainting.rows import enforce_max_gap, longest_gap, max_gap_rows


def test_max_gap_rows():
    assert max_gap_rows(0, 200) == 0
    assert max_gap_rows(0.125, 200) == 25
    assert max_gap_rows(0.0625, 200) == 12


def test_noop_when_already_within_gap():
    kept = np.zeros(100, bool)
    kept[::10] = True
    assert np.array_equal(enforce_max_gap(kept, 20), kept)


def test_splits_big_gap_and_keeps_budget():
    kept = np.zeros(200, bool)
    kept[:12] = True  # 12 rows clustered at the top -> 188-row gap
    out = enforce_max_gap(kept, 25)
    assert longest_gap(out) <= 25
    assert out.sum() == 12


def test_infeasible_adds_rows():
    kept = np.zeros(200, bool)
    kept[:12] = True
    out = enforce_max_gap(kept, 12)
    assert longest_gap(out) <= 12
    assert out.sum() > 12


def test_locked_and_priority():
    kept = np.zeros(50, bool)
    kept[[0, 1, 2, 49]] = True
    prio = np.zeros(50)
    prio[1] = 5.0
    locked = np.zeros(50, bool)
    locked[[0, 49]] = True
    out = enforce_max_gap(kept, 30, prio, locked)
    assert out[0] and out[49] and out[1]
    assert longest_gap(out) <= 30 and out.sum() == 4


@pytest.mark.parametrize("strategy", ["copy_prev", "single_reg", "seq_regular", "seq_staggered", "seq_random", "seq_adaptive"])
@pytest.mark.parametrize("k,gap", [(4, 25), (8, 25), (16, 25), (8, 12), (16, 12)])
def test_choose_rows_gap(strategy, k, gap):
    H, W = 200, 30
    rng = np.random.default_rng(0)
    gen = np.random.default_rng(1)
    n_keep = round(H / k)
    for t in range(1, 5):
        kept = choose_rows(H, n_keep, t, k, strategy, rng, gen.random((H, W)), gen.random((H, W)),
                           gen.random((H, W)), gen.integers(0, 5, H), (0.45, 0.35, 0.2), max_gap=gap)
        assert kept[0] and kept[-1]
        assert longest_gap(kept) <= gap
        assert kept.sum() >= n_keep
        if (n_keep - 1) * (gap + 1) >= H:  # clearly feasible -> exact budget
            assert kept.sum() == n_keep


@pytest.mark.parametrize("strategy", ["fixed", "shifted", "guided"])
@pytest.mark.parametrize("k,gap", [(8, 25), (16, 25), (16, 12)])
def test_select_rows_gap(strategy, k, gap):
    H, W = 200, 30
    gen = np.random.default_rng(2)
    for t in range(1, 5):
        rows = select_rows(t, H, k, strategy, gen.random((H, W)), gen.random((H, W)), gen.integers(0, 5, H),
                           backbone=0.5, max_gap=gap)
        assert longest_gap(rows) <= gap
        assert rows.sum() >= round(H / k)
