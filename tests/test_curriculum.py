"""Gap-preserving tile upgrade (restart curriculum) and lambda-return semantics."""

import numpy as np

from g2048.agents.ntuple import NTupleNet, upgrade_board
from g2048.env import bitboard as bb


def exps(b):
    return [(int(b) >> (4 * i)) & 0xF for i in range(16)]


def shift_above(b, g, k):
    out = 0
    for i, e in enumerate(exps(b)):
        out |= ((e + k) if e > g else e) << (4 * i)
    return np.uint64(out)


def largest_gap(b):
    present = set(exps(b))
    m = max(present)
    for e in range(m - 1, 0, -1):
        if e not in present:
            return e
    return -1


def test_upgrade_examples():
    b = bb.board_from_grid([[2, 4, 8, 16], [32, 64, 128, 256], [1024, 2048, 0, 0], [0, 0, 0, 0]])
    up = upgrade_board(b, 1)
    assert sorted(v for v in bb.board_to_grid(up).ravel() if v) == [2, 4, 8, 16, 32, 64, 128, 256, 2048, 4096]
    full = bb.board_from_grid([[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 0, 0], [0, 0, 0, 0]])
    assert upgrade_board(full, 2) == full  # no gap -> unchanged
    capped = bb.board_from_grid([[32768, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    assert upgrade_board(capped, 1) == capped  # no headroom


def test_upgrade_commutes_with_moves():
    """Tiles above the gap never interact with tiles below it, so upgrading commutes with moves."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(3000):
        e = rng.integers(0, 12, size=16)
        e[rng.random(16) < 0.3] = 0
        b = np.uint64(sum(int(x) << (4 * i) for i, x in enumerate(e)))
        g = largest_gap(b) if any(e) else -1
        if g < 1:
            continue
        k = int(rng.integers(1, 3))
        if max(exps(b)) + k > 15:
            continue
        up = np.uint64(upgrade_board(b, k))
        assert up == shift_above(b, g, k)
        for a in range(4):
            o, _ = bb.move(b, a)
            ou, _ = bb.move(up, a)
            assert (o != b) == (ou != up)
            assert ou == shift_above(np.uint64(o), g, k)
        checked += 1
    assert checked > 500


def test_lambda_zero_matches_td0_and_curriculum_runs():
    bb.seed_numba(1)
    a = NTupleNet()
    sa = a.train(200, 0.1, 0, False, 0.0)
    bb.seed_numba(1)
    b = NTupleNet()
    sb = b.train(200, 0.1, 0, False, 0.0, 0.0, 0, 11, 0.0)
    assert np.allclose(a.w, b.w) and np.allclose(sa[0], sb[0])
    c = NTupleNet(pool_size=1000)
    out = c.train(300, 0.1, 0, False, 0.5, 0.5, 2, 6, 0.5)  # low pool threshold so restarts happen
    assert out[3].any() and c.pool_state[0] > 0
