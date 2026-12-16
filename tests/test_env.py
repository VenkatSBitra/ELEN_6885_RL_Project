"""Correctness of the bitboard engine against a slow, independent reference implementation."""

import numpy as np
import pytest

from g2048.env import bitboard as bb
from g2048.env import symmetry as sym


# ---------------------------------------------------------------- reference implementation
def ref_slide_row_left(row):
    """row: list of 4 exponents. Classic 2048 rule: each tile merges at most once per move."""
    tiles = [t for t in row if t != 0]
    out, reward, skip = [], 0, False
    for i, t in enumerate(tiles):
        if skip:
            skip = False
            continue
        if i + 1 < len(tiles) and tiles[i + 1] == t and t != 15:
            out.append(t + 1)
            reward += 2 ** (t + 1)
            skip = True
        else:
            out.append(t)
    out += [0] * (4 - len(out))
    return out, reward


def ref_move(grid, a):
    """grid: 4x4 np array of exponents. a: 0 up, 1 right, 2 down, 3 left."""
    g = np.array(grid)
    # rotate so that the requested direction becomes "left"
    k = {3: 0, 0: 1, 1: 2, 2: 3}[a]  # number of counter-clockwise rotations
    g = np.rot90(g, k)
    total = 0
    new = np.zeros_like(g)
    for r in range(4):
        row, rew = ref_slide_row_left(list(g[r]))
        new[r] = row
        total += rew
    return np.rot90(new, -k), total


def grid_of(b):
    return np.array([[(int(b) >> (4 * (4 * r + c))) & 0xF for c in range(4)] for r in range(4)])


def board_of(g):
    v = 0
    for r in range(4):
        for c in range(4):
            v |= int(g[r][c]) << (4 * (4 * r + c))
    return np.uint64(v)


def random_boards(n, rng, max_exp=12, p_empty=0.35):
    out = []
    for _ in range(n):
        g = rng.integers(1, max_exp + 1, size=(4, 4))
        g[rng.random((4, 4)) < p_empty] = 0
        # sprinkle equal neighbours to exercise merges
        if rng.random() < 0.5:
            r, c = rng.integers(0, 4), rng.integers(0, 3)
            g[r, c + 1] = g[r, c]
        out.append(board_of(g))
    return np.array(out, dtype=np.uint64)


# ---------------------------------------------------------------- tests
def test_row_examples():
    cases = [
        ([1, 1, 1, 1], [2, 2, 0, 0], 8),
        ([1, 1, 2, 0], [2, 2, 0, 0], 4),
        ([0, 1, 0, 1], [2, 0, 0, 0], 4),
        ([2, 1, 1, 0], [2, 2, 0, 0], 4),
        ([3, 0, 0, 3], [4, 0, 0, 0], 16),
        ([1, 2, 3, 4], [1, 2, 3, 4], 0),
        ([15, 15, 0, 0], [15, 15, 0, 0], 0),  # 32768s do not merge (cap)
    ]
    for row, expect, rew in cases:
        v = sum(e << (4 * i) for i, e in enumerate(row))
        out = int(bb.ROW_LEFT[v])
        got = [(out >> (4 * i)) & 0xF for i in range(4)]
        assert got == expect, (row, got, expect)
        assert bb.REW_LEFT[v] == rew


def test_transpose_involution():
    rng = np.random.default_rng(0)
    for b in random_boards(2000, rng):
        t = np.uint64(bb.transpose(b))
        assert bb.transpose(t) == b
        assert (grid_of(t) == grid_of(b).T).all()


@pytest.mark.parametrize("a", [0, 1, 2, 3])
def test_moves_match_reference(a):
    rng = np.random.default_rng(1 + a)
    boards = random_boards(20000, rng)
    for b in boards:
        after, rew = bb.move(b, a)
        g_ref, rew_ref = ref_move(grid_of(b), a)
        assert (grid_of(after) == g_ref).all(), (grid_of(b), a)
        assert rew == rew_ref


def test_legal_and_terminal():
    rng = np.random.default_rng(7)
    boards = random_boards(5000, rng, p_empty=0.05)
    for b in boards:
        m = bb.legal_mask(b)
        for a in range(4):
            g_ref, _ = ref_move(grid_of(b), a)
            assert m[a] == (not (g_ref == grid_of(b)).all())
        assert bb.is_terminal(b) == (not m.any())
    # a known terminal board
    dead = bb.board_from_grid([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert bb.is_terminal(dead)


def test_batch_helpers_agree():
    rng = np.random.default_rng(3)
    boards = random_boards(500, rng)
    A, R, L = bb.all_moves_batch(boards)
    for i, b in enumerate(boards):
        for a in range(4):
            o, r = bb.move(b, a)
            assert A[i, a] == o and R[i, a] == r and L[i, a] == (o != b)
    assert (bb.legal_mask_batch(boards) == L).all()


def test_chance_children_probabilities():
    rng = np.random.default_rng(4)
    boards = random_boards(2000, rng)
    ch, pr, n = bb.chance_children_batch(boards)
    for i, b in enumerate(boards):
        e = bb.count_empty(b)
        assert n[i] == 2 * e
        if e:
            assert abs(pr[i, : n[i]].sum() - 1.0) < 1e-5
            # each child differs from parent in exactly one previously empty cell
            for j in range(n[i]):
                diff = grid_of(ch[i, j]) - grid_of(b)
                assert (diff != 0).sum() == 1
                assert diff.max() in (1, 2)


def test_spawn_distribution_matches_enumeration():
    bb.seed_numba(123)
    b = bb.board_from_grid([[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 8]])
    ch = np.zeros(30, dtype=np.uint64)
    pr = np.zeros(30)
    n = bb.chance_children(b, ch, pr)
    idx = {int(c): j for j, c in enumerate(ch[:n])}
    counts = np.zeros(n)
    T = 200000
    for _ in range(T):
        counts[idx[int(bb.spawn(b))]] += 1
    emp = counts / T
    assert np.abs(emp - pr[:n]).max() < 0.004


@pytest.mark.parametrize("t", range(8))
def test_symmetry_equivariance(t):
    rng = np.random.default_rng(10 + t)
    boards = random_boards(3000, rng)
    d = sym.DEST[t]
    for b in boards:
        tb = np.uint64(sym.transform_board(b, d))
        for a in range(4):
            o, r = bb.move(b, a)
            o2, r2 = bb.move(tb, int(sym.ACT[t, a]))
            assert o2 == sym.transform_board(np.uint64(o), d)
            assert r2 == r
    assert sorted(sym.ACT[t]) == [0, 1, 2, 3]
    assert (sym.SRC[t][sym.DEST[t]] == np.arange(16)).all()
