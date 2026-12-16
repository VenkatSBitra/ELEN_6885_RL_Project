"""Spawn-ratio variants, recovery restarts, chance steering and TC updates."""

import os
import subprocess
import sys

import numpy as np

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb


def _multiset(b):
    return sorted(bb.get_cell(np.uint64(b), i) for i in range(16))


def _late_board(seed=0):
    bb.seed_numba(seed)
    net = NT.NTupleNet()
    net.train(300, 0.1, 0)
    # a mid-game board from greedy play
    s = bb.initial_board()
    for _ in range(150):
        a = NT.best_action(net.w, net.iso, s)
        if a < 0:
            break
        s = np.uint64(bb.spawn(np.uint64(bb.move(s, a)[0])))
    return net, np.uint64(s)


def test_swap_cells_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        b = np.uint64(rng.integers(0, 2**63))
        i, j = rng.integers(0, 16, size=2)
        s = np.uint64(NT.swap_cells(b, i, j))
        assert bb.get_cell(s, i) == bb.get_cell(b, j) and bb.get_cell(s, j) == bb.get_cell(b, i)
        assert NT.swap_cells(s, i, j) == b
        assert _multiset(s) == _multiset(b)


def test_perturb_modes():
    net, b = _late_board()
    bb.seed_numba(1)
    for k in (1, 4):
        s = np.uint64(NT.perturb_start(net.w, net.iso, b, 1, k))  # swaps keep the tile multiset
        assert _multiset(s) == _multiset(b)
    s = np.uint64(NT.perturb_start(net.w, net.iso, b, 2, 0))  # broken corner: max tile moved, same multiset
    assert _multiset(s) == _multiset(b) and s != b
    for mode in (3, 4):  # mistakes are real game continuations: tile sum grows by spawns only
        s = np.uint64(NT.perturb_start(net.w, net.iso, b, mode, 3))
        tot = lambda x: sum((1 << bb.get_cell(np.uint64(x), i)) if bb.get_cell(np.uint64(x), i) else 0 for i in range(16))
        assert tot(b) + 6 <= tot(s) <= tot(b) + 12 or bb.is_terminal(s)
    assert NT.perturb_start(net.w, net.iso, b, 0, 0) == b  # archive restart


def test_worst_spawn_is_argmin():
    net, b = _late_board(2)
    a = NT.best_action(net.w, net.iso, b)
    after = np.uint64(bb.move(b, a)[0])
    ch = np.zeros(30, np.uint64)
    pr = np.zeros(30)
    n = bb.chance_children(after, ch, pr)
    vals = [NT.g_value(net.w, net.iso, ch[j]) for j in range(n)]
    assert NT.worst_spawn(net.w, net.iso, after) == ch[int(np.argmin(vals))]


def test_tc_update_first_step_equals_plain():
    net, b = _late_board(3)
    w1 = net.w.copy()
    w2 = net.w.copy()
    E = np.zeros_like(w1)
    A = np.zeros_like(w1)
    NT.update(w1, net.iso, b, 0.5 * 10.0)
    NT.update_tc(w2, E, A, net.iso, b, 0.5, 10.0)
    assert np.allclose(w1, w2)  # beta = 1 before any error was accumulated
    NT.update_tc(w2, E, A, net.iso, b, 0.5, -10.0)  # errors of opposite sign accumulate ...
    v0 = NT.value(w2, net.iso, b)
    NT.update_tc(w2, E, A, net.iso, b, 0.5, 10.0)  # ... so the next step is (almost) switched off
    assert abs(NT.value(w2, net.iso, b) - v0) < 0.1 * 0.5 * 10.0


def test_train_with_new_options_runs():
    bb.seed_numba(4)
    net = NT.NTupleNet(pool_size=1000, tc=True)
    out = net.train(200, 0.5, 2, False, 0.0, 0.5, 2, 6, 0.5, 1, 0.1)  # swap restarts + steering + TC
    assert np.isfinite(out[4]) and out[3].any()


def _run_with_p4(p4, code):
    env = dict(os.environ, G2048_P4=str(p4))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout


def test_spawn_ratio_variant():
    code = (
        "import numpy as np\n"
        "from g2048.env import bitboard as bb\n"
        "bb.seed_numba(0)\n"
        "c = np.zeros(30, np.uint64); p = np.zeros(30)\n"
        "k = bb.chance_children(np.uint64(1), c, p)\n"
        "tiles = [bb.max_exponent(np.uint64(bb.spawn(np.uint64(0)))) for _ in range(4000)]\n"
        "print(bb.P_FOUR, round(p[:k].sum(), 9), round(p[1] * 15, 9), np.mean(np.array(tiles) == 2))\n"
    )
    for p4 in (0.0, 0.5, 1.0):
        P, tot, p4_cell, frac4 = map(float, _run_with_p4(p4, code).split())
        assert P == p4 and tot == 1.0 and abs(p4_cell - p4) < 1e-9
        assert abs(frac4 - p4) < 0.04


def test_fast_4x6_path_matches_generic():
    net, _ = _late_board(5)
    rng = np.random.default_rng(5)
    boards = [np.uint64(rng.integers(0, 2**63)) for _ in range(300)]
    for b in boards:
        assert abs(NT.value(net.w, net.iso, b) - NT.value_generic(net.w, net.iso, b)) < 1e-3
    w1 = net.w.copy()
    w2 = net.w.copy()
    for b in boards[:50]:
        NT.update(w1, net.iso, b, 3.0)
        NT.update_generic(w2, net.iso, b, 3.0)
    assert np.allclose(w1, w2, atol=1e-4)


def test_fast_8x6_path_matches_generic():
    """8x6 fast feature indices == generic iso gathers (value, plain update, TC update)."""
    rng = np.random.default_rng(8)
    net = NT.NTupleNet(NT.PATTERNS_8x6)
    net.w[:] = rng.normal(0, 1, net.w.shape).astype(np.float32)
    boards = [np.uint64(int(rng.integers(0, 2**63)) | (int(rng.integers(0, 2)) << 63)) for _ in range(300)]
    for b in boards:
        assert abs(NT.value(net.w, net.iso, b) - NT.value_generic(net.w, net.iso, b)) < 1e-2
    w1, w2 = net.w.copy(), net.w.copy()
    for b in boards[:50]:
        NT.update(w1, net.iso, b, 3.0)
        NT.update_generic(w2, net.iso, b, 3.0)
    assert np.allclose(w1, w2, atol=1e-4)
    # TC: reference in the fast path's visiting order (symmetry outer, pattern inner) with generic indices
    iso = net.iso
    wf, Ef, Af = net.w.copy(), np.zeros_like(net.w), np.zeros_like(net.w)
    wr, Er, Ar = net.w.copy(), np.zeros_like(net.w), np.zeros_like(net.w)
    order = [0, 1, 2, 3, 4, 5, 6, 7]
    # map fast-path image s to the generic symmetry index: compare feature sets per image
    for b in boards[:20]:
        for delta in (5.0, -2.0):
            NT.update_tc_abs(wf, Ef, Af, iso, b, 0.7, delta)
            step = delta / 64.0
            idx = [[sum(((int(b) >> (4 * int(iso[p, s, k]))) & 0xF) << (4 * k) for k in range(6)) for p in range(8)]
                   for s in order]
            for s in range(8):
                for p in range(8):
                    i = idx[s][p]
                    beta = 1.0 if Ar[p, i] <= 0 else abs(Er[p, i]) / Ar[p, i]
                    wr[p, i] += 0.7 * beta * step
                    Er[p, i] += step
                    Ar[p, i] += abs(step)
    assert np.allclose(Ef, Er, atol=1e-5) and np.allclose(Af, Ar, atol=1e-5)
    assert np.allclose(wf, wr, atol=1e-3)
