"""merge3 engine vs. a slow pure-Python reference, deck/hint statistics, and learner sanity checks."""

import math

import numpy as np
import pytest

from g2048.merge3 import engine as E
from g2048.merge3 import ntuple3 as M


# ------------------------------------------------------------------ slow reference (tile values, lists)
def ref_slide(line):
    """Slide toward index 0 by one step; returns (new line, moved)."""
    line = list(line)
    for i in range(1, 4):
        t = line[i]
        if t == 0:
            continue
        a = line[i - 1]
        if a == 0:
            new = t
        elif {a, t} == {1, 2}:
            new = 3
        elif a == t and a >= 3 and a < 12288:
            new = 2 * a
        else:
            continue
        line[i - 1] = new
        line[i:] = line[i + 1:] + [0]
        return line, True
    return line, False


def ref_score(rows):
    return sum(3 ** (int(math.log2(v // 3)) + 1) for r in rows for v in r if v >= 3)


def _lines(a):
    """Cell coordinates of each line, ordered from the wall outward."""
    if a == 3:
        return [[(r, c) for c in range(4)] for r in range(4)]
    if a == 1:
        return [[(r, c) for c in range(3, -1, -1)] for r in range(4)]
    if a == 0:
        return [[(r, c) for r in range(4)] for c in range(4)]
    return [[(r, c) for r in range(3, -1, -1)] for c in range(4)]


def ref_move(rows, a):
    """Returns (new rows, score delta, moved mask, trailing cells of moved lines)."""
    out = [list(r) for r in rows]
    mask = 0
    trail = []
    for j, cells in enumerate(_lines(a)):
        new, mv = ref_slide([rows[r][c] for r, c in cells])
        for (r, c), v in zip(cells, new):
            out[r][c] = v
        if mv:
            mask |= 1 << j
            trail.append(4 * cells[3][0] + cells[3][1])
    return out, ref_score(out) - ref_score(rows), mask, trail


def random_board(rng):
    codes = rng.integers(0, 15, 16)
    codes[rng.random(16) < 0.3] = 0
    return np.uint64(sum(int(c) << (4 * i) for i, c in enumerate(codes)))


# ------------------------------------------------------------------ tests
def test_tables_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(50_000):
        b = random_board(rng)
        rows = E.decode(b)
        for a in range(4):
            o, r, m = E.move(b, a)
            ro, rr, rm, trail = ref_move(rows, a)
            assert E.decode(o) == ro
            assert m == rm
            assert r == pytest.approx(rr)
            for j in range(4):
                if (m >> j) & 1:
                    c = E.trailing_cell(a, j)
                    assert (int(o) >> (4 * c)) & 0xF == 0           # entry cell is free
            assert sorted(E.trailing_cell(a, j) for j in range(4) if (m >> j) & 1) == sorted(trail)
        assert E.is_terminal(b) == all(ref_move(rows, a)[2] == 0 for a in range(4))


def test_examples():
    b = E.encode([[1, 2, 0, 3], [3, 3, 6, 6], [0, 0, 0, 2], [12, 0, 1, 1]])
    o, r, m = E.move(b, 3)  # left
    assert E.decode(o) == [[3, 0, 3, 0], [6, 6, 6, 0], [0, 0, 2, 0], [12, 1, 1, 0]] and m == 0b1111 and r == 6
    o, r, m = E.move(b, 1)  # right: 1+1 never merges, 12288 never merges
    assert E.decode(o)[3] == [0, 12, 1, 1] and r == 9
    full = E.encode([[12288, 12288, 1, 1]] + [[3, 6, 3, 6]] * 3)
    assert E.move(full, 3)[2] & 1 == 0


def test_score_accounting_and_episode_invariants():
    """sum of slide rewards + insert rewards = final score - initial score; inserted tiles land on moved lines."""
    E.seed_numba(5)
    deck = np.zeros(3, dtype=np.int64)
    for _ in range(200):
        s, h = E.initial_state(deck)
        assert 16 - E.count_empty(s) == 9 and E.max_code(s) <= 3 and deck.sum() == 2
        s0 = E.board_score(s)
        tot = 0.0
        rng = np.random.default_rng(int(s) % 1000)
        while not E.is_terminal(s):
            legal = [a for a in range(4) if E.move(s, a)[2] != 0]
            a = legal[rng.integers(len(legal))]
            after, r, mask = E.move(s, a)
            s2, j, code, h2, ins = E.chance(after, a, mask, h, deck)
            assert (mask >> j) & 1 and int(s2) ^ int(after) == code << (4 * E.trailing_cell(a, j))
            assert code == h + 1 if h < 3 else 4 <= code <= E.max_code(after) - 3
            tot += r + ins
            s, h = s2, h2
        assert tot == pytest.approx(E.board_score(s) - s0)


def test_deck_and_bonus_statistics():
    E.seed_numba(1)
    deck = np.array([4, 4, 4], dtype=np.int64)
    low = E.encode([[24, 0, 0, 0]] + [[0] * 4] * 3)  # max 24 < 48: no bonus
    draws = [E.draw_hint(low, deck) for _ in range(12 * 5000)]
    blocks = np.array(draws).reshape(-1, 12)
    assert all(sorted(bk) == [0] * 4 + [1] * 4 + [2] * 4 for bk in blocks[1:])  # each refill is a full deck
    high = E.encode([[192, 0, 0, 0]] + [[0] * 4] * 3)  # max 192: bonus 6/12/24 w.p. 1/21
    draws = np.array([E.draw_hint(high, deck) for _ in range(210_000)])
    assert abs((draws == 3).mean() - 1 / 21) < 0.003
    after = high
    codes = np.array([E.insert_code(after, 3) for _ in range(30_000)])
    assert set(codes) == {4, 5, 6} and np.allclose(np.bincount(codes)[4:] / 30_000, 1 / 3, atol=0.015)


def test_chance_moments_exact_matches_monte_carlo():
    """The exact chance expectation equals the Monte-Carlo mean of sampled targets (CET unbiasedness)."""
    E.seed_numba(2)
    net = M.Merge3Net()
    net.train(300, 0.1, 0)
    rng = np.random.default_rng(0)
    deck = np.zeros(3, dtype=np.int64)
    checked = 0
    for _ in range(40):
        s, h = E.initial_state(deck)
        for _ in range(int(rng.integers(5, 40))):
            a = M.best_action(net.W, net.iso, s, h)
            if a < 0:
                break
            after, _, mask = E.move(s, a)
            s, _, _, h, _ = E.chance(after, a, mask, h, deck)
        a = M.best_action(net.W, net.iso, s, h)
        if a < 0:
            continue
        after, _, mask = E.move(s, a)
        d = deck.copy()
        mean, var, within = M.chance_moments(net.W, net.iso, after, a, mask, h, d[0], d[1], d[2], 1, 0, 0, 0)
        xs = []
        for _ in range(4000):
            dd = d.copy()
            s2, _, _, h2, ins = E.chance(after, a, mask, h, dd)
            xs.append(ins + M.g_value(net.W, net.iso, s2, h2))
        xs = np.array(xs)
        assert abs(xs.mean() - mean) < 4 * xs.std() / np.sqrt(len(xs)) + 1e-6
        assert var == pytest.approx(xs.var(), rel=0.15, abs=1e-3)
        assert -1e-6 <= within <= var + 1e-6
        checked += 1
    assert checked >= 20


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_learning_improves_over_random(mode):
    E.seed_numba(3)
    net = M.Merge3Net(tc=(mode == 1))
    net.train(3000, 1.0 if mode == 1 else 0.1, mode)
    s, _, _ = net.play(300, 7)
    assert np.isfinite(net.W).all() and s.mean() > 2 * 289  # random policy averages ~289


def test_save_load(tmp_path):
    E.seed_numba(4)
    net = M.Merge3Net()
    net.train(50, 0.1, 0)
    net.save(tmp_path / "w.npz")
    net2 = M.Merge3Net.load(tmp_path / "w.npz")
    b = E.encode([[3, 6, 0, 1]] + [[0] * 4] * 3)
    for h in range(4):
        assert M.V(net2.W, net2.iso, b, h) == M.V(net.W, net.iso, b, h)
