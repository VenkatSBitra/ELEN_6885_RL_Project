"""Hint-indexed n-tuple afterstate TD for merge3, with sampled or chance-exact targets.

Afterstate = (slid board, hint class h). V_h(board) is an n-tuple network (same patterns / D4 isomorphisms
/ NLMS updates as the 2048 learner, g2048.agents.ntuple), one weight set per hint class: W[h] with
W of shape (4, P, 16^L). The chance step from an afterstate has three channels:
    position  -- which moved line receives the new tile (uniform over <= 4 lines)
    value     -- the inserted value (fixed by the hint, except bonus tiles: uniform over 6 .. max/8)
    next hint -- drawn from the actual remaining deck (plus the bonus probability)
Target modes (``cet`` config key): none (sampled successor), exact (all three channels), val (expectation
over value + next hint at the realised position), pos (expectation over the position with the realised
value and next hint). val / pos isolate which noise channel chance-exact targets help with.

Numba functions that call into g2048.agents.ntuple are compiled with cache=False: numba's on-disk cache
does not track edits to other modules (see the project notes), so cached callers could go stale.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..agents import ntuple as NT
from . import engine as E

MODES = {"none": 0, "exact": 1, "val": 2, "pos": 3}


@njit(cache=False)
def V(W, iso, b, h):
    return NT.value(W[h], iso, b)


@njit(cache=False)
def g_value(W, iso, s, h):
    """max_a [r(s, a) + V_h(M(s, a))]; 0 at a terminal state."""
    best = 0.0
    found = False
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            v = r + NT.value(W[h], iso, o)
            if not found or v > best:
                best = v
                found = True
    return best


@njit(cache=False)
def best_action(W, iso, s, h):
    best = 0.0
    best_a = -1
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            v = r + NT.value(W[h], iso, o)
            if best_a < 0 or v > best:
                best = v
                best_a = a
    return best_a


@njit(cache=False)
def _hint_dist(s1, d0, d1, d2, out):
    """Next-hint distribution drawn on board s1 with remaining deck (d0, d1, d2) -> out[4]."""
    pb = E.P_BONUS if E.max_code(s1) >= E.BONUS_MIN_CODE else 0.0
    n = d0 + d1 + d2
    c0, c1, c2 = d0, d1, d2
    if n == 0:
        c0 = 4
        c1 = 4
        c2 = 4
        n = 12
    out[0] = (1.0 - pb) * c0 / n
    out[1] = (1.0 - pb) * c1 / n
    out[2] = (1.0 - pb) * c2 / n
    out[3] = pb


@njit(cache=False)
def chance_moments(W, iso, after, a, mask, h, d0, d1, d2, mode, j_real, code_real, h_real):
    """Mean of X = insert reward + g(s', h') over the chance channels selected by ``mode`` (1 exact,
    2 value+hint at the realised line, 3 line with realised value and hint), together with the total
    variance of X and the within-line (value-channel) variance E_j Var(X | j)."""
    m = E.popcount4(mask)
    lo, hi = 4, 0
    if h == E.BONUS:
        lo, hi = E.bonus_range(after)
        if hi < lo:
            hi = lo
    hd = np.zeros(4)
    mean = 0.0
    sq = 0.0
    within = 0.0
    for k in range(m):
        j = E.nth_line(mask, k)
        if mode == 2 and j != j_real:
            continue
        pj = 1.0 if mode == 2 else 1.0 / m
        cell = np.uint64(4 * E.trailing_cell(a, j))
        nv = 1 if h < 3 else hi - lo + 1
        mj = 0.0
        sqj = 0.0
        for iv in range(nv):
            code = h + 1 if h < 3 else lo + iv
            if mode == 3 and code != code_real:
                continue
            pv = 1.0 if (mode == 3 or h < 3) else 1.0 / nv
            s1 = after | (np.uint64(code) << cell)
            ins = E.TILE_SCORE[code]
            _hint_dist(s1, d0, d1, d2, hd)
            for h2 in range(4):
                if mode == 3:
                    if h2 != h_real:
                        continue
                    ph = 1.0
                else:
                    ph = hd[h2]
                    if ph <= 0.0:
                        continue
                x = ins + g_value(W, iso, s1, h2)
                mj += pv * ph * x
                sqj += pv * ph * x * x
        mean += pj * mj
        sq += pj * sqj
        within += pj * (sqj - mj * mj)
    return mean, sq - mean * mean, within


@njit(cache=False)
def pack(a, mask, h, d0, d1, d2, j, code, h2):
    return (a | (mask << 2) | (h << 6) | (d0 << 8) | (d1 << 12) | (d2 << 16) | (j << 20) | (code << 24)
            | (h2 << 28))


@njit(cache=False)
def unpack(x):
    return (x & 3, (x >> 2) & 15, (x >> 6) & 3, (x >> 8) & 15, (x >> 12) & 15, (x >> 16) & 15, (x >> 20) & 3,
            (x >> 24) & 15, (x >> 28) & 3)


@njit(cache=False)
def play_and_learn(W, tcE, tcA, iso, alpha, mode, tc, buf_after, buf_next, buf_info, buf_ins, deck):
    """One greedy episode, then backward-sweep TD updates of V_h(afterstate) toward the target of ``mode``.
    Returns (final score, max code, length, sum of squared TD errors, #updates)."""
    cap = buf_after.shape[0]
    s, h = E.initial_state(deck)
    T = 0
    while True:
        a = best_action(W, iso, s, h)
        if a < 0:
            break
        after, r, mask = E.move(s, a)
        d0, d1, d2 = deck[0], deck[1], deck[2]
        s2, j, code, h2, ins = E.chance(after, a, mask, h, deck)
        if T < cap:
            buf_after[T] = after
            buf_next[T] = s2
            buf_info[T] = pack(a, mask, h, d0, d1, d2, j, code, h2)
            buf_ins[T] = ins
        T += 1
        s = s2
        h = h2
    Tm = min(T, cap)
    sq = 0.0
    for t in range(Tm - 1, -1, -1):
        after = buf_after[t]
        a, mask, ht, d0, d1, d2, j, code, h2 = unpack(buf_info[t])
        if mode == 0:
            target = buf_ins[t] + g_value(W, iso, buf_next[t], h2)
        else:
            target, _, _ = chance_moments(W, iso, after, a, mask, ht, d0, d1, d2, mode, j, code, h2)
        delta = target - NT.value(W[ht], iso, after)
        if tc:
            NT.update_tc(W[ht], tcE[ht], tcA[ht], iso, after, alpha, delta)
        else:
            NT.update(W[ht], iso, after, alpha * delta)
        sq += delta * delta
    return E.board_score(s), E.max_code(s), T, sq, Tm


@njit(cache=False)
def train_block(W, tcE, tcA, iso, n_episodes, alpha, mode, tc, buf_after, buf_next, buf_info, buf_ins):
    scores = np.zeros(n_episodes)
    maxc = np.zeros(n_episodes, dtype=np.int64)
    lengths = np.zeros(n_episodes, dtype=np.int64)
    deck = np.zeros(3, dtype=np.int64)
    sq = 0.0
    nu = 0
    for ep in range(n_episodes):
        sc, mc, T, e2, u = play_and_learn(W, tcE, tcA, iso, alpha, mode, tc, buf_after, buf_next, buf_info,
                                          buf_ins, deck)
        scores[ep] = sc
        maxc[ep] = mc
        lengths[ep] = T
        sq += e2
        nu += u
    return scores, maxc, lengths, sq / max(nu, 1)


@njit(cache=False, parallel=True)
def play_greedy(W, iso, n, seed0):
    """n greedy games (parallel). Returns (final scores, max codes, lengths)."""
    scores = np.zeros(n)
    maxc = np.zeros(n, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    for g in prange(n):
        np.random.seed(seed0 + g)
        deck = np.zeros(3, dtype=np.int64)
        s, h = E.initial_state(deck)
        t = 0
        while True:
            a = best_action(W, iso, s, h)
            if a < 0:
                break
            after, r, mask = E.move(s, a)
            s, _, _, h, _ = E.chance(after, a, mask, h, deck)
            t += 1
        scores[g] = E.board_score(s)
        maxc[g] = E.max_code(s)
        lengths[g] = t
    return scores, maxc, lengths


@njit(cache=False, parallel=True)
def spawn_decomposition(W, iso, n_games, keep, seed0):
    """On afterstates of greedy games (each kept w.p. keep): mean squared sampled TD error, mean chance
    variance Var(X), and mean within-line (value + next-hint channel) variance E_j Var(X|j)."""
    td = np.zeros(n_games)
    var = np.zeros(n_games)
    within = np.zeros(n_games)
    cnt = np.zeros(n_games)
    for g in prange(n_games):
        np.random.seed(seed0 + g)
        deck = np.zeros(3, dtype=np.int64)
        s, h = E.initial_state(deck)
        while True:
            a = best_action(W, iso, s, h)
            if a < 0:
                break
            after, r, mask = E.move(s, a)
            d0, d1, d2 = deck[0], deck[1], deck[2]
            s2, j, code, h2, ins = E.chance(after, a, mask, h, deck)
            if np.random.random() < keep:
                _, v, wv = chance_moments(W, iso, after, a, mask, h, d0, d1, d2, 1, j, code, h2)
                d = ins + g_value(W, iso, s2, h2) - NT.value(W[h], iso, after)
                td[g] += d * d
                var[g] += v
                within[g] += wv
                cnt[g] += 1
            s = s2
            h = h2
    n = max(cnt.sum(), 1.0)
    return td.sum() / n, var.sum() / n, within.sum() / n


class Merge3Net:
    """Hint-indexed n-tuple value function for merge3 afterstates."""

    def __init__(self, patterns=NT.PATTERNS_4x6, tc: bool = False, cap: int = 400_000):
        assert patterns.shape != (4, 6) or np.array_equal(patterns, NT.PATTERNS_4x6)
        self.patterns = np.asarray(patterns)
        self.iso = NT.build_isomorphisms(self.patterns)
        P, L = self.patterns.shape
        self.W = np.zeros((4, P, 16 ** L), dtype=np.float32)
        self.tc = bool(tc)
        shape = self.W.shape if self.tc else (4, 1, 1)
        self.tcE = np.zeros(shape, dtype=np.float32)
        self.tcA = np.zeros(shape, dtype=np.float32)
        self._after = np.zeros(cap, dtype=np.uint64)
        self._next = np.zeros(cap, dtype=np.uint64)
        self._info = np.zeros(cap, dtype=np.int64)
        self._ins = np.zeros(cap, dtype=np.float64)

    def train(self, n_episodes: int, alpha: float, mode: int):
        return train_block(self.W, self.tcE, self.tcA, self.iso, n_episodes, alpha, mode, self.tc,
                           self._after, self._next, self._info, self._ins)

    def play(self, n: int, seed: int):
        return play_greedy(self.W, self.iso, n, seed)

    def save(self, path):
        np.savez_compressed(path, W=self.W, patterns=self.patterns)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(d["patterns"])
        net.W[:] = d["W"]
        return net
