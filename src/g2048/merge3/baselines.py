"""Non-learning merge3 reference agents: random, greedy, heuristic 2-ply expectimax.

greedy     max immediate slide reward, ties broken by most empty cells (then random).
expectimax one move, the exact chance node of the known hint (line x bonus value), a second move, then a
           hand-made heuristic: 4 * empties + mergeable adjacent pairs - 0.5 * non-monotonicity
           (per line, the smaller of the increasing / decreasing code differences), plus the score of the
           position, as in the 2048 heuristic search family.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import engine as E

POLICIES = {"random": 0, "greedy": 1, "expectimax2": 2}


@njit(cache=True)
def _code(b, i):
    return np.int64((b >> np.uint64(4 * i)) & E.NIB)


@njit(cache=True)
def heuristic(b):
    emp = 0
    pairs = 0
    mono = 0.0
    for r in range(4):
        inc = 0.0
        dec = 0.0
        for c in range(4):
            x = _code(b, 4 * r + c)
            if x == 0:
                emp += 1
            if c < 3:
                y = _code(b, 4 * r + c + 1)
                if x > 0 and y > 0 and ((x + y == 3 and x != y) or (x == y and x >= 3)):
                    pairs += 1
                if x > y:
                    dec += x - y
                else:
                    inc += y - x
        mono += min(inc, dec)
    for c in range(4):
        inc = 0.0
        dec = 0.0
        for r in range(3):
            x = _code(b, 4 * r + c)
            y = _code(b, 4 * (r + 1) + c)
            if x > 0 and y > 0 and ((x + y == 3 and x != y) or (x == y and x >= 3)):
                pairs += 1
            if x > y:
                dec += x - y
            else:
                inc += y - x
        mono += min(inc, dec)
    return 4.0 * emp + pairs - 0.5 * mono + E.board_score(b) * 1e-3


@njit(cache=True)
def _after_value(after, a, mask, h):
    """Expected best second-move heuristic over the chance node of the known hint."""
    m = E.popcount4(mask)
    lo, hi = 4, 0
    if h == E.BONUS:
        lo, hi = E.bonus_range(after)
        if hi < lo:
            hi = lo
    nv = 1 if h < 3 else hi - lo + 1
    tot = 0.0
    for k in range(m):
        cell = np.uint64(4 * E.trailing_cell(a, E.nth_line(mask, k)))
        for iv in range(nv):
            code = h + 1 if h < 3 else lo + iv
            s1 = after | (np.uint64(code) << cell)
            best = -1e9  # dead after this insertion
            for a2 in range(4):
                o2, _, m2 = E.move(s1, a2)
                if m2 != 0:
                    v = heuristic(o2)
                    if v > best:
                        best = v
            tot += best / (m * nv)
    return tot


@njit(cache=True)
def act(s, h, policy):
    if policy == 0:
        legal = np.zeros(4, dtype=np.int64)
        n = 0
        for a in range(4):
            _, _, m = E.move(s, a)
            if m != 0:
                legal[n] = a
                n += 1
        return -1 if n == 0 else legal[np.random.randint(n)]
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r, m = E.move(s, a)
        if m == 0:
            continue
        if policy == 1:
            v = r * 100.0 + E.count_empty(o) + np.random.random() * 1e-3
        else:
            v = _after_value(o, a, m, h)
        if best_a < 0 or v > best:
            best = v
            best_a = a
    return best_a


@njit(cache=True, parallel=True)
def play(n, seed0, policy):
    scores = np.zeros(n)
    maxc = np.zeros(n, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    for g in prange(n):
        np.random.seed(seed0 + g)
        deck = np.zeros(3, dtype=np.int64)
        s, h = E.initial_state(deck)
        t = 0
        while True:
            a = act(s, h, policy)
            if a < 0:
                break
            after, _, mask = E.move(s, a)
            s, _, _, h, _ = E.chance(after, a, mask, h, deck)
            t += 1
        scores[g] = E.board_score(s)
        maxc[g] = E.max_code(s)
        lengths[g] = t
    return scores, maxc, lengths
