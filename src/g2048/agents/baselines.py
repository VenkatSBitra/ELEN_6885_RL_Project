"""Non-learning reference agents: random, greedy, and heuristic expectimax.

The heuristic follows the well-known hand-tuned evaluation of nneonneo's 2048-AI
(empty cells, merges, monotonicity, tile-sum penalty), computed per row/column via tables.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..env import bitboard as bb

# ------------------------------------------------------------------ simple policies


def random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)

    def act(boards, legal):
        u = rng.random(legal.shape) * legal
        return u.argmax(1)

    return act


def greedy_policy(seed: int = 0):
    """Maximise immediate merge reward; random tie-break among legal moves."""
    rng = np.random.default_rng(seed)

    def act(boards, legal):
        _, R, L = bb.all_moves_batch(boards)
        score = np.where(L, R + rng.random(R.shape) * 1e-3, -np.inf)
        return score.argmax(1)

    return act


# ------------------------------------------------------------------ heuristic expectimax
LOST_PENALTY = 200000.0
MONO_POWER = 4.0
MONO_WEIGHT = 47.0
SUM_POWER = 3.5
SUM_WEIGHT = 11.0
MERGES_WEIGHT = 700.0
EMPTY_WEIGHT = 270.0


@njit(cache=True)
def _build_heur_table():
    tab = np.zeros(65536, dtype=np.float64)
    line = np.zeros(4, dtype=np.int64)
    for row in range(65536):
        for c in range(4):
            line[c] = (row >> (4 * c)) & 0xF
        s = 0.0
        empty = 0
        merges = 0
        prev = 0
        counter = 0
        for i in range(4):
            rank = line[i]
            s += rank**SUM_POWER
            if rank == 0:
                empty += 1
            else:
                if prev == rank:
                    counter += 1
                elif counter > 0:
                    merges += 1 + counter
                    counter = 0
                prev = rank
        if counter > 0:
            merges += 1 + counter
        mono_l = 0.0
        mono_r = 0.0
        for i in range(1, 4):
            if line[i - 1] > line[i]:
                mono_l += line[i - 1] ** MONO_POWER - line[i] ** MONO_POWER
            else:
                mono_r += line[i] ** MONO_POWER - line[i - 1] ** MONO_POWER
        tab[row] = (
            LOST_PENALTY
            + EMPTY_WEIGHT * empty
            + MERGES_WEIGHT * merges
            - MONO_WEIGHT * min(mono_l, mono_r)
            - SUM_WEIGHT * s
        )
    return tab


HEUR = _build_heur_table()


@njit(cache=True)
def heuristic(b):
    t = bb.transpose(b)
    v = 0.0
    for r in range(4):
        sh = np.uint64(16 * r)
        v += HEUR[(b >> sh) & np.uint64(0xFFFF)] + HEUR[(t >> sh) & np.uint64(0xFFFF)]
    return v


@njit(cache=False)  # mutually recursive: numba's disk cache segfaults on reload
def _chance(b, cprob, depth, max_depth):
    if depth >= max_depth or cprob < 1e-4:
        return heuristic(b)
    e = bb.count_empty(b)
    if e == 0:
        return heuristic(b)
    if bb.DET_CELL:  # single hashed cell: only the tile value is random
        sh = np.uint64(4 * bb.hash_cell(b))
        return (bb.P_TWO * _max(b | (np.uint64(1) << sh), cprob * bb.P_TWO, depth, max_depth)
                + bb.P_FOUR * _max(b | (np.uint64(2) << sh), cprob * bb.P_FOUR, depth, max_depth))
    cprob = cprob / e
    total = 0.0
    for i in range(16):
        sh = np.uint64(4 * i)
        if ((b >> sh) & np.uint64(0xF)) == 0:
            total += bb.P_TWO * _max(b | (np.uint64(1) << sh), cprob * bb.P_TWO, depth, max_depth)
            total += bb.P_FOUR * _max(b | (np.uint64(2) << sh), cprob * bb.P_FOUR, depth, max_depth)
    return total / e


@njit(cache=False)  # mutually recursive: numba's disk cache segfaults on reload
def _max(b, cprob, depth, max_depth):
    best = 0.0  # terminal positions score 0 (worse than any live heuristic value)
    for a in range(4):
        o, _ = bb.move(b, a)
        if o != b:
            v = _chance(o, cprob, depth + 1, max_depth)
            if v > best:
                best = v
    return best


@njit(cache=False, parallel=True)
def _expectimax_batch(boards, legal, max_depth):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        b = boards[n]
        best = -1.0
        best_a = 0
        for a in range(4):
            if not legal[n, a]:
                continue
            o, _ = bb.move(b, a)
            v = _chance(o, 1.0, 1, max_depth)
            if v > best:
                best = v
                best_a = a
        out[n] = best_a
    return out


def expectimax_policy(depth: int = 2):
    """depth = number of chance layers expanded below the root move."""
    def act(boards, legal):
        return _expectimax_batch(boards, legal, depth + 1)

    return act
