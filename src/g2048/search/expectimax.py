"""Test-time search on top of learned value functions.

Ply convention (Guei 2022): 1-ply = greedy w.r.t. the learner's own action values (no chance
expansion); k-ply expands k-1 chance layers.

* ``lookahead_policy(g_fn, gamma)`` -- generic 2-ply search for ANY learner:
      a* = argmax_a  R(s,a) + gamma * E_{c ~ spawn(M(s,a))} g(c)
  where g is the learner's bootstrap function (DQN: max_a Q; afterstate: max_a R + V; PPO: V).
  This is the CET target used as a decision rule.
* ``ntuple_expectimax_policy(net, ply)`` -- exact k-ply expectimax for n-tuple networks (numba).
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit, prange

from .. import targets as T
from ..agents import ntuple as NT
from ..env import bitboard as bb


def lookahead_policy(g_fn, gamma: float = 1.0, chunk: int = 4096):
    def act(boards, legal):
        A, R, L = bb.all_moves_batch(np.ascontiguousarray(boards, dtype=np.uint64))
        vals = np.full((len(boards), 4), -np.inf)
        flat = A[L]
        out = []
        for i in range(0, len(flat), chunk):
            out.append(T.expected_g(g_fn, flat[i : i + chunk], 15).cpu().numpy().astype(np.float64))
        if out:
            vals[L] = R[L] + gamma * np.concatenate(out)
        return vals.argmax(1)

    return act


@njit(cache=False)  # calls ntuple.value from another module: numba's disk cache would go stale
def _chance(w, iso, after, depth):
    """Expected value below afterstate ``after`` with ``depth`` more max layers."""
    if depth == 0:
        return NT.value(w, iso, after)
    if bb.DET_CELL:  # single hashed cell: only the tile value is random
        c = bb.hash_cell(after)
        if c < 0:
            return NT.value(w, iso, after)
        sh = np.uint64(4 * c)
        return (bb.P_TWO * _max(w, iso, after | (np.uint64(1) << sh), depth - 1)
                + bb.P_FOUR * _max(w, iso, after | (np.uint64(2) << sh), depth - 1))
    tot = 0.0
    e = 0
    for i in range(16):
        sh = np.uint64(4 * i)
        if ((after >> sh) & np.uint64(0xF)) == 0:
            e += 1
            tot += bb.P_TWO * _max(w, iso, after | (np.uint64(1) << sh), depth - 1)
            tot += bb.P_FOUR * _max(w, iso, after | (np.uint64(2) << sh), depth - 1)
    if e == 0:
        return NT.value(w, iso, after)
    return tot / e


@njit(cache=False)
def _max(w, iso, s, depth):
    best = 0.0  # terminal: no future reward
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + _chance(w, iso, o, depth)
            if not found or v > best:
                best = v
                found = True
    return best


@njit(cache=False, parallel=True)
def _ntuple_search_batch(w, iso, boards, depth):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        s = boards[n]
        best = -1e300
        best_a = 0
        for a in range(4):
            o, r = bb.move(s, a)
            if o != s:
                v = r + _chance(w, iso, o, depth)
                if v > best:
                    best = v
                    best_a = a
        out[n] = best_a
    return out


def ntuple_expectimax_policy(net, ply: int = 2):
    depth = ply - 1

    def act(boards, legal):
        return _ntuple_search_batch(net.w, net.iso, boards, depth)

    return act
