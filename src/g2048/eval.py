"""Policy evaluation and robust summary statistics.

Every evaluation plays exactly ``n_games`` complete games (no auto-reset truncation, which would
bias toward short games), in parallel batches.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from numba import njit

from .env import bitboard as bb

Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (boards[N], legal[N,4]) -> actions[N]

TILE_EXPS = (11, 12, 13, 14, 15)  # 2048 ... 32768


@njit(cache=True)
def _init_boards(n):
    out = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        out[i] = bb.initial_board()
    return out


@njit(cache=True)
def _advance(boards, idx, actions, scores, lengths, active):
    for j in range(idx.shape[0]):
        i = idx[j]
        b = boards[i]
        after, r = bb.move(b, actions[j])
        if after == b:
            return i  # illegal action
        nxt = bb.spawn(after)
        boards[i] = nxt
        scores[i] += r
        lengths[i] += 1
        if bb.is_terminal(nxt):
            active[i] = False
    return -1


def play_games(policy: Policy, n_games: int, seed: int, batch: int = 1000, max_moves: int = 10**7):
    """Play n_games full games. Returns dict of per-game arrays + timing."""
    bb.seed_numba(int(seed))
    scores_all, maxexp_all, len_all = [], [], []
    t0 = time.perf_counter()
    decisions = 0
    for start in range(0, n_games, batch):
        m = min(batch, n_games - start)
        boards = _init_boards(m)
        scores = np.zeros(m)
        lengths = np.zeros(m, dtype=np.int64)
        active = np.array([not bb.is_terminal(b) for b in boards])
        steps = 0
        while active.any() and steps < max_moves:
            idx = np.flatnonzero(active)
            sub = boards[idx]
            legal = bb.legal_mask_batch(sub)
            acts = np.asarray(policy(sub, legal), dtype=np.int64)
            bad = _advance(boards, idx, acts, scores, lengths, active)
            if bad >= 0:
                raise ValueError(f"policy chose an illegal move in game {bad}")
            decisions += len(idx)
            steps += 1
        scores_all.append(scores)
        maxexp_all.append(bb.max_exponent_batch(boards))
        len_all.append(lengths)
    dt = time.perf_counter() - t0
    return dict(
        score=np.concatenate(scores_all),
        maxexp=np.concatenate(maxexp_all),
        length=np.concatenate(len_all),
        seconds=dt,
        decisions_per_s=decisions / max(dt, 1e-9),
    )


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(x: np.ndarray, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    stats = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def summarize(res: dict) -> dict:
    s, e = res["score"], res["maxexp"]
    lo, hi = bootstrap_ci(s)
    out = dict(
        n_games=int(len(s)),
        mean=float(s.mean()),
        std=float(s.std()),
        ci95_lo=lo,
        ci95_hi=hi,
        median=float(np.median(s)),
        iqm=iqm(s),
        max_score=float(s.max()),
        mean_length=float(res["length"].mean()),
        decisions_per_s=float(res.get("decisions_per_s", np.nan)),
    )
    for k in TILE_EXPS:
        out[f"reach_{1 << k}"] = float((e >= k).mean())
    out["max_tile"] = int(1 << int(e.max()))
    return out


def format_summary(name: str, s: dict) -> str:
    return (
        f"{name:<28s} mean {s['mean']:>9.0f} [{s['ci95_lo']:.0f},{s['ci95_hi']:.0f}]  "
        f"med {s['median']:>8.0f}  iqm {s['iqm']:>8.0f}  "
        f"2048 {100*s['reach_2048']:5.1f}%  4096 {100*s['reach_4096']:5.1f}%  "
        f"8192 {100*s['reach_8192']:5.1f}%  16384 {100*s['reach_16384']:5.1f}%  "
        f"max {s['max_tile']}  ({s['decisions_per_s']:.0f} dec/s)"
    )
