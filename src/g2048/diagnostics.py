"""Bias diagnostics used in the analysis section.

* value_bias_probe  (B2): predicted action value vs. realised (discounted) return along greedy
  games -> over/under-estimation, overall and per max-tile bucket.
* epsilon_wrap      (B3): inject epsilon-random legal moves into any greedy policy to measure how
  catastrophic random exploration moves are in 2048.
"""

from __future__ import annotations

import numpy as np

from .env import bitboard as bb
from .eval import _advance, _init_boards


def value_bias_probe(pred_policy, n_games: int, gamma: float, seed: int, max_steps: int = 10**6):
    """pred_policy(boards, legal) -> (actions[N], predicted raw action-values[N])."""
    bb.seed_numba(int(seed))
    boards = _init_boards(n_games)
    scores = np.zeros(n_games)
    lengths = np.zeros(n_games, dtype=np.int64)
    active = np.ones(n_games, dtype=bool)
    preds = [[] for _ in range(n_games)]
    rews = [[] for _ in range(n_games)]
    tiles = [[] for _ in range(n_games)]
    steps = 0
    while active.any() and steps < max_steps:
        idx = np.flatnonzero(active)
        sub = boards[idx]
        legal = bb.legal_mask_batch(sub)
        acts, pv = pred_policy(sub, legal)
        A, R, _ = bb.all_moves_batch(sub)
        r = R[np.arange(len(idx)), acts]
        me = bb.max_exponent_batch(sub)
        for j, i in enumerate(idx):
            preds[i].append(float(pv[j]))
            rews[i].append(float(r[j]))
            tiles[i].append(int(me[j]))
        _advance(boards, idx, np.asarray(acts, dtype=np.int64), scores, lengths, active)
        steps += 1
    P, G, Tl = [], [], []
    for i in range(n_games):
        rr = np.array(rews[i])
        g = np.zeros_like(rr)
        acc = 0.0
        for t in range(len(rr) - 1, -1, -1):
            acc = rr[t] + gamma * acc
            g[t] = acc
        P.append(np.array(preds[i]))
        G.append(g)
        Tl.append(np.array(tiles[i]))
    P, G, Tl = np.concatenate(P), np.concatenate(G), np.concatenate(Tl)
    out = {
        "bias_mean": float((P - G).mean()),
        "bias_rel": float((P - G).mean() / max(np.abs(G).mean(), 1e-9)),
        "abs_err_rel": float(np.abs(P - G).mean() / max(np.abs(G).mean(), 1e-9)),
        "n_states": int(len(P)),
    }
    for k in range(8, 15):
        m = Tl == k
        if m.sum() > 50:
            out[f"bias_rel_tile{1 << k}"] = float((P[m] - G[m]).mean() / max(np.abs(G[m]).mean(), 1e-9))
    return out


def epsilon_wrap(policy, eps: float, seed: int = 0):
    rng = np.random.default_rng(seed)

    def act(boards, legal):
        a = np.asarray(policy(boards, legal)).copy()
        if eps > 0:
            ex = rng.random(len(a)) < eps
            if ex.any():
                u = rng.random((ex.sum(), 4)) * legal[ex]
                a[ex] = u.argmax(1)
        return a

    return act
