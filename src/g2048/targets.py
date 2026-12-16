"""Chance-Exact Targets (CET): the shared bootstrap machinery for every learner.

Every learner in this study bootstraps from a function ``g`` of the *next state*:

    DQN          g(s) = max_{a legal} Q_target(s, a)                (0 if s terminal)
    afterstate   g(s) = max_{a legal} [ R(s,a) + V(M(s,a)) ]        (0 if s terminal)
    PPO critic   g(s) = V(s)                                         (0 if s terminal)

The conventional ("sampled") target uses the single realised successor s' ~ P(.|as):

    Y = r + gamma * g(s')

CET replaces it with the exact conditional expectation over the spawn (Rao-Blackwellisation):

    Y_bar = r + gamma * sum_{c in C(as)} p_c g(c),     |C(as)| = 2 * #empty(as) <= 30

``K-cell`` CET subsamples K empty cells uniformly *without replacement* and marginalises the
2-vs-4 tile exactly in each: an unbiased estimator that becomes exact when K >= #empty.

All expectations are taken over *raw-space* values; learners that train on rescaled values
h(.) apply h only after the expectation (this removes the chance-step Jensen gap).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from numba import njit

from .env import bitboard as bb

MODES = ("sampled", "exact", "kcell")


@njit(cache=True)
def select_children(afters, K):
    """Children/weights for K-cell CET (K >= 15 gives the exact chance node).

    Returns children[B, 2*min(K,15)], weights[B, ...] (sum to 1 per row), counts[B].
    """
    Kc = min(K, 15)
    B = afters.shape[0]
    children = np.zeros((B, 2 * Kc), dtype=np.uint64)
    weights = np.zeros((B, 2 * Kc), dtype=np.float32)
    counts = np.zeros(B, dtype=np.int64)
    cells = np.zeros(16, dtype=np.int64)
    for b in range(B):
        a = afters[b]
        e = bb.spawn_cells(a, cells)
        if e == 0:
            continue
        m = e
        if e > Kc:
            # partial Fisher-Yates: first Kc entries become a uniform sample w/o replacement
            for j in range(Kc):
                r = j + np.random.randint(e - j)
                t = cells[j]
                cells[j] = cells[r]
                cells[r] = t
            m = Kc
        p2 = bb.P_TWO / m
        p4 = bb.P_FOUR / m
        for j in range(m):
            sh = np.uint64(4 * cells[j])
            children[b, 2 * j] = a | (np.uint64(1) << sh)
            weights[b, 2 * j] = p2
            children[b, 2 * j + 1] = a | (np.uint64(2) << sh)
            weights[b, 2 * j + 1] = p4
        counts[b] = 2 * m
    return children, weights, counts


GFn = Callable[[np.ndarray], torch.Tensor]


def _flatten_valid(children: np.ndarray, counts: np.ndarray):
    B, W = children.shape
    valid = np.arange(W)[None, :] < counts[:, None]
    return children[valid], valid


def expected_g(g_fn: GFn, afters: np.ndarray, K: int = 15, return_children: bool = False):
    """E_spawn[g(s')] for each afterstate (exact when K >= 15). Returns tensor[B]."""
    children, weights, counts = select_children(np.ascontiguousarray(afters, dtype=np.uint64), K)
    flat, valid = _flatten_valid(children, counts)
    vals_flat = g_fn(flat)
    dev = vals_flat.device
    vals = torch.zeros(children.shape, dtype=vals_flat.dtype, device=dev)
    vals[torch.from_numpy(valid).to(dev)] = vals_flat
    w = torch.from_numpy(weights).to(dev)
    exp = (w * vals).sum(1)
    if return_children:
        return exp, vals, w
    return exp


def bootstrap_g(
    g_fn: GFn, afters: np.ndarray, nexts: np.ndarray, mode: str = "sampled", K: int = 15
) -> torch.Tensor:
    """The g-part of the TD target under the chosen target mode."""
    if mode == "sampled":
        return g_fn(np.ascontiguousarray(nexts, dtype=np.uint64))
    if mode == "exact":
        return expected_g(g_fn, afters, 15)
    if mode == "kcell":
        return expected_g(g_fn, afters, K)
    raise ValueError(f"unknown target mode {mode!r}")


def parse_mode(spec: str) -> tuple[str, int]:
    """'none'/'sampled' -> sampled; 'exact' -> exact; 'k4' -> kcell with K=4."""
    spec = spec.lower()
    if spec in ("none", "sampled"):
        return "sampled", 0
    if spec == "exact":
        return "exact", 15
    if spec.startswith("k"):
        return "kcell", int(spec[1:])
    raise ValueError(spec)


def spawn_variance(g_fn: GFn, afters: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mean and variance of g(s') under the spawn distribution, per afterstate."""
    mean, vals, w = expected_g(g_fn, afters, 15, return_children=True)
    var = (w * (vals - mean[:, None]) ** 2).sum(1)
    return mean, var
