"""Chance-Exact Targets: unbiasedness and variance reduction (Props. 1-2 of the report)."""

import numpy as np
import torch

from g2048 import targets as T
from g2048.env import bitboard as bb
from g2048.env.vec_env import VecEnv


def g_test(boards: np.ndarray) -> torch.Tensor:
    """A nonlinear deterministic stand-in for a learned g(s): legal-move-aware, terminal -> 0."""
    A, R, L = bb.all_moves_batch(np.ascontiguousarray(boards))
    e = bb.exponents_batch(A.reshape(-1)).reshape(len(boards), 4, 16).astype(np.float64)
    v = R + (e**1.5).sum(-1) + 7.0 * (e == 0).sum(-1)
    v = np.where(L, v, -np.inf).max(1)
    v[~L.any(1)] = 0.0
    return torch.from_numpy(v)


def _afterstates(n, seed=0):
    env = VecEnv(n, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(int(rng.integers(20, 200))):
        boards, legal = env.obs()
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in legal])
        env.step(acts)
    boards, legal = env.obs()
    acts = np.array([np.flatnonzero(m)[0] for m in legal])
    A, _, _ = bb.all_moves_batch(boards)
    return A[np.arange(n), acts]


def test_exact_matches_bruteforce():
    afters = _afterstates(64, seed=1)
    exact = T.expected_g(g_test, afters, K=15).numpy()
    ch = np.zeros(30, dtype=np.uint64)
    pr = np.zeros(30)
    for i, a in enumerate(afters):
        n = bb.chance_children(a, ch, pr)
        brute = (pr[:n] * g_test(ch[:n].copy()).numpy()).sum()
        assert abs(brute - exact[i]) < 1e-6 * max(1.0, abs(brute))


def test_sampled_target_is_unbiased_for_exact():
    """Monte Carlo mean of g(spawn(as)) -> exact CET expectation (Prop. 1)."""
    bb.seed_numba(5)
    afters = _afterstates(8, seed=2)
    exact = T.expected_g(g_test, afters).numpy()
    S = 40000
    rep = np.repeat(afters, S)
    nexts = np.array([bb.spawn(a) for a in rep], dtype=np.uint64)
    samp = g_test(nexts).numpy().reshape(len(afters), S)
    mc_mean, mc_se = samp.mean(1), samp.std(1) / np.sqrt(S)
    assert (np.abs(mc_mean - exact) < 4.5 * mc_se + 1e-9).all()


def test_kcell_unbiased_and_lower_variance():
    bb.seed_numba(9)
    afters = _afterstates(6, seed=3)
    afters = afters[[bb.count_empty(a) > 4 for a in afters]]
    exact = T.expected_g(g_test, afters).numpy()
    R = 4000
    rep = np.repeat(afters, R)
    k2 = T.expected_g(g_test, rep, K=2).numpy().reshape(len(afters), R)
    assert (np.abs(k2.mean(1) - exact) < 4.5 * k2.std(1) / np.sqrt(R) + 1e-9).all()
    nexts = np.array([bb.spawn(a) for a in rep], dtype=np.uint64)
    samp = g_test(nexts).numpy().reshape(len(afters), R)
    # law of total variance: subsampling with K=2 cells must not exceed single-sample variance
    assert (k2.var(1) <= samp.var(1) * 1.05 + 1e-9).all()


def test_spawn_variance_matches_mc():
    bb.seed_numba(11)
    afters = _afterstates(4, seed=4)
    mean, var = T.spawn_variance(g_test, afters)
    S = 40000
    rep = np.repeat(afters, S)
    nexts = np.array([bb.spawn(a) for a in rep], dtype=np.uint64)
    samp = g_test(nexts).numpy().reshape(len(afters), S)
    assert np.allclose(samp.var(1), var.numpy(), rtol=0.06, atol=1e-6)


def test_select_children_weights():
    afters = _afterstates(200, seed=6)
    for K in (1, 2, 4, 15):
        ch, w, n = T.select_children(afters, K)
        assert np.allclose(w.sum(1), 1.0, atol=1e-5)
        for i, a in enumerate(afters):
            assert n[i] == 2 * min(K, bb.count_empty(a))
