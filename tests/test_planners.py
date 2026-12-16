"""Monte Carlo planners: legality, sample -> sum convergence, and exact identities."""

from pathlib import Path

import numpy as np
import pytest

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.search import planners as PL

WEIGHTS = Path("results/runs/main/nt_cetk2_a0.4/k2/seed0/weights.npz")


@pytest.fixture(scope="module")
def net():
    if WEIGHTS.exists():
        return NT.NTupleNet.load(WEIGHTS)
    bb.seed_numba(0)
    n = NT.NTupleNet()
    n.train(300, 0.1, 0)  # tiny but structured value function
    return n


@pytest.fixture(scope="module")
def boards(net):
    """Mid-game positions reached by the greedy policy (20 boards, 30..400 moves in)."""
    bb.seed_numba(1)
    rng = np.random.default_rng(1)
    out = []
    while len(out) < 20:
        s = bb.initial_board()
        steps = int(rng.integers(30, 400))
        for _ in range(steps):
            a = NT.best_action(net.w, net.iso, s)
            if a < 0:
                break
            s = np.uint64(bb.spawn(np.uint64(bb.move(np.uint64(s), a)[0])))
        if not bb.is_terminal(s):
            out.append(s)
    return np.array(out, dtype=np.uint64)


def _st(seed=12345):
    return np.array([seed], dtype=np.uint64)


def _cnt():
    return np.zeros(1, dtype=np.int64)


CONFIGS = [
    ("expectimax", dict(ply=2, k=0)),
    ("expectimax", dict(ply=2, k=2)),
    ("expectimax", dict(ply=3, k=2, strat=True)),
    ("rollout", dict(n=4, depth=3)),
    ("mcts", dict(sims=32, mode="classic", c=0.5)),
    ("mcts", dict(sims=32, mode="max_sampled", c=0.5)),
    ("mcts", dict(sims=16, mode="max_exact", c=0.5)),
]


@pytest.mark.parametrize("kind,p", CONFIGS)
def test_planners_pick_legal_moves(net, boards, kind, p):
    pol = PL.Planner(net, kind, seed=0, **p)
    acts = pol(boards)
    legal = bb.legal_mask_batch(boards)
    assert legal[np.arange(len(boards)), acts].all()
    assert pol.evals_per_decision > 0


def test_sparse_sampling_converges_to_exact(net, boards):
    for s in boards[:8]:
        exact = PL.expectimax_root(net.w, net.iso, s, 1, 0, False, _st(), _cnt())
        samp = PL.expectimax_root(net.w, net.iso, s, 1, 4000, False, _st(7), _cnt())
        legal = np.isfinite(exact)
        rel = np.abs(samp[legal] - exact[legal]) / np.abs(exact[legal]).max()
        assert rel.max() < 0.01, (exact, samp)


def test_stratified_with_all_cells_is_exact(net, boards):
    for s in boards[:5]:
        exact = PL.expectimax_root(net.w, net.iso, s, 1, 0, False, _st(), _cnt())
        strat = PL.expectimax_root(net.w, net.iso, s, 1, 15, True, _st(), _cnt())
        np.testing.assert_allclose(strat, exact)


def test_rollout_depth1_matches_two_ply(net, boards):
    """A depth-1 rollout is a sampled 2-ply expectimax: its mean converges to the exact value."""
    for s in boards[:6]:
        exact = PL.expectimax_root(net.w, net.iso, s, 1, 0, False, _st(), _cnt())
        roll = PL.rollout_root(net.w, net.iso, s, 4000, 1, _st(3), _cnt())
        legal = np.isfinite(exact)
        np.testing.assert_array_equal(legal, np.isfinite(roll))
        rel = np.abs(roll[legal] - exact[legal]) / np.abs(exact[legal]).max()
        assert rel.max() < 0.01, (exact, roll)


def test_chance_exact_mcts_one_sim_per_move_is_two_ply(net, boards):
    """mode 2 with one simulation per legal root move expands each root chance node exactly once,
    so its root values are exact 2-ply expectimax values."""
    for s in boards:
        n_legal = int(bb.legal_mask(s).sum())
        q, visits = PL.mcts_root(net.w, net.iso, s, n_legal, 2, 0.5, _st(), _cnt())
        exact = PL.expectimax_root(net.w, net.iso, s, 1, 0, False, _st(), _cnt())
        np.testing.assert_allclose(q, exact, rtol=1e-9)
        assert (visits[np.isfinite(exact)] == 1).all()


def test_chance_exact_mcts_agrees_with_deeper_search(net, boards):
    """With a moderate budget, chance-exact MCTS mostly agrees with exact 3-ply expectimax."""
    agree = 0
    for s in boards:
        q, _ = PL.mcts_root(net.w, net.iso, s, 64, 2, 0.5, _st(), _cnt())
        ref = PL.expectimax_root(net.w, net.iso, s, 2, 0, False, _st(), _cnt())
        agree += int(np.argmax(q) == np.argmax(ref))
    assert agree >= 0.6 * len(boards)


def test_eval_counter_matches_exact_two_ply(net, boards):
    """Exact 2-ply evaluates V once per (legal root move, spawn outcome, legal reply)."""
    s = boards[0]
    cnt = _cnt()
    PL.expectimax_root(net.w, net.iso, s, 1, 0, False, _st(), cnt)
    expected = 0
    ch = np.zeros(30, dtype=np.uint64)
    pr = np.zeros(30)
    for a in range(4):
        o, _ = bb.move(s, a)
        if o == s:
            continue
        n = bb.chance_children(o, ch, pr)
        for j in range(n):
            if pr[j] > 0:
                expected += int(bb.legal_mask(ch[j]).sum())
    assert cnt[0] == expected
