"""Age-baseline decomposition of the deep afterstate learner: V(as) = B(tile sum) + f_theta(as)."""

import numpy as np
import torch

from g2048.agents import afterstate_net as AN
from g2048.env import bitboard as bb


def _cfg(**kw):
    return {**AN.DEFAULTS, "device": "cpu", "filters": 8, "hidden": 16, **kw}


def _board(exps):
    b = np.uint64(0)
    for i, e in enumerate(exps):
        b |= np.uint64(e) << np.uint64(4 * i)
    return b


def test_tile_sums():
    b = np.array([_board([1, 2, 0, 3] + [0] * 12), np.uint64(0)], dtype=np.uint64)
    assert AN.tile_sums(b).tolist() == [2 + 4 + 8, 0]


def test_baseline_running_mean_and_ema_floor():
    ab = AN.AgeBaseline(bin_width=64, n_bins=16, beta=0.1, device="cpu")
    lo = np.array([_board([1, 1])] * 4, dtype=np.uint64)        # S = 4   -> bin 0
    hi = np.array([_board([7, 6])] * 2, dtype=np.uint64)        # S = 192 -> bin 3
    ab.update(np.concatenate([lo, hi]), np.array([10.0, 20.0, 30.0, 40.0, 100.0, 300.0]))
    assert np.isclose(ab.mean[0], 25.0) and np.isclose(ab.mean[3], 200.0)   # first visit: exact mean
    ab.update(lo[:1], np.array([75.0]))                           # one call = one observation
    assert np.isclose(ab.mean[0], 50.0)
    for _ in range(200):                                          # long run: EMA floor tracks change
        ab.update(lo[:1], np.array([1000.0]))
    assert abs(ab.mean[0] - 1000.0) < 1.0
    assert torch.allclose(ab.lookup(lo[:1]), torch.tensor([ab.mean[0]], dtype=torch.float32))
    big = np.array([_board([15, 15, 15, 15])], dtype=np.uint64)  # beyond the last bin -> clipped
    assert ab.bins(big)[0] == 15


def test_default_has_no_baseline():
    ag = AN.AfterstateAgent(_cfg())
    assert ag.ab is None


def test_action_selection_uses_full_value():
    """With f == 0, V = B(age); siblings share the age, so a large B never changes the decision,
    while v_raw / g_fn include B."""
    torch.manual_seed(0)
    ag = AN.AfterstateAgent(_cfg(age_baseline=True))
    for net in (ag.v, ag.v_t):
        for p in net.parameters():
            p.data.zero_()
    bb.seed_numba(0)
    boards = np.array([bb.initial_board() for _ in range(32)], dtype=np.uint64)
    A, R, L = bb.all_moves_batch(boards)
    ab_targets = np.full(len(boards), 5000.0)
    ag.ab.update(boards, ab_targets)
    v = ag.v_raw(boards).numpy()
    assert np.allclose(v, ag.ab.lookup(boards).numpy())                 # V = B + f (f = 0)
    vals, legal = ag.move_values(boards)
    exp = np.where(L, R + ag.ab.lookup(A.reshape(-1)).numpy().reshape(A.shape), -1e30)
    assert np.allclose(vals.numpy()[L], exp[L], rtol=1e-5)
    # siblings share the age: the greedy move equals the greedy move of the immediate reward
    a = ag.policy()(boards, L)
    assert (np.where(L, R, -1e30).argmax(1) == a).all()


def test_save_load_roundtrip(tmp_path):
    ag = AN.AfterstateAgent(_cfg(age_baseline=True))
    bb.seed_numba(1)
    boards = np.array([bb.initial_board() for _ in range(8)], dtype=np.uint64)
    ag.ab.update(boards, np.arange(8.0))
    ag.save(tmp_path / "m.pt")
    ag2 = AN.AfterstateAgent(_cfg(age_baseline=True))
    ag2.load_state(torch.load(tmp_path / "m.pt", weights_only=False))
    assert np.allclose(ag2.ab.mean, ag.ab.mean)
    assert torch.allclose(ag.v_raw(boards), ag2.v_raw(boards))
