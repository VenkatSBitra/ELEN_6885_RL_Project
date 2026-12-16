"""The GPU game (env/torch_env.py) must play by exactly the rules of the CPU engine (env/bitboard.py)."""

import numpy as np
import pytest
import torch

from g2048.encode import one_hot as one_hot_cpu
from g2048.env import bitboard as bb
from g2048.env import torch_env as te
from g2048.eval import play_games

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _game_boards(n_games=200, seed=0):
    """Boards met along random games of the CPU engine (all stages of a weak game)."""
    rng = np.random.default_rng(seed)
    out = []
    bb.seed_numba(seed)
    for _ in range(n_games):
        b = np.uint64(bb.initial_board())
        while not bb.is_terminal(b):
            out.append(b)
            legal = np.flatnonzero(bb.legal_mask(b))
            a = int(rng.choice(legal))
            b = np.uint64(bb.spawn(np.uint64(bb.move(b, a)[0])))
        out.append(b)
    return np.array(out, dtype=np.uint64)


def _random_boards(n=20000, seed=1):
    """Arbitrary grids with every exponent 0..15 (includes capped 32768 tiles and full boards)."""
    rng = np.random.default_rng(seed)
    e = rng.integers(0, 16, (n, 16)).astype(np.uint64)
    e[rng.random((n, 16)) < 0.3] = 0
    e[: n // 4] = rng.integers(1, 4, (n // 4, 16)).astype(np.uint64)  # full boards with small tiles
    return np.bitwise_or.reduce(e << (np.uint64(4) * np.arange(16, dtype=np.uint64)), axis=1)


@pytest.mark.parametrize("make", [_game_boards, _random_boards])
def test_moves_rewards_and_legality_match_cpu_engine(make):
    boards = make()
    A, R, L = bb.all_moves_batch(boards)
    env = te.TorchEnv(4, DEV)
    t = te.from_uint64(boards, DEV)
    a2, r2, l2 = env.all_moves(t)
    np.testing.assert_array_equal(te.to_uint64(a2.reshape(-1, 16)).reshape(-1, 4), A)
    np.testing.assert_array_equal(r2.cpu().numpy(), R)
    np.testing.assert_array_equal(l2.cpu().numpy(), L)
    term_cpu = np.array([bb.is_terminal(b) for b in boards])
    np.testing.assert_array_equal(env.terminal(t).cpu().numpy(), term_cpu)
    np.testing.assert_array_equal(~l2.any(1).cpu().numpy(), term_cpu)


def test_round_trip_and_encoding_match():
    boards = _random_boards(500)
    t = te.from_uint64(boards, DEV)
    np.testing.assert_array_equal(te.to_uint64(t), boards)
    torch.testing.assert_close(te.one_hot(t).cpu(), one_hot_cpu(boards, torch.device("cpu")))


def test_spawn_is_uniform_over_empty_cells_with_ten_percent_fours():
    after = np.uint64(0x0000_0000_0000_0021)  # tiles in cells 0 and 1, 14 empty cells
    n = 200_000
    env = te.TorchEnv(4, DEV, seed=3)
    t = te.from_uint64(np.full(n, after, dtype=np.uint64), DEV)
    s = env.spawn(t).cpu().numpy().astype(np.int64)
    new = s - te.from_uint64(np.full(n, after, dtype=np.uint64), "cpu").numpy().astype(np.int64)
    cell = new.argmax(1)
    val = new.max(1)
    assert set(np.unique(cell)) == set(range(2, 16))
    freq = np.bincount(cell, minlength=16)[2:] / n
    assert np.all(np.abs(freq - 1 / 14) < 5 * np.sqrt((1 / 14) * (13 / 14) / n))
    p4 = (val == 2).mean()
    assert abs(p4 - bb.P_FOUR) < 5 * np.sqrt(0.09 / n) and set(np.unique(val)) == {1, 2}


def test_random_play_scores_match_cpu_engine():
    n = 4000
    rng = np.random.default_rng(0)

    def rand_policy(sub, legal):
        return np.argmax(rng.random(legal.shape) * legal, axis=1)

    cpu = play_games(rand_policy, n, seed=5)["score"]
    env = te.TorchEnv(n, DEV, seed=5)
    g = torch.Generator(device=DEV)
    g.manual_seed(1)
    scores, active = torch.zeros(n, device=DEV), torch.ones(n, dtype=torch.bool, device=DEV)
    while active.any():
        u = torch.rand((n, 4), device=DEV, generator=g) * env.legal
        out = env.step(u.argmax(1))
        fin = out["done"] & active
        scores[fin] = out["ep_score"][fin].float()
        active &= ~out["done"]
    gpu = scores.cpu().numpy()
    se = np.sqrt(cpu.var() / n + gpu.var() / n)
    assert abs(cpu.mean() - gpu.mean()) < 4 * se, (cpu.mean(), gpu.mean(), se)
