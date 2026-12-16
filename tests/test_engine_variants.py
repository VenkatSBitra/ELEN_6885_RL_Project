"""Every engine variant (naive references and experimental bitboard tricks) must agree with
bitboard.py exactly on >= 100k random boards (moves, rewards, legality, terminal, empties)."""

import random

import numpy as np
import pytest

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.env import bitboard_fast as bf
from g2048.env import reference as ref

N_BOARDS = 100_000


def random_boards(n, seed=0):
    """Thirds: dense (uniform exponents 0..15, incl. the 32768 cap), sparse (50% empty, low
    tiles), and merge-rich (each cell copies its left or upper neighbour with prob. 0.4)."""
    rng = np.random.default_rng(seed)
    k = n // 3
    dense = rng.integers(0, 16, size=(k, 16))
    sparse = np.where(rng.random((k, 16)) < 0.5, 0, rng.integers(1, 6, size=(k, 16)))
    rich = rng.integers(0, 16, size=(n - 2 * k, 16))
    for i in range(1, 16):
        src = i - 1 if (i % 4 and rng.random() < 0.5) or i < 4 else i - 4
        copy = rng.random(len(rich)) < 0.4
        rich[copy, i] = rich[copy, src]
    e = np.concatenate([dense, sparse, rich]).astype(np.uint64)
    shifts = (4 * np.arange(16)).astype(np.uint64)
    return np.bitwise_or.reduce(e << shifts[None, :], axis=1).astype(np.uint64)


@pytest.fixture(scope="module")
def boards():
    return random_boards(N_BOARDS)


@pytest.fixture(scope="module")
def truth(boards):
    A, R, L = bb.all_moves_batch(boards)
    return A, R, L


def test_numba_array(boards, truth):
    A, R, L = truth
    from numba import njit

    @njit(cache=False)
    def check(boards, A, R, L):
        bad = 0
        for i in range(boards.shape[0]):
            b = boards[i]
            g = np.zeros(16, dtype=np.int8)
            for j in range(16):
                g[j] = (b >> np.uint64(4 * j)) & np.uint64(0xF)
            for a in range(4):
                o, r = ref.nb_move(g, a)
                v = np.uint64(0)
                for j in range(16):
                    v |= np.uint64(o[j]) << np.uint64(4 * j)
                if v != A[i, a] or r != R[i, a] or (not ref.nb_same(o, g)) != L[i, a]:
                    bad += 1
        return bad

    assert check(boards, A, R, L) == 0


def test_pure_python(boards, truth):
    A, R, L = truth
    for i in range(N_BOARDS):
        g = ref.board_to_grid_list(boards[i])
        for a in range(4):
            o, r = ref.py_move(g, a)
            assert ref.grid_list_to_board(o) == A[i, a]
            assert r == R[i, a]
            assert (o != g) == L[i, a]


def test_numpy(boards, truth):
    A, R, L = truth
    rng = np.random.default_rng(1)
    acts = rng.integers(0, 4, N_BOARDS)  # one action per board keeps the slow variant at ~10 s
    for i in range(N_BOARDS):
        g = np.array(ref.board_to_exps(boards[i]), dtype=np.int8).reshape(4, 4)
        a = int(acts[i])
        o, r = ref.np_move(g, a)
        assert ref.exps_to_board(o.ravel()) == A[i, a]
        assert r == R[i, a]
        assert (not np.array_equal(o, g)) == L[i, a]


def test_fast_moves_and_predicates(boards, truth):
    A, R, L = truth
    from numba import njit

    @njit(cache=False)
    def check(boards, A, R, L):
        bad = np.zeros(6, dtype=np.int64)
        af = np.zeros(4, dtype=np.uint64)
        rw = np.zeros(4)
        for i in range(boards.shape[0]):
            b = boards[i]
            bf.all_moves(b, af, rw)
            m = bf.legal_mask(b)
            lb = bf.legal_bits(b)
            for a in range(4):
                o, r = bf.move(b, a)
                if o != A[i, a] or r != R[i, a]:
                    bad[0] += 1
                if af[a] != A[i, a] or rw[a] != R[i, a]:
                    bad[1] += 1
                if m[a] != L[i, a] or (((lb >> a) & 1) == 1) != L[i, a]:
                    bad[2] += 1
            if bf.is_terminal(b) != bb.is_terminal(b):
                bad[3] += 1
            if bf.count_empty(b) != bb.count_empty(b):
                bad[4] += 1
        return bad

    bad = check(boards, A, R, L)
    assert bad.tolist() == [0] * 6, bad


def test_fast_terminal_and_empty_board():
    full_no_merge = bb.board_from_grid([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert bf.is_terminal(full_no_merge) and bb.is_terminal(full_no_merge)
    capped = np.uint64(0xFFFF) | bb.board_from_grid([[0, 0, 0, 0], [2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4]])
    # row 0 = four 32768s (cap: cannot merge); rows below alternate -> terminal
    assert bb.is_terminal(capped) == bf.is_terminal(capped)
    assert bf.count_empty(np.uint64(0)) == 16
    assert bf.legal_mask(np.uint64(0)).tolist() == bb.legal_mask(np.uint64(0)).tolist()


def test_fast_spawn_bit_identical(boards):
    from numba import njit

    @njit(cache=False)
    def run_bb(boards, seed):
        np.random.seed(seed)
        out = np.zeros(boards.shape[0], dtype=np.uint64)
        for i in range(boards.shape[0]):
            out[i] = bb.spawn(boards[i])
        return out

    @njit(cache=False)
    def run_bf(boards, seed):
        np.random.seed(seed)
        out = np.zeros(boards.shape[0], dtype=np.uint64)
        for i in range(boards.shape[0]):
            out[i] = bf.spawn(boards[i])
        return out

    sub = np.concatenate([boards, np.zeros(10, dtype=np.uint64)])
    assert np.array_equal(run_bb(sub, 7), run_bf(sub, 7))


def test_fast_ntuple_value_and_update(boards):
    rng = np.random.default_rng(3)
    net = NT.NTupleNet()
    net.w[:] = rng.standard_normal(net.w.shape).astype(np.float32)
    sub = boards[:20_000]
    v_ref = np.array([NT.value(net.w, net.iso, b) for b in sub])
    v_fast = np.array([bf.value_4x6(net.w, b) for b in sub])
    np.testing.assert_allclose(v_fast, v_ref, rtol=1e-9, atol=1e-6)
    w1 = net.w.copy()
    w2 = net.w.copy()
    for b in sub[:2000]:
        NT.update(w1, net.iso, b, 0.37)
        bf.update_4x6(w2, b, 0.37)
    np.testing.assert_allclose(w1, w2, rtol=1e-6, atol=1e-6)


def test_reference_games_run():
    s, n = ref.py_random_game(random.Random(0))
    assert n > 10 and s > 0
    s, n = ref.np_random_game(np.random.default_rng(0))
    assert n > 10 and s > 0
    s, n = ref.nb_random_game()
    assert n > 10 and s > 0
    sc, ln = bf.random_games_batch(16, True)
    assert (ln > 10).all()
