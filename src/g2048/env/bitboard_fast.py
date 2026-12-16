"""Experimental engine optimisations on top of the bitboard (benchmarked in
scripts/benchmark_engine.py, verified bit-exact in tests/test_engine_variants.py).

Same board layout as ``bitboard.py`` (16 nibbles, cell (r,c) at bits 4(4r+c)). Tricks:

  1. Column tables (as in nneonneo/2048-ai): a 16-bit column, read from the transposed board,
     maps directly to its slid result *spread back into column position* (nibble k -> bit 16k),
     so up/down need one transpose instead of two.
  2. ``all_moves``: the four afterstates of a board share one transpose and one row extraction.
  3. SWAR ("SIMD within a register") predicates computed with a handful of 64-bit ops, no
     table lookups or loops:
        - empty-cell indicator / count (popcount via a multiply),
        - legal-move mask (a move is legal iff some tile can slide into an empty neighbour in
          that direction or some adjacent equal pair can merge along that axis),
        - terminal test (no empty cell and no mergeable adjacent pair),
        - spawn via k-th set bit of the empty indicator (same RNG calls as ``bitboard.spawn``,
          hence bit-identical trajectories for the same seed).
  4. n-tuple lookups from the 8 symmetric boards (built with 3 bit-permutations) at *fixed*
     pattern positions: each 6-tuple index of the Yeh 4x6 network is 1-2 shifts and masks,
     instead of 6 table-indexed nibble reads per pattern and symmetry.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import bitboard as bb

U = np.uint64
ONES = U(0x1111111111111111)  # bit 0 of every nibble
C0 = U(0x0001000100010001)  # column-0 nibbles (indicator bits)
NOT_C0 = ONES & ~C0
NOT_C3 = ONES & ~(C0 << U(12))
ROWS012 = U(0x0000111111111111)
ROW_MASK = U(0xFFFF)
NIB = U(0xF)


def _spread(rows: np.ndarray) -> np.ndarray:
    """16-bit row value (nibble k at bit 4k) -> column value (nibble k at bit 16k)."""
    out = np.zeros_like(rows)
    for k in range(4):
        out |= ((rows >> U(4 * k)) & NIB) << U(16 * k)
    return out


ROW_LEFT = bb.ROW_LEFT.copy()
ROW_RIGHT = bb.ROW_RIGHT.copy()
REW_LEFT = bb.REW_LEFT.copy()
REW_RIGHT = bb.REW_RIGHT.copy()
COL_UP = _spread(bb.ROW_LEFT)  # transposed-row index -> slid column, spread
COL_DOWN = _spread(bb.ROW_RIGHT)


# ----------------------------------------------------------------------------- moves
@njit(cache=False, inline="always")
def transpose(x):
    a1 = x & U(0xF0F00F0FF0F00F0F)
    a2 = x & U(0x0000F0F00000F0F0)
    a3 = x & U(0x0F0F00000F0F0000)
    a = a1 | (a2 << U(12)) | (a3 >> U(12))
    b1 = a & U(0xFF00FF0000FF00FF)
    b2 = a & U(0x00FF00FF00000000)
    b3 = a & U(0x00000000FF00FF00)
    return b1 | (b2 >> U(24)) | (b3 << U(24))


@njit(cache=False)
def move(b, a):
    """Drop-in replacement for bitboard.move: one transpose for up/down (column tables)."""
    out = U(0)
    rew = 0.0
    if a == 3 or a == 1:
        tab = ROW_LEFT if a == 3 else ROW_RIGHT
        rtab = REW_LEFT if a == 3 else REW_RIGHT
        for r in range(4):
            sh = U(16 * r)
            row = (b >> sh) & ROW_MASK
            out |= tab[row] << sh
            rew += rtab[row]
        return out, rew
    t = transpose(b)
    tab = COL_UP if a == 0 else COL_DOWN
    rtab = REW_LEFT if a == 0 else REW_RIGHT
    for c in range(4):
        row = (t >> U(16 * c)) & ROW_MASK
        out |= tab[row] << U(4 * c)
        rew += rtab[row]
    return out, rew


@njit(cache=False)
def all_moves(b, afters, rewards):
    """Fill afters[4] / rewards[4] for all actions at once (one transpose, shared rows)."""
    t = transpose(b)
    l = U(0)
    r = U(0)
    u = U(0)
    d = U(0)
    rl = 0.0
    rr = 0.0
    ru = 0.0
    rd = 0.0
    for k in range(4):
        row = (b >> U(16 * k)) & ROW_MASK
        col = (t >> U(16 * k)) & ROW_MASK
        l |= ROW_LEFT[row] << U(16 * k)
        r |= ROW_RIGHT[row] << U(16 * k)
        u |= COL_UP[col] << U(4 * k)
        d |= COL_DOWN[col] << U(4 * k)
        rl += REW_LEFT[row]
        rr += REW_RIGHT[row]
        ru += REW_LEFT[col]
        rd += REW_RIGHT[col]
    afters[0] = u
    afters[1] = r
    afters[2] = d
    afters[3] = l
    rewards[0] = ru
    rewards[1] = rr
    rewards[2] = rd
    rewards[3] = rl


# ----------------------------------------------------------------------------- SWAR predicates
@njit(cache=False, inline="always")
def nonzero_ind(b):
    return (b | (b >> U(1)) | (b >> U(2)) | (b >> U(3))) & ONES


@njit(cache=False, inline="always")
def popcount_ind(x):
    """Number of set indicator bits (bits 4i only); valid for <= 15 set bits."""
    return np.int64((x * ONES) >> U(60))


@njit(cache=False)
def count_empty(b):
    if b == U(0):
        return 16
    return popcount_ind(~nonzero_ind(b) & ONES)


@njit(cache=False, inline="always")
def _merge_inds(b, nz):
    """Indicators of mergeable adjacent pairs (left member / upper member)."""
    f15 = b & (b >> U(1)) & (b >> U(2)) & (b >> U(3)) & ONES
    ok = nz & ~f15
    dh = b ^ (b >> U(4))
    zh = ~nonzero_ind(dh) & ONES
    dv = b ^ (b >> U(16))
    zv = ~nonzero_ind(dv) & ONES
    return zh & ok & NOT_C3, zv & ok & ROWS012


@njit(cache=False)
def legal_mask(b):
    """Same result as bitboard.legal_mask, from ~25 register ops (no move computation)."""
    nz = nonzero_ind(b)
    e = ~nz & ONES
    mh, mv = _merge_inds(b, nz)
    m = np.zeros(4, dtype=np.bool_)
    m[0] = ((nz & (e << U(16))) | mv) != U(0)  # up: tile below an empty cell
    m[1] = ((nz & (e >> U(4)) & NOT_C3) | mh) != U(0)  # right
    m[2] = ((nz & (e >> U(16))) | mv) != U(0)  # down
    m[3] = ((nz & (e << U(4)) & NOT_C0) | mh) != U(0)  # left
    return m


@njit(cache=False)
def legal_bits(b):
    """Legal mask packed in 4 bits (bit a set iff action a legal)."""
    nz = nonzero_ind(b)
    e = ~nz & ONES
    mh, mv = _merge_inds(b, nz)
    out = 0
    if ((nz & (e << U(16))) | mv) != U(0):
        out |= 1
    if ((nz & (e >> U(4)) & NOT_C3) | mh) != U(0):
        out |= 2
    if ((nz & (e >> U(16))) | mv) != U(0):
        out |= 4
    if ((nz & (e << U(4)) & NOT_C0) | mh) != U(0):
        out |= 8
    return out


@njit(cache=False)
def is_terminal(b):
    nz = nonzero_ind(b)
    if nz != ONES:
        return False
    mh, mv = _merge_inds(b, nz)
    return (mh | mv) == U(0)


@njit(cache=False)
def spawn(b):
    """Bit-identical to bitboard.spawn for the same numba RNG state."""
    if b == U(0):
        n = 16
        e = ONES
    else:
        e = ~nonzero_ind(b) & ONES
        if e == U(0):
            return b
        n = popcount_ind(e)
    k = np.random.randint(n)
    tile = U(1) if np.random.random() < bb.P_TWO else U(2)
    for _ in range(k):
        e &= e - U(1)  # clear lowest set bit
    low = e & (~e + U(1))
    i = popcount_ind((low - U(1)) & ONES)
    return b | (tile << U(4 * i))


@njit(cache=False)
def initial_board():
    return spawn(spawn(U(0)))


# ----------------------------------------------------------------------------- symmetries + n-tuples
@njit(cache=False, inline="always")
def mirror_lr(x):
    return (((x & U(0x000F000F000F000F)) << U(12)) | ((x & U(0x00F000F000F000F0)) << U(4))
            | ((x & U(0x0F000F000F000F00)) >> U(4)) | ((x & U(0xF000F000F000F000)) >> U(12)))


@njit(cache=False, inline="always")
def mirror_ud(x):
    return ((x << U(48)) | ((x & U(0x00000000FFFF0000)) << U(16))
            | ((x >> U(16)) & U(0x00000000FFFF0000)) | (x >> U(48)))


@njit(cache=False)
def symmetric_boards(b, out):
    """out[8] <- the 8 D4 images of b (3 bit-permutations, no per-cell work)."""
    t = transpose(b)
    out[0] = b
    out[1] = mirror_lr(b)
    out[2] = mirror_ud(b)
    out[3] = mirror_lr(out[2])
    out[4] = t
    out[5] = mirror_lr(t)
    out[6] = mirror_ud(t)
    out[7] = mirror_lr(out[6])


M24 = U(0xFFFFFF)
M12 = U(0xFFF)
M12H = U(0xFFF000)


@njit(cache=False, inline="always")
def _tuple_idx(x):
    """Indices of the Yeh 4x6 patterns [0..5], [4..9], [0,1,2,4,5,6], [4,5,6,8,9,10] on x."""
    y = x >> U(16)
    return (np.int64(x & M24), np.int64(y & M24),
            np.int64((x & M12) | ((x >> U(4)) & M12H)), np.int64((y & M12) | ((y >> U(4)) & M12H)))


@njit(cache=False)
def value_4x6(w, b):
    """Same value as ntuple.value(w, iso(PATTERNS_4x6), b) up to float summation order."""
    t = transpose(b)
    v = 0.0
    for s in range(8):
        x = t if s >= 4 else b
        if s & 2:
            x = mirror_ud(x)
        if s & 1:
            x = mirror_lr(x)
        i0, i1, i2, i3 = _tuple_idx(x)
        v += w[0, i0]  # accumulate in float64, one term at a time (as ntuple.value)
        v += w[1, i1]
        v += w[2, i2]
        v += w[3, i3]
    return v


@njit(cache=False)
def update_4x6(w, b, delta):
    t = transpose(b)
    step = delta / 32.0
    for s in range(8):
        x = t if s >= 4 else b
        if s & 2:
            x = mirror_ud(x)
        if s & 1:
            x = mirror_lr(x)
        i0, i1, i2, i3 = _tuple_idx(x)
        w[0, i0] += step
        w[1, i1] += step
        w[2, i2] += step
        w[3, i3] += step


# ----------------------------------------------------------------------------- random-play games
@njit(cache=False)
def random_game_fast():
    """Uniform random legal play: SWAR legal mask, then a single move (column tables), SWAR spawn."""
    b = initial_board()
    score = 0.0
    n = 0
    while True:
        lb = legal_bits(b)
        if lb == 0:
            return score, n
        k = np.random.randint((lb & 1) + ((lb >> 1) & 1) + ((lb >> 2) & 1) + ((lb >> 3) & 1))
        a = 0
        for j in range(4):
            if (lb >> j) & 1:
                if k == 0:
                    a = j
                    break
                k -= 1
        o, r = move(b, a)
        score += r
        n += 1
        b = spawn(o)


@njit(cache=False)
def random_game_bb():
    """Same game loop on the current engine (bitboard.move for all 4 actions, bitboard.spawn)."""
    b = bb.initial_board()
    score = 0.0
    n = 0
    afters = np.zeros(4, dtype=np.uint64)
    rews = np.zeros(4)
    while True:
        m = 0
        for a in range(4):
            o, r = bb.move(b, a)
            if o != b:
                afters[m] = o
                rews[m] = r
                m += 1
        if m == 0:
            return score, n
        j = np.random.randint(m)
        score += rews[j]
        n += 1
        b = bb.spawn(afters[j])


@njit(cache=False, parallel=True)
def random_games_batch(n_games, fast):
    scores = np.zeros(n_games)
    lengths = np.zeros(n_games, dtype=np.int64)
    for g in prange(n_games):
        if fast:
            s, n = random_game_fast()
        else:
            s, n = random_game_bb()
        scores[g] = s
        lengths[g] = n
    return scores, lengths


# ----------------------------------------------------------------------------- n-tuple TD replica
# Minimal copy of ntuple.play_and_learn / train_block (lam = 0, no control variate, no restart
# pool) built on the fast primitives, to measure end-to-end training throughput.
@njit(cache=False)
def g_value_4x6(w, s):
    best = 0.0
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + value_4x6(w, o)
            if not found or v > best:
                best = v
                found = True
    return best


@njit(cache=False)
def best_action_4x6(w, s):
    best = -1e300
    best_a = -1
    first = -1
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            if first < 0:
                first = a
            v = r + value_4x6(w, o)
            if v > best:
                best = v
                best_a = a
    if best_a < 0:
        return first
    return best_a


@njit(cache=False)
def cet_target_4x6(w, after, K):
    cells = np.zeros(16, dtype=np.int64)
    e = 0
    for i in range(16):
        if ((after >> U(4 * i)) & NIB) == U(0):
            cells[e] = i
            e += 1
    if e == 0:
        return 0.0
    m = e
    if e > K:
        for j in range(K):
            r = j + np.random.randint(e - j)
            t = cells[j]
            cells[j] = cells[r]
            cells[r] = t
        m = K
    tot = 0.0
    for j in range(m):
        sh = U(4 * cells[j])
        tot += bb.P_TWO * g_value_4x6(w, after | (U(1) << sh))
        tot += bb.P_FOUR * g_value_4x6(w, after | (U(2) << sh))
    return tot / m


@njit(cache=False)
def train_block_4x6(w, n_episodes, alpha, K, buf_after, buf_next):
    """Greedy episodes, then backward TD(0) updates (K = 0 sampled, K >= 1 K-cell CET)."""
    cap = buf_after.shape[0]
    total_moves = 0
    for ep in range(n_episodes):
        s = initial_board()
        T = 0
        while True:
            if is_terminal(s):
                break
            a = best_action_4x6(w, s)
            after, r = bb.move(s, a)
            nxt = spawn(after)
            if T < cap:
                buf_after[T] = after
                buf_next[T] = nxt
            T += 1
            s = nxt
        Tm = min(T, cap)
        for t in range(Tm - 1, -1, -1):
            after = buf_after[t]
            if K == 0:
                target = g_value_4x6(w, buf_next[t])
            else:
                target = cet_target_4x6(w, after, K)
            update_4x6(w, after, alpha * (target - value_4x6(w, after)))
        total_moves += T
    return total_moves
