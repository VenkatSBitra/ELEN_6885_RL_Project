"""Fast 2048 game engine on 64-bit bitboards (numba).

Board layout
------------
A board is a ``uint64`` holding 16 nibbles. Cell ``(r, c)`` (row-major index ``i = 4 r + c``)
is stored at bits ``[4 i, 4 i + 4)``; the nibble is the tile exponent (0 = empty, k = tile 2**k).
Tiles are capped at exponent 15 (32768): two 32768 tiles do not merge (standard bitboard
convention; irrelevant at the scores reached in this study).

Actions: 0 = up, 1 = right, 2 = down, 3 = left.

Transition structure (used by Chance-Exact Targets)
----------------------------------------------------
    s --(deterministic move a)--> afterstate as, reward r --(random spawn)--> s'
The spawn puts a 2 (p = 1 - P_FOUR) or a 4 (p = P_FOUR) on a uniformly random empty cell, so the
chance node of an afterstate with E empty cells has exactly 2E <= 30 outcomes.

P_FOUR is 0.1 in the standard game. It can be changed per process with the environment
variable G2048_P4 (spawn-ratio study); see g2048/__init__.py for the matching compile cache.

G2048_SPAWN=hash (stochasticity study) replaces the uniformly random spawn cell by a deterministic
hash of the afterstate, so the chance node keeps only the tile-value outcome (2 children). Every
routine that enumerates spawns must go through ``spawn_cells`` / ``chance_children`` or branch on
DET_CELL. The initial board stays random, so evaluation still averages over starts.
"""

from __future__ import annotations

import os

import numpy as np
from numba import njit

U64 = np.uint64
ROW_MASK = np.uint64(0xFFFF)
NIB = np.uint64(0xF)
MAX_CHILDREN = 30
N_ACTIONS = 4
P_FOUR = float(os.environ.get("G2048_P4", "0.1"))
P_TWO = 1.0 - P_FOUR
assert 0.0 <= P_FOUR <= 1.0, "G2048_P4 must lie in [0, 1]"
SPAWN_MODE = os.environ.get("G2048_SPAWN", "random")
assert SPAWN_MODE in ("random", "hash"), "G2048_SPAWN must be 'random' or 'hash'"
DET_CELL = SPAWN_MODE == "hash"


# --------------------------------------------------------------------------------------
# Row tables
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _slide_left(line):
    """Slide a 4-cell line (exponents) toward index 0. Returns (new_line, reward)."""
    out = np.zeros(4, dtype=np.int64)
    tiles = np.zeros(4, dtype=np.int64)
    n = 0
    for i in range(4):
        if line[i] != 0:
            tiles[n] = line[i]
            n += 1
    reward = 0
    i = 0
    k = 0
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1] and tiles[i] != 15:
            out[k] = tiles[i] + 1
            reward += 1 << (tiles[i] + 1)
            i += 2
        else:
            out[k] = tiles[i]
            i += 1
        k += 1
    return out, reward


@njit(cache=True)
def _build_row_tables():
    left = np.zeros(65536, dtype=np.uint64)
    right = np.zeros(65536, dtype=np.uint64)
    rew_left = np.zeros(65536, dtype=np.float64)
    rew_right = np.zeros(65536, dtype=np.float64)
    line = np.zeros(4, dtype=np.int64)
    rev = np.zeros(4, dtype=np.int64)
    for row in range(65536):
        for c in range(4):
            line[c] = (row >> (4 * c)) & 0xF
            rev[c] = (row >> (4 * (3 - c))) & 0xF
        out, r = _slide_left(line)
        v = 0
        for c in range(4):
            v |= out[c] << (4 * c)
        left[row] = np.uint64(v)
        rew_left[row] = r
        out2, r2 = _slide_left(rev)
        v2 = 0
        for c in range(4):
            v2 |= out2[c] << (4 * (3 - c))
        right[row] = np.uint64(v2)
        rew_right[row] = r2
    return left, right, rew_left, rew_right


ROW_LEFT, ROW_RIGHT, REW_LEFT, REW_RIGHT = _build_row_tables()


# --------------------------------------------------------------------------------------
# Core board ops
# --------------------------------------------------------------------------------------
@njit(cache=True)
def transpose(x):
    a1 = x & np.uint64(0xF0F00F0FF0F00F0F)
    a2 = x & np.uint64(0x0000F0F00000F0F0)
    a3 = x & np.uint64(0x0F0F00000F0F0000)
    a = a1 | (a2 << np.uint64(12)) | (a3 >> np.uint64(12))
    b1 = a & np.uint64(0xFF00FF0000FF00FF)
    b2 = a & np.uint64(0x00FF00FF00000000)
    b3 = a & np.uint64(0x00000000FF00FF00)
    return b1 | (b2 >> np.uint64(24)) | (b3 << np.uint64(24))


@njit(cache=True)
def _rows_apply(b, table, rew):
    out = np.uint64(0)
    reward = 0.0
    for r in range(4):
        sh = np.uint64(16 * r)
        row = (b >> sh) & ROW_MASK
        out |= table[row] << sh
        reward += rew[row]
    return out, reward


@njit(cache=True)
def move(b, a):
    """Apply action a to board b. Returns (afterstate, reward). Illegal move => afterstate == b."""
    if a == 3:
        return _rows_apply(b, ROW_LEFT, REW_LEFT)
    if a == 1:
        return _rows_apply(b, ROW_RIGHT, REW_RIGHT)
    t = transpose(b)
    if a == 0:
        o, r = _rows_apply(t, ROW_LEFT, REW_LEFT)
    else:
        o, r = _rows_apply(t, ROW_RIGHT, REW_RIGHT)
    return transpose(o), r


@njit(cache=True)
def get_cell(b, i):
    return np.int64((b >> np.uint64(4 * i)) & NIB)


@njit(cache=True)
def count_empty(b):
    n = 0
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & NIB) == 0:
            n += 1
    return n


@njit(cache=True)
def max_exponent(b):
    m = 0
    for i in range(16):
        v = np.int64((b >> np.uint64(4 * i)) & NIB)
        if v > m:
            m = v
    return m


@njit(cache=True)
def legal_mask(b):
    m = np.zeros(4, dtype=np.bool_)
    for a in range(4):
        o, _ = move(b, a)
        m[a] = o != b
    return m


@njit(cache=True)
def is_terminal(b):
    for a in range(4):
        o, _ = move(b, a)
        if o != b:
            return False
    return True


# --------------------------------------------------------------------------------------
# Randomness (numba has its own per-thread RNG; seed it explicitly)
# --------------------------------------------------------------------------------------
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def _mix64(x):
    """splitmix64 finaliser: a fixed, well-scrambled function of the board."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def hash_cell(after):
    """The deterministic spawn cell of ``after`` (DET_CELL), or -1 if it is full. Allocation-free,
    so it is safe inside recursive (cached) search code."""
    e = count_empty(after)
    if e == 0:
        return -1
    k = np.int64(_mix64(after) % np.uint64(e))
    j = 0
    for i in range(16):
        if ((after >> np.uint64(4 * i)) & NIB) == 0:
            if j == k:
                return i
            j += 1
    return -1


@njit(cache=True)
def spawn_cells(after, cells):
    """Fill cells[:n] with the cells a spawn can occupy and return n (0 if the board is full):
    every empty cell (standard game) or the single hashed cell (DET_CELL)."""
    e = 0
    for i in range(16):
        if ((after >> np.uint64(4 * i)) & NIB) == 0:
            cells[e] = i
            e += 1
    if DET_CELL and e > 0:
        cells[0] = cells[np.int64(_mix64(after) % np.uint64(e))]
        return 1
    return e


@njit(cache=True)
def spawn(b):
    """Place a 2 (p = P_TWO) or 4 (p = P_FOUR) on a uniformly random (DET_CELL: hashed) empty cell."""
    n = count_empty(b)
    if n == 0:
        return b
    if DET_CELL:
        k = np.int64(_mix64(b) % np.uint64(n))
    else:
        k = np.random.randint(n)
    tile = np.uint64(1) if np.random.random() < P_TWO else np.uint64(2)
    j = 0
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & NIB) == 0:
            if j == k:
                return b | (tile << np.uint64(4 * i))
            j += 1
    return b


@njit(cache=True)
def _spawn_random(b):
    n = count_empty(b)
    k = np.random.randint(n)
    tile = np.uint64(1) if np.random.random() < P_TWO else np.uint64(2)
    j = 0
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & NIB) == 0:
            if j == k:
                return b | (tile << np.uint64(4 * i))
            j += 1
    return b


@njit(cache=True)
def initial_board():
    """Two random tiles on random cells (random even when DET_CELL, so games differ by start)."""
    return _spawn_random(_spawn_random(np.uint64(0)))


# --------------------------------------------------------------------------------------
# Chance-node enumeration (the heart of Chance-Exact Targets)
# --------------------------------------------------------------------------------------
@njit(cache=True)
def chance_children(after, children, probs):
    """Fill ``children[:n]`` / ``probs[:n]`` with every spawn outcome of ``after``; return n.

    Outcome order: for each empty cell (ascending index) the 2-tile outcome then the 4-tile.
    Probabilities sum to 1 whenever the afterstate has at least one empty cell.
    """
    if DET_CELL:
        c = hash_cell(after)
        if c < 0:
            return 0
        sh = np.uint64(4 * c)
        children[0] = after | (np.uint64(1) << sh)
        probs[0] = P_TWO
        children[1] = after | (np.uint64(2) << sh)
        probs[1] = P_FOUR
        return 2
    e = count_empty(after)
    if e == 0:
        return 0
    p2 = P_TWO / e
    p4 = P_FOUR / e
    n = 0
    for i in range(16):
        sh = np.uint64(4 * i)
        if ((after >> sh) & NIB) == 0:
            children[n] = after | (np.uint64(1) << sh)
            probs[n] = p2
            children[n + 1] = after | (np.uint64(2) << sh)
            probs[n + 1] = p4
            n += 2
    return n


@njit(cache=True)
def chance_children_batch(afters):
    """Vectorised enumeration: returns children[B,30] (uint64), probs[B,30] (f32), n[B]."""
    B = afters.shape[0]
    children = np.zeros((B, MAX_CHILDREN), dtype=np.uint64)
    probs = np.zeros((B, MAX_CHILDREN), dtype=np.float32)
    counts = np.zeros(B, dtype=np.int64)
    tmp_c = np.zeros(MAX_CHILDREN, dtype=np.uint64)
    tmp_p = np.zeros(MAX_CHILDREN, dtype=np.float64)
    for b in range(B):
        n = chance_children(afters[b], tmp_c, tmp_p)
        counts[b] = n
        for j in range(n):
            children[b, j] = tmp_c[j]
            probs[b, j] = tmp_p[j]
    return children, probs, counts


# --------------------------------------------------------------------------------------
# Batched helpers
# --------------------------------------------------------------------------------------
@njit(cache=True)
def all_moves_batch(boards):
    """For boards[N] return afterstates[N,4], rewards[N,4] (f32), legal[N,4]."""
    N = boards.shape[0]
    afters = np.zeros((N, 4), dtype=np.uint64)
    rewards = np.zeros((N, 4), dtype=np.float32)
    legal = np.zeros((N, 4), dtype=np.bool_)
    for i in range(N):
        b = boards[i]
        for a in range(4):
            o, r = move(b, a)
            afters[i, a] = o
            rewards[i, a] = r
            legal[i, a] = o != b
    return afters, rewards, legal


@njit(cache=True)
def legal_mask_batch(boards):
    N = boards.shape[0]
    out = np.zeros((N, 4), dtype=np.bool_)
    for i in range(N):
        b = boards[i]
        for a in range(4):
            o, _ = move(b, a)
            out[i, a] = o != b
    return out


@njit(cache=True)
def exponents_batch(boards):
    """boards[N] -> int8 exponents[N,16] (row-major cells)."""
    N = boards.shape[0]
    out = np.zeros((N, 16), dtype=np.int8)
    for n in range(N):
        b = boards[n]
        for i in range(16):
            out[n, i] = (b >> np.uint64(4 * i)) & NIB
    return out


@njit(cache=True)
def max_exponent_batch(boards):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in range(N):
        out[n] = max_exponent(boards[n])
    return out


def board_from_grid(grid) -> np.uint64:
    """Build a board from a 4x4 list of tile *values* (0, 2, 4, ...). For tests/debugging."""
    b = 0
    for r in range(4):
        for c in range(4):
            v = int(grid[r][c])
            e = 0 if v == 0 else int(np.log2(v))
            b |= e << (4 * (4 * r + c))
    return np.uint64(b)


def board_to_grid(b) -> np.ndarray:
    b = int(b)
    g = np.zeros((4, 4), dtype=np.int64)
    for i in range(16):
        e = (b >> (4 * i)) & 0xF
        g[i // 4, i % 4] = 0 if e == 0 else 1 << e
    return g
