"""Naive reference implementations of the 2048 rules, used to (i) cross-check the bitboard
engine and (ii) quantify what the bitboard representation buys (scripts/benchmark_engine.py).

All variants share the engine's conventions: boards hold tile *exponents* (0 = empty), actions
0 = up, 1 = right, 2 = down, 3 = left, the reward is the sum of merged tile values, and
exponent-15 tiles (32768) do not merge (the bitboard cap).

  * pure Python : list-of-lists 4x4 grid (the textbook implementation)
  * NumPy       : one 4x4 int8 array per board, ``np.rot90`` so every move becomes "left"
  * numba array : the same 4x4 int8 array logic compiled with numba (no bitboard)
"""

from __future__ import annotations

import random

import numpy as np
from numba import njit

CAP = 15


# ----------------------------------------------------------------------------- pure Python
def py_slide_left(row):
    tiles = [x for x in row if x]
    out = []
    reward = 0
    i = 0
    n = len(tiles)
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1] and tiles[i] != CAP:
            out.append(tiles[i] + 1)
            reward += 1 << (tiles[i] + 1)
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (4 - len(out)), reward


def py_move(grid, a):
    """grid: list of 4 rows (lists of exponents). Returns (new_grid, reward)."""
    if a == 3:
        lines = grid
    elif a == 1:
        lines = [r[::-1] for r in grid]
    elif a == 0:
        lines = [list(c) for c in zip(*grid)]
    else:
        lines = [list(c)[::-1] for c in zip(*grid)]
    new = []
    rew = 0
    for line in lines:
        o, x = py_slide_left(line)
        new.append(o)
        rew += x
    if a == 3:
        out = new
    elif a == 1:
        out = [r[::-1] for r in new]
    elif a == 0:
        out = [list(c) for c in zip(*new)]
    else:
        out = [list(c) for c in zip(*[r[::-1] for r in new])]
    return out, rew


def py_legal(grid):
    return [py_move(grid, a)[0] != grid for a in range(4)]


def py_spawn(grid, rng: random.Random):
    empty = [(r, c) for r in range(4) for c in range(4) if grid[r][c] == 0]
    if not empty:
        return grid
    r, c = empty[rng.randrange(len(empty))]
    grid = [row[:] for row in grid]
    grid[r][c] = 1 if rng.random() < 0.9 else 2
    return grid


def py_random_game(rng: random.Random):
    """Uniformly random legal play to the end. Returns (score, moves)."""
    g = py_spawn(py_spawn([[0] * 4 for _ in range(4)], rng), rng)
    score = 0
    n = 0
    while True:
        moves = [(a, *py_move(g, a)) for a in range(4)]
        legal = [(o, r) for a, o, r in moves if o != g]
        if not legal:
            return score, n
        o, r = legal[rng.randrange(len(legal))]
        score += r
        n += 1
        g = py_spawn(o, rng)


# ----------------------------------------------------------------------------- NumPy
_ROT = {3: 0, 0: 1, 1: 2, 2: 3}  # np.rot90 count that turns action a into "left"


def np_slide_left(row):
    tiles = row[row != 0]
    out = np.zeros(4, dtype=np.int8)
    reward = 0
    i = k = 0
    n = len(tiles)
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1] and tiles[i] != CAP:
            out[k] = tiles[i] + 1
            reward += 1 << (int(tiles[i]) + 1)
            i += 2
        else:
            out[k] = tiles[i]
            i += 1
        k += 1
    return out, reward


def np_move(grid: np.ndarray, a: int):
    """grid: (4,4) int8 exponents. Returns (new_grid, reward)."""
    k = _ROT[a]
    g = np.rot90(grid, k)
    new = np.empty_like(g)
    rew = 0
    for r in range(4):
        new[r], x = np_slide_left(g[r])
        rew += x
    return np.ascontiguousarray(np.rot90(new, -k)), rew


def np_spawn(grid: np.ndarray, rng: np.random.Generator):
    empty = np.flatnonzero(grid.ravel() == 0)
    if len(empty) == 0:
        return grid
    g = grid.copy()
    g.ravel()[empty[rng.integers(len(empty))]] = 1 if rng.random() < 0.9 else 2
    return g


def np_random_game(rng: np.random.Generator):
    g = np_spawn(np_spawn(np.zeros((4, 4), np.int8), rng), rng)
    score = 0
    n = 0
    while True:
        legal = []
        for a in range(4):
            o, r = np_move(g, a)
            if not np.array_equal(o, g):
                legal.append((o, r))
        if not legal:
            return score, n
        o, r = legal[rng.integers(len(legal))]
        score += r
        n += 1
        g = np_spawn(o, rng)


# ----------------------------------------------------------------------------- numba on arrays
@njit(cache=True)
def _line_cell(a, line, pos):
    """Flat cell index of position ``pos`` (0 = the side tiles move toward) on ``line``."""
    if a == 3:  # left: rows, from column 0
        return 4 * line + pos
    if a == 1:  # right: rows, from column 3
        return 4 * line + 3 - pos
    if a == 0:  # up: columns, from row 0
        return 4 * pos + line
    return 4 * (3 - pos) + line  # down


@njit(cache=True)
def nb_move(grid, a):
    """grid: flat (16,) int8 exponents (row-major). Returns (new_grid, reward)."""
    out = np.zeros(16, dtype=np.int8)
    tiles = np.zeros(4, dtype=np.int8)
    reward = 0
    for line in range(4):
        n = 0
        for pos in range(4):
            v = grid[_line_cell(a, line, pos)]
            if v != 0:
                tiles[n] = v
                n += 1
        i = 0
        k = 0
        while i < n:
            if i + 1 < n and tiles[i] == tiles[i + 1] and tiles[i] != CAP:
                out[_line_cell(a, line, k)] = tiles[i] + 1
                reward += 1 << (tiles[i] + 1)
                i += 2
            else:
                out[_line_cell(a, line, k)] = tiles[i]
                i += 1
            k += 1
    return out, reward


@njit(cache=True)
def nb_same(x, y):
    for i in range(16):
        if x[i] != y[i]:
            return False
    return True


@njit(cache=True)
def nb_legal(grid):
    m = np.zeros(4, dtype=np.bool_)
    for a in range(4):
        o, _ = nb_move(grid, a)
        m[a] = not nb_same(o, grid)
    return m


@njit(cache=True)
def nb_count_empty(grid):
    n = 0
    for i in range(16):
        if grid[i] == 0:
            n += 1
    return n


@njit(cache=True)
def nb_spawn(grid):
    n = nb_count_empty(grid)
    if n == 0:
        return grid
    k = np.random.randint(n)
    tile = 1 if np.random.random() < 0.9 else 2
    out = grid.copy()
    j = 0
    for i in range(16):
        if grid[i] == 0:
            if j == k:
                out[i] = tile
                return out
            j += 1
    return out


@njit(cache=True)
def nb_random_game():
    g = nb_spawn(nb_spawn(np.zeros(16, dtype=np.int8)))
    score = 0
    n = 0
    afters = np.zeros((4, 16), dtype=np.int8)
    rews = np.zeros(4, dtype=np.int64)
    idx = np.zeros(4, dtype=np.int64)
    while True:
        m = 0
        for a in range(4):
            o, r = nb_move(g, a)
            if not nb_same(o, g):
                afters[m] = o
                rews[m] = r
                idx[m] = a
                m += 1
        if m == 0:
            return score, n
        j = np.random.randint(m)
        score += rews[j]
        n += 1
        g = nb_spawn(afters[j].copy())


# ----------------------------------------------------------------------------- conversions
def board_to_exps(b) -> list:
    b = int(b)
    return [(b >> (4 * i)) & 0xF for i in range(16)]


def exps_to_board(e) -> np.uint64:
    v = 0
    for i, x in enumerate(e):
        v |= int(x) << (4 * i)
    return np.uint64(v)


def board_to_grid_list(b):
    e = board_to_exps(b)
    return [e[4 * r : 4 * r + 4] for r in range(4)]


def grid_list_to_board(g):
    return exps_to_board([x for row in g for x in row])
