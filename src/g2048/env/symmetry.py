"""The 8 symmetries (dihedral group D4) of the 2048 board.

For a symmetry T we store
  * ``DEST[T, i]``   : destination cell of source cell i  (new[DEST[T,i]] = old[i])
  * ``SRC[T, j]``    : source cell of destination cell j  (new[j] = old[SRC[T,j]])
  * ``ACT[T, a]``    : action a on the original board corresponds to ACT[T,a] on T(board), i.e.
                       move(T(s), ACT[T,a]) == T(move(s, a)) with identical reward.
"""

from __future__ import annotations

import numpy as np
from numba import njit

N_SYM = 8

# (r, c) -> (r', c') on a 4x4 grid
_MAPS = [
    lambda r, c: (r, c),  # identity
    lambda r, c: (c, 3 - r),  # rot90 clockwise
    lambda r, c: (3 - r, 3 - c),  # rot180
    lambda r, c: (3 - c, r),  # rot270 clockwise
    lambda r, c: (r, 3 - c),  # mirror left-right
    lambda r, c: (3 - r, c),  # mirror up-down
    lambda r, c: (c, r),  # transpose
    lambda r, c: (3 - c, 3 - r),  # anti-transpose
]

# action -> (dr, dc)
_DIRS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
_DIR_TO_ACT = {v: k for k, v in _DIRS.items()}


def _build():
    dest = np.zeros((N_SYM, 16), dtype=np.int64)
    src = np.zeros((N_SYM, 16), dtype=np.int64)
    act = np.zeros((N_SYM, 4), dtype=np.int64)
    for t, f in enumerate(_MAPS):
        for i in range(16):
            r, c = divmod(i, 4)
            r2, c2 = f(r, c)
            j = 4 * r2 + c2
            dest[t, i] = j
            src[t, j] = i
        # linear part acting on direction vectors: f(p + d) - f(p) using a centre-ish point
        for a, (dr, dc) in _DIRS.items():
            r0, c0 = 1, 1
            p0 = f(r0, c0)
            p1 = f(r0 + dr, c0 + dc)
            act[t, a] = _DIR_TO_ACT[(p1[0] - p0[0], p1[1] - p0[1])]
    return dest, src, act


DEST, SRC, ACT = _build()
# inverse action map: original action for transformed action
ACT_INV = np.argsort(ACT, axis=1)


@njit(cache=True)
def transform_board(b, dest_row):
    out = np.uint64(0)
    for i in range(16):
        v = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        out |= v << np.uint64(4 * dest_row[i])
    return out


@njit(cache=True)
def transform_boards(boards, dest_row):
    out = np.empty_like(boards)
    for n in range(boards.shape[0]):
        out[n] = transform_board(boards[n], dest_row)
    return out


@njit(cache=True)
def transform_boards_per_item(boards, syms, dest):
    """boards[N, ...flattened K] with one symmetry index per row N."""
    N, K = boards.shape
    out = np.empty_like(boards)
    for n in range(N):
        d = dest[syms[n]]
        for k in range(K):
            out[n, k] = transform_board(boards[n, k], d)
    return out
