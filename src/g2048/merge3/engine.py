"""merge3: a Threes-style sliding-merge game on 64-bit bitboards (numba), for the generalisation study.

Mechanics follow the ruleset of the game *Threes* (Sirvo, 2014) as commonly documented for AI research;
this is a headless research environment implementing the mechanics only.

Board and tile codes
--------------------
16 cells, row-major index i = 4 r + c stored in nibble [4 i, 4 i + 4) of a uint64 (same layout as the 2048
engine, so the n-tuple code and the 8 D4 isomorphisms apply unchanged; the rules are D4-symmetric).
Cell code 0 = empty, 1 = tile 1, 2 = tile 2, c >= 3 = tile 3 * 2^(c-3)  (3, 6, 12, ..., 12288 at c = 15).

Actions: 0 = up, 1 = right, 2 = down, 3 = left (as in the 2048 engine).

Move rule (one step per move)
-----------------------------
Every line (row for left/right, column for up/down) is processed toward the wall independently. Scanning
from the wall side, the first tile at distance 1..3 from the wall that can enter the next cell toward the wall
moves one step -- into an empty cell, or merging: 1 + 2 = 3 (either order), equal tiles >= 3 double (code + 1;
two 12288s do not merge) -- and every tile behind it shifts one step as well. At most one shift/merge per
line. A move is legal iff at least one line changes ("moved" lines).

Chance step
-----------
After a legal move, the hinted next tile is inserted in the trailing (far-from-wall) cell of a uniformly
random moved line (that cell is always empty after a shift). Then the next hint is drawn:
  * with probability 1/21, if the board's max tile is >= 48, a bonus tile (hint class "bonus"); its value is
    drawn at insertion time uniformly from {6, 12, ..., max/8} of the afterstate's max tile; the deck is not
    consumed;
  * otherwise the next card of a shuffled deck of 12 (four each of 1, 2, 3), refilled when empty.
The agent sees the hint class h in {0: tile 1, 1: tile 2, 2: tile 3, 3: bonus}.

Start: a fresh deck, 9 tiles drawn from it on 9 distinct random cells, then the first hint.
Score: sum over tiles v >= 3 of 3^(log2(v / 3) + 1) (code c >= 3 scores 3^(c-2)). Rewards: a move earns the
score change of the slide (merges); the chance step earns the inserted tile's score. Their sum over a game
is final score - initial score. Game over when no move is legal.

Afterstate structure (for chance-exact targets): s --move a--> afterstate (board, moved-line mask, hint h,
deck counts) --chance: line x inserted value (bonus) x next hint--> s'.
"""

from __future__ import annotations

import numpy as np
from numba import njit

ROW_MASK = np.uint64(0xFFFF)
NIB = np.uint64(0xF)
BONUS = 3
P_BONUS = 1.0 / 21.0
BONUS_MIN_CODE = 7  # max tile >= 48 enables bonus tiles
TILE_VALUE = np.array([0, 1, 2] + [3 * 2 ** (c - 3) for c in range(3, 16)], dtype=np.int64)
TILE_SCORE = np.array([0.0, 0.0, 0.0] + [3.0 ** (c - 2) for c in range(3, 16)], dtype=np.float64)


# ------------------------------------------------------------------------------------------ row tables
@njit(cache=True)
def _can_merge(a, b):
    """Can tile b (behind) enter the cell holding a (toward the wall)?"""
    if a == 0:
        return True
    if (a == 1 and b == 2) or (a == 2 and b == 1):
        return True
    return a >= 3 and a == b and a < 15


@njit(cache=True)
def _slide_line(line):
    """Slide a 4-cell line toward index 0 (one step). Returns (new line, moved, score delta)."""
    out = line.copy()
    for i in range(1, 4):
        t = out[i]
        if t == 0:
            continue
        a = out[i - 1]
        if _can_merge(a, t):
            if a == 0:
                out[i - 1] = t
            elif a + t == 3:
                out[i - 1] = 3
            else:
                out[i - 1] = a + 1
            for k in range(i + 1, 4):
                out[k - 1] = out[k]
            out[3] = 0
            ds = 0.0
            for k in range(4):
                ds += TILE_SCORE[out[k]] - TILE_SCORE[line[k]]
            return out, True, ds
    return out, False, 0.0


@njit(cache=True)
def _build_row_tables():
    left = np.zeros(65536, dtype=np.uint64)
    right = np.zeros(65536, dtype=np.uint64)
    rew_left = np.zeros(65536, dtype=np.float64)
    rew_right = np.zeros(65536, dtype=np.float64)
    mov_left = np.zeros(65536, dtype=np.bool_)
    mov_right = np.zeros(65536, dtype=np.bool_)
    line = np.zeros(4, dtype=np.int64)
    rev = np.zeros(4, dtype=np.int64)
    for row in range(65536):
        for c in range(4):
            line[c] = (row >> (4 * c)) & 0xF
            rev[c] = (row >> (4 * (3 - c))) & 0xF
        out, mv, ds = _slide_line(line)
        v = 0
        for c in range(4):
            v |= out[c] << (4 * c)
        left[row] = np.uint64(v)
        rew_left[row] = ds
        mov_left[row] = mv
        out2, mv2, ds2 = _slide_line(rev)
        v2 = 0
        for c in range(4):
            v2 |= out2[c] << (4 * (3 - c))
        right[row] = np.uint64(v2)
        rew_right[row] = ds2
        mov_right[row] = mv2
    return left, right, rew_left, rew_right, mov_left, mov_right


ROW_LEFT, ROW_RIGHT, REW_LEFT, REW_RIGHT, MOV_LEFT, MOV_RIGHT = _build_row_tables()


# ------------------------------------------------------------------------------------------ board ops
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
def _rows_apply(b, table, rew, mov):
    out = np.uint64(0)
    reward = 0.0
    mask = 0
    for r in range(4):
        sh = np.uint64(16 * r)
        row = (b >> sh) & ROW_MASK
        out |= table[row] << sh
        reward += rew[row]
        if mov[row]:
            mask |= 1 << r
    return out, reward, mask


@njit(cache=True)
def move(b, a):
    """Apply action a. Returns (afterstate, slide reward, moved-line mask); mask == 0 <=> illegal.
    Bit j of the mask is row j (left/right) or column j (up/down)."""
    if a == 3:
        return _rows_apply(b, ROW_LEFT, REW_LEFT, MOV_LEFT)
    if a == 1:
        return _rows_apply(b, ROW_RIGHT, REW_RIGHT, MOV_RIGHT)
    t = transpose(b)
    if a == 0:
        o, r, m = _rows_apply(t, ROW_LEFT, REW_LEFT, MOV_LEFT)
    else:
        o, r, m = _rows_apply(t, ROW_RIGHT, REW_RIGHT, MOV_RIGHT)
    return transpose(o), r, m


@njit(cache=True)
def trailing_cell(a, j):
    """Cell where the new tile enters line j after move a (the cell farthest from the wall)."""
    if a == 3:
        return 4 * j + 3
    if a == 1:
        return 4 * j
    if a == 0:
        return 12 + j
    return j


@njit(cache=True)
def count_empty(b):
    n = 0
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & NIB) == 0:
            n += 1
    return n


@njit(cache=True)
def max_code(b):
    m = 0
    for i in range(16):
        v = np.int64((b >> np.uint64(4 * i)) & NIB)
        if v > m:
            m = v
    return m


@njit(cache=True)
def board_score(b):
    s = 0.0
    for i in range(16):
        s += TILE_SCORE[np.int64((b >> np.uint64(4 * i)) & NIB)]
    return s


@njit(cache=True)
def is_terminal(b):
    for a in range(4):
        _, _, m = move(b, a)
        if m != 0:
            return False
    return True


@njit(cache=True)
def legal_mask(b):
    out = np.zeros(4, dtype=np.bool_)
    for a in range(4):
        _, _, m = move(b, a)
        out[a] = m != 0
    return out


@njit(cache=True)
def popcount4(m):
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)


@njit(cache=True)
def nth_line(m, k):
    """index of the k-th set bit of the 4-bit mask m."""
    j = 0
    for i in range(4):
        if (m >> i) & 1:
            if j == k:
                return i
            j += 1
    return -1


# ------------------------------------------------------------------------------------------ randomness
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def bonus_range(after):
    """(lo, hi) codes of the bonus tiles available on this afterstate (6 .. max/8); lo > hi if none."""
    return 4, max_code(after) - 3


@njit(cache=True)
def draw_hint(board, deck):
    """Draw the next hint class given the board it will be drawn on; consumes a deck card unless bonus."""
    if max_code(board) >= BONUS_MIN_CODE and np.random.random() < P_BONUS:
        return BONUS
    n = deck[0] + deck[1] + deck[2]
    if n == 0:
        deck[0] = 4
        deck[1] = 4
        deck[2] = 4
        n = 12
    u = np.random.randint(n)
    if u < deck[0]:
        c = 0
    elif u < deck[0] + deck[1]:
        c = 1
    else:
        c = 2
    deck[c] -= 1
    return c


@njit(cache=True)
def insert_code(after, h):
    if h < 3:
        return h + 1
    lo, hi = bonus_range(after)
    if hi < lo:  # unreachable in play (bonus needs max >= 48); keep the smallest bonus tile
        return lo
    return lo + np.random.randint(hi - lo + 1)


@njit(cache=True)
def chance(after, a, mask, h, deck):
    """Sample the chance step from an afterstate. Returns (s', line j, inserted code, next hint, insert reward);
    deck is advanced."""
    j = nth_line(mask, np.random.randint(popcount4(mask)))
    code = insert_code(after, h)
    s2 = after | (np.uint64(code) << np.uint64(4 * trailing_cell(a, j)))
    h2 = draw_hint(s2, deck)
    return s2, j, code, h2, TILE_SCORE[code]


@njit(cache=True)
def initial_state(deck):
    """Fresh deck, 9 deck tiles on random distinct cells, then the first hint. Returns (board, hint)."""
    deck[0] = 4
    deck[1] = 4
    deck[2] = 4
    cells = np.arange(16)
    for i in range(15, 0, -1):  # Fisher-Yates
        k = np.random.randint(i + 1)
        tmp = cells[i]
        cells[i] = cells[k]
        cells[k] = tmp
    b = np.uint64(0)
    for i in range(9):
        c = draw_hint(np.uint64(0), deck)  # empty board: never a bonus
        b |= np.uint64(c + 1) << np.uint64(4 * cells[i])
    return b, draw_hint(b, deck)


# ------------------------------------------------------------------------------------------ helpers (python)
def decode(b) -> list[list[int]]:
    """Board as 4x4 nested list of tile values."""
    b = int(b)
    return [[int(TILE_VALUE[(b >> (4 * (4 * r + c))) & 0xF]) for c in range(4)] for r in range(4)]


def encode(rows) -> np.uint64:
    inv = {int(v): c for c, v in enumerate(TILE_VALUE)}
    x = 0
    for r in range(4):
        for c in range(4):
            x |= inv[int(rows[r][c])] << (4 * (4 * r + c))
    return np.uint64(x)
