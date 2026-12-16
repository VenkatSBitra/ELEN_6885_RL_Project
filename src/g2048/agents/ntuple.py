"""n-tuple network + afterstate TD(0) (Szubert & Jaskowski 2014; Yeh et al. 2016 4x6-tuples).

The classical reference learner of the study. Values live on afterstates:
    V(as) = sum_{p, sym} w_p[ index of pattern p in the sym-transformed board ]
Greedy play:  a* = argmax_a [ R(s,a) + V(M(s,a)) ].

Targets (both recomputed with the current weights at update time, so the two variants differ
*only* in how the spawn is handled):
    sampled : V(as_t) <- g(s_{t+1})                   (the realised successor)
    CET     : V(as_t) <- sum_c p_c g(c),  c in C(as_t)
with g(s) = max_a legal [R(s,a) + V(M(s,a))] and g(terminal) = 0.
Updates are applied backwards over each finished episode (as in TDL2048).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..env import bitboard as bb
from ..env import symmetry as sym

# Yeh et al. (2016) 4x6-tuple network (cells are row-major indices 0..15)
PATTERNS_4x6 = np.array(
    [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]], dtype=np.int64
)
# 8x6-tuple set of the TDL2048+ framework (Matsuzaki 2016; Guei 2022): twice the features.
PATTERNS_8x6 = np.array(
    [[0, 1, 2, 4, 5, 6], [1, 2, 5, 6, 9, 13], [0, 1, 2, 3, 4, 5], [0, 1, 5, 6, 7, 10],
     [0, 1, 2, 5, 9, 10], [0, 1, 5, 9, 13, 14], [0, 1, 5, 8, 9, 13], [0, 1, 2, 4, 6, 10]], dtype=np.int64
)
# small 4-tuple network in the spirit of Szubert & Jaskowski (2014): two rows and three 2x2 squares
PATTERNS_5x4 = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [1, 2, 5, 6], [5, 6, 9, 10]], dtype=np.int64)
PATTERN_SETS = {"4x6": PATTERNS_4x6, "8x6": PATTERNS_8x6, "5x4": PATTERNS_5x4}


def build_isomorphisms(patterns: np.ndarray) -> np.ndarray:
    """ISO[p, s, k] = cell read for element k of pattern p under symmetry s."""
    P, L = patterns.shape
    iso = np.zeros((P, 8, L), dtype=np.int64)
    for p in range(P):
        for s in range(8):
            iso[p, s] = sym.DEST[s][patterns[p]]
    return iso


# ---------------------------------------------------------------- fast path for the 4x6 network
# The 8 D4 images of a bitboard are 3 bit-permutations (transpose, left-right and up-down mirror),
# and each Yeh 4x6 pattern is a contiguous nibble range of an image, so feature indices need no
# per-cell gathers. ~2x faster training than the generic path (scripts/benchmark_engine.py);
# identical up to float summation order (tests/test_variants.py).
_M24 = np.uint64(0xFFFFFF)
_M12 = np.uint64(0xFFF)
_M12H = np.uint64(0xFFF000)


@njit(cache=True, inline="always")
def _mirror_lr(x):
    return (((x & np.uint64(0x000F000F000F000F)) << np.uint64(12)) | ((x & np.uint64(0x00F000F000F000F0)) << np.uint64(4))
            | ((x & np.uint64(0x0F000F000F000F00)) >> np.uint64(4)) | ((x & np.uint64(0xF000F000F000F000)) >> np.uint64(12)))


@njit(cache=True, inline="always")
def _mirror_ud(x):
    return ((x << np.uint64(48)) | ((x & np.uint64(0x00000000FFFF0000)) << np.uint64(16))
            | ((x >> np.uint64(16)) & np.uint64(0x00000000FFFF0000)) | (x >> np.uint64(48)))


@njit(cache=True)
def value_4x6(w, b):
    t = bb.transpose(b)
    v = 0.0
    for s in range(8):
        x = t if s >= 4 else b
        if s & 2:
            x = _mirror_ud(x)
        if s & 1:
            x = _mirror_lr(x)
        y = x >> np.uint64(16)
        v += w[0, np.int64(x & _M24)]
        v += w[1, np.int64(y & _M24)]
        v += w[2, np.int64((x & _M12) | ((x >> np.uint64(4)) & _M12H))]
        v += w[3, np.int64((y & _M12) | ((y >> np.uint64(4)) & _M12H))]
    return v


@njit(cache=True)
def update_4x6(w, b, delta):
    t = bb.transpose(b)
    step = delta / 32.0
    for s in range(8):
        x = t if s >= 4 else b
        if s & 2:
            x = _mirror_ud(x)
        if s & 1:
            x = _mirror_lr(x)
        y = x >> np.uint64(16)
        w[0, np.int64(x & _M24)] += step
        w[1, np.int64(y & _M24)] += step
        w[2, np.int64((x & _M12) | ((x >> np.uint64(4)) & _M12H))] += step
        w[3, np.int64((y & _M12) | ((y >> np.uint64(4)) & _M12H))] += step


# ---------------------------------------------------------------- fast path for the 8x6 network
# Same idea as the 4x6 path: the 8 D4 images come from 3 bit-permutations, and every PATTERNS_8x6 tuple is
# 2-4 contiguous nibble runs of an image, so its feature index is a few constant shift/mask ops.
_F4 = np.uint64(0xF)
_F8 = np.uint64(0xFF)


@njit(cache=True, inline="always")
def _i8(x, p):
    """Feature index of PATTERNS_8x6[p] in image x (element k of the tuple -> bits 4k of the index)."""
    if p == 0:    # [0,1,2,4,5,6]
        return np.int64((x & _M12) | (((x >> np.uint64(16)) & _M12) << np.uint64(12)))
    if p == 1:    # [1,2,5,6,9,13]
        return np.int64(((x >> np.uint64(4)) & _F8) | (((x >> np.uint64(20)) & _F8) << np.uint64(8))
                        | (((x >> np.uint64(36)) & _F4) << np.uint64(16)) | (((x >> np.uint64(52)) & _F4) << np.uint64(20)))
    if p == 2:    # [0,1,2,3,4,5]
        return np.int64(x & _M24)
    if p == 3:    # [0,1,5,6,7,10]
        return np.int64((x & _F8) | (((x >> np.uint64(20)) & _M12) << np.uint64(8)) | (((x >> np.uint64(40)) & _F4) << np.uint64(20)))
    if p == 4:    # [0,1,2,5,9,10]
        return np.int64((x & _M12) | (((x >> np.uint64(20)) & _F4) << np.uint64(12)) | (((x >> np.uint64(36)) & _F8) << np.uint64(16)))
    if p == 5:    # [0,1,5,9,13,14]
        return np.int64((x & _F8) | (((x >> np.uint64(20)) & _F4) << np.uint64(8)) | (((x >> np.uint64(36)) & _F4) << np.uint64(12))
                        | (((x >> np.uint64(52)) & _F8) << np.uint64(16)))
    if p == 6:    # [0,1,5,8,9,13]
        return np.int64((x & _F8) | (((x >> np.uint64(20)) & _F4) << np.uint64(8)) | (((x >> np.uint64(32)) & _F8) << np.uint64(12))
                        | (((x >> np.uint64(52)) & _F4) << np.uint64(20)))
    # p == 7      # [0,1,2,4,6,10]
    return np.int64((x & _M12) | (((x >> np.uint64(16)) & _F4) << np.uint64(12)) | (((x >> np.uint64(24)) & _F4) << np.uint64(16))
                    | (((x >> np.uint64(40)) & _F4) << np.uint64(20)))


@njit(cache=True, inline="always")
def _image(b, t, s):
    x = t if s >= 4 else b
    if s & 2:
        x = _mirror_ud(x)
    if s & 1:
        x = _mirror_lr(x)
    return x


@njit(cache=True)
def value_8x6(w, b):
    t = bb.transpose(b)
    v = 0.0
    for s in range(8):
        x = _image(b, t, s)
        for p in range(8):
            v += w[p, _i8(x, p)]
    return v


@njit(cache=True)
def update_8x6(w, b, delta):
    t = bb.transpose(b)
    step = delta / 64.0
    for s in range(8):
        x = _image(b, t, s)
        for p in range(8):
            w[p, _i8(x, p)] += step


@njit(cache=True)
def update_tc_8x6(w, E, A, b, alpha, delta):
    t = bb.transpose(b)
    step = delta / 64.0
    ast = abs(step)
    for s in range(8):
        x = _image(b, t, s)
        for p in range(8):
            i = _i8(x, p)
            a_ = A[p, i]
            beta = 1.0 if a_ <= 0.0 else abs(E[p, i]) / a_
            w[p, i] += alpha * beta * step
            E[p, i] += step
            A[p, i] += ast


# --------------------------------------------------------------------------------------
# Scale-tied ("relative") tables. Optional second copy of every pattern table, indexed by the
# *relative* board: each tile's distance below the board's largest tile (empty stays empty),
#     rel(b)_i = 0 if b_i = 0 else min(m - b_i + 1, 15),   m = max exponent of b.
# rel(b) is exactly invariant to raising every tile one level (the spawn-ratio symmetry), so a
# shape learned at the 2048 stage is shared with the rarely visited 16384 stage. The flavour is
# encoded in the number of rows of w (P patterns): P = off, 2P = plain (V_abs + V_rel),
# 2P + 1 = scaled (V_abs + 2^(m-11) V_rel; last row unused), which keeps every call site unchanged.
# Updates are NLMS-normalised over the two blocks, so V(b) still moves by exactly delta.
# --------------------------------------------------------------------------------------
@njit(cache=True)
def rel_board(b):
    m = bb.max_exponent(b)
    r = np.uint64(0)
    for i in range(16):
        e = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
        if e > 0:
            d = min(m - e + 1, 15)
            r |= np.uint64(d) << np.uint64(4 * i)
    return r


# --------------------------------------------------------------------------------------
# Global features (one extra "global" row of w, after a spare row; see layout()):
#   age baseline   phi_B * B[S/2]   -- S = tile sum ("age"). A move never changes S, so B is shared by
#                  all sibling afterstates: it absorbs the decision-irrelevant stage value (R^2 = 0.74
#                  of V on our best agent) and leaves the tuples the decision-relevant residual.
#   duplicate pairs  sum_{i<j, b_i = b_j > 0} D[b_i, orbit(i, j)]  -- fragmentation sensor (orbit = D4
#                  class of the cell pair, so the feature is exactly symmetry-invariant):
#                  equal tiles that are not merged are exactly the "excess" over the binary-counter
#                  minimum popcount(S), the measured cause of death, and distant pairs are invisible
#                  to 6-cell tuples.
# Row layout by extra rows (R - P): 0 none | P rel plain | P+1 rel scaled | 2 global |
# P+2 plain+global | P+3 scaled+global (P >= 3). Global row: [0] flags (1 age, 2 pairs, 4 two-stage:
# block P:2P then holds stage-2 weights for boards with max exponent >= [1]; [2] = promoted flag).
# --------------------------------------------------------------------------------------
def _pair_orbits():
    """ORBIT[i, j]: id of the D4 orbit of the unordered cell pair {i, j} (pair geometry class)."""
    dest = sym.DEST.astype(np.int64)
    ids, orb = {}, np.zeros((16, 16), dtype=np.int64)
    for i in range(16):
        for j in range(16):
            if i != j:
                key = min(tuple(sorted((int(dest[t, i]), int(dest[t, j])))) for t in range(8))
                orb[i, j] = ids.setdefault(key, len(ids))
    return orb, len(ids)


PAIR_ORBIT, N_PAIR_ORBITS = _pair_orbits()
G_AGE_OFF = 16
G_AGE_N = 65536
G_PAIR_OFF = 100_000


@njit(cache=True)
def layout(w, iso):
    """(rel mode 0/1/2, has global row) from the number of rows of w."""
    P = iso.shape[0]
    x = w.shape[0] - P
    if x == 0:
        return 0, False
    if x == P:
        return 1, False
    if x == P + 1:
        return 2, False
    if x == 2:
        return 0, True
    if x == P + 2:
        return 1, True
    return 2, True


@njit(cache=True)
def rel_scale(w, iso, b):
    rel, _ = layout(w, iso)
    if rel == 1:
        return 1.0
    return 2.0 ** (bb.max_exponent(b) - 11)


@njit(cache=True)
def tile_sum(b):
    t = 0
    for i in range(16):
        e = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
        if e > 0:
            t += np.int64(1) << e
    return t


@njit(cache=True)
def n_dup_pairs(b):
    n = 0
    for i in range(16):
        ei = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        if ei == 0:
            continue
        for j in range(i + 1, 16):
            if ((b >> np.uint64(4 * j)) & np.uint64(0xF)) == ei:
                n += 1
    return n


@njit(cache=True)
def _pair_index(e, i, j):
    return G_PAIR_OFF + e * 64 + PAIR_ORBIT[i, j]


@njit(cache=True)
def pair_norm(b):
    """sum_k phi_k^2 for the pair-count features phi_(e, orbit): number of ordered pairs of
    duplicate pairs that share (exponent, orbit)."""
    n = 0
    for i in range(16):
        ei = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        if ei == 0:
            continue
        for j in range(i + 1, 16):
            if ((b >> np.uint64(4 * j)) & np.uint64(0xF)) != ei:
                continue
            o = PAIR_ORBIT[i, j]
            for k in range(16):
                if ((b >> np.uint64(4 * k)) & np.uint64(0xF)) != ei:
                    continue
                for m in range(k + 1, 16):
                    if ((b >> np.uint64(4 * m)) & np.uint64(0xF)) == ei and PAIR_ORBIT[k, m] == o:
                        n += 1
    return n


@njit(cache=True)
def _age_index(b):
    return G_AGE_OFF + min(tile_sum(b) // 2, G_AGE_N - 1)


@njit(cache=True)
def _phi_age(iso):
    return 0.5 * np.sqrt(iso.shape[0] * iso.shape[1])  # phi^2 = P*S/4: ~20% of each correction


@njit(cache=True)
def global_value(g, iso, b):
    flags = np.int64(g[0])
    v = 0.0
    if flags & 1:
        v += _phi_age(iso) * g[_age_index(b)]
    if flags & 2:
        for i in range(16):
            ei = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
            if ei == 0:
                continue
            for j in range(i + 1, 16):
                if np.int64((b >> np.uint64(4 * j)) & np.uint64(0xF)) == ei:
                    v += g[_pair_index(ei, i, j)]
    return v


@njit(cache=True)
def global_norm(g, iso, b):
    flags = np.int64(g[0])
    n = 0.0
    if flags & 1:
        n += _phi_age(iso) ** 2
    if flags & 2:
        n += pair_norm(b)
    return n


@njit(cache=True)
def global_update(g, E, A, use_tc, iso, b, alpha, step):
    """Add step * phi_k to every active global weight k (TC: per-weight alpha * beta)."""
    flags = np.int64(g[0])
    if flags & 1:
        k = _age_index(b)
        _gstep(g, E, A, use_tc, k, alpha, step * _phi_age(iso))
    if flags & 2:
        for i in range(16):
            ei = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
            if ei == 0:
                continue
            for j in range(i + 1, 16):
                if np.int64((b >> np.uint64(4 * j)) & np.uint64(0xF)) == ei:
                    _gstep(g, E, A, use_tc, _pair_index(ei, i, j), alpha, step)


@njit(cache=True)
def _gstep(g, E, A, use_tc, k, alpha, st):
    if use_tc:
        a_ = A[k]
        beta = 1.0 if a_ <= 0.0 else abs(E[k]) / a_
        g[k] += alpha * beta * st
        E[k] += st
        A[k] += abs(st)
    else:
        g[k] += alpha * st


@njit(cache=True)
def value_abs(w, iso, b):
    P, S, L = iso.shape
    if P == 4 and L == 6:  # NTupleNet guarantees a (4, 6) pattern set is PATTERNS_4x6
        return value_4x6(w, b)
    if P == 8 and L == 6:  # ... and an (8, 6) pattern set is PATTERNS_8x6
        return value_8x6(w, b)
    return value_generic(w, iso, b)


@njit(cache=True)
def _stage2(w, iso, b):
    """Two-stage network (global flag 4): boards whose max exponent reaches g[1] use block P:2P."""
    g = w[w.shape[0] - 1]
    return (np.int64(g[0]) & 4) != 0 and bb.max_exponent(b) >= np.int64(g[1])


@njit(cache=True)
def value(w, iso, b):
    P = iso.shape[0]
    if w.shape[0] == P:
        return value_abs(w, iso, b)
    rel, glob = layout(w, iso)
    staged = glob and (np.int64(w[w.shape[0] - 1, 0]) & 4) != 0
    if staged:
        v = value_abs(w[P:2 * P], iso, b) if _stage2(w, iso, b) else value_abs(w, iso, b)
    else:
        v = value_abs(w, iso, b)
        if rel > 0:
            v += rel_scale(w, iso, b) * value_abs(w[P:2 * P], iso, rel_board(b))
    if glob:
        v += global_value(w[w.shape[0] - 1], iso, b)
    return v


@njit(cache=True)
def _promote(w, iso):
    """Weight promotion (Jaskowski 2018): the first time stage 2 is updated, start it from stage 1."""
    P = iso.shape[0]
    g = w[w.shape[0] - 1]
    if g[2] == 0.0:
        for p in range(P):
            for k in range(w.shape[1]):
                w[P + p, k] = w[p, k]
        g[2] = 1.0


@njit(cache=True)
def value_generic(w, iso, b):
    P, S, L = iso.shape
    v = 0.0
    for p in range(P):
        for s in range(S):
            idx = 0
            for k in range(L):
                idx |= np.int64((b >> np.uint64(4 * iso[p, s, k])) & np.uint64(0xF)) << (4 * k)
            v += w[p, idx]
    return v


@njit(cache=True)
def update_abs(w, iso, b, delta):
    P, S, L = iso.shape
    if P == 4 and L == 6:
        update_4x6(w, b, delta)
        return
    if P == 8 and L == 6:
        update_8x6(w, b, delta)
        return
    update_generic(w, iso, b, delta)


@njit(cache=True)
def update(w, iso, b, delta):
    """Add delta to V(b): NLMS over all active features (P*S tuple lookups of value 1, P*S relative
    lookups of value f, global features), so V(b) moves by exactly delta (up to repeated indices)."""
    P, S, _ = iso.shape
    if w.shape[0] == P:
        update_abs(w, iso, b, delta)
        return
    rel, glob = layout(w, iso)
    PS = P * S
    g = w[w.shape[0] - 1]
    staged = glob and (np.int64(g[0]) & 4) != 0
    f = rel_scale(w, iso, b) if (rel > 0 and not staged) else 0.0
    norm = PS * (1.0 + f * f)
    if glob:
        norm += global_norm(g, iso, b)
    if staged:
        if _stage2(w, iso, b):
            _promote(w, iso)
            update_abs(w[P:2 * P], iso, b, delta * PS / norm)
        else:
            update_abs(w, iso, b, delta * PS / norm)
    else:
        update_abs(w, iso, b, delta * PS / norm)
        if rel > 0:
            update_abs(w[P:2 * P], iso, rel_board(b), delta * PS * f / norm)
    if glob:
        global_update(g, g, g, False, iso, b, 1.0, delta / norm)


@njit(cache=True)
def update_generic(w, iso, b, delta):
    P, S, L = iso.shape
    step = delta / (P * S)
    for p in range(P):
        for s in range(S):
            idx = 0
            for k in range(L):
                idx |= np.int64((b >> np.uint64(4 * iso[p, s, k])) & np.uint64(0xF)) << (4 * k)
            w[p, idx] += step


@njit(cache=True)
def update_tc(w, E, A, iso, b, alpha, delta):
    """TC update of V(b) by (alpha-scaled) delta; see update_tc_abs. NLMS over abs/rel blocks."""
    P, S, _ = iso.shape
    if w.shape[0] == P:
        update_tc_abs(w, E, A, iso, b, alpha, delta)
        return
    rel, glob = layout(w, iso)
    PS = P * S
    R = w.shape[0]
    staged = glob and (np.int64(w[R - 1, 0]) & 4) != 0
    f = rel_scale(w, iso, b) if (rel > 0 and not staged) else 0.0
    norm = PS * (1.0 + f * f)
    if glob:
        norm += global_norm(w[R - 1], iso, b)
    if staged:
        if _stage2(w, iso, b):
            _promote(w, iso)
            update_tc_abs(w[P:2 * P], E[P:2 * P], A[P:2 * P], iso, b, alpha, delta * PS / norm)
        else:
            update_tc_abs(w, E, A, iso, b, alpha, delta * PS / norm)
    else:
        update_tc_abs(w, E, A, iso, b, alpha, delta * PS / norm)
        if rel > 0:
            update_tc_abs(w[P:2 * P], E[P:2 * P], A[P:2 * P], iso, rel_board(b), alpha, delta * PS * f / norm)
    if glob:
        global_update(w[R - 1], E[R - 1], A[R - 1], True, iso, b, alpha, delta / norm)


@njit(cache=True)
def update_tc_abs(w, E, A, iso, b, alpha, delta):
    """Temporal-coherence update (TC learning; Beal & Smith 1999, Jaskowski 2018): each weight
    uses its own step alpha * |E_i| / A_i, where E_i / A_i accumulate its signed / absolute errors
    (step 1 before the first update). Coherent (consistently signed) errors keep large steps;
    noise-dominated weights anneal automatically -- a schedule-free alternative to alpha decay."""
    P, S, L = iso.shape
    if P == 8 and L == 6:
        update_tc_8x6(w, E, A, b, alpha, delta)
        return
    step = delta / (P * S)
    ast = abs(step)
    for p in range(P):
        for s in range(S):
            idx = 0
            for k in range(L):
                idx |= np.int64((b >> np.uint64(4 * iso[p, s, k])) & np.uint64(0xF)) << (4 * k)
            a_ = A[p, idx]
            beta = 1.0 if a_ <= 0.0 else abs(E[p, idx]) / a_
            w[p, idx] += alpha * beta * step
            E[p, idx] += step
            A[p, idx] += ast


@njit(cache=True)
def g_value(w, iso, s):
    """g(s) = max_a legal [R(s,a) + V(M(s,a))], 0 if s is terminal."""
    best = 0.0
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + value(w, iso, o)
            if not found or v > best:
                best = v
                found = True
    return best


@njit(cache=True)
def best_action_2ply(w, iso, s):
    """argmax_a R(s,a) + E_c g(c) over the exact spawn distribution (= exact 2-ply expectimax);
    -1 only if s is terminal. Consumes no random numbers (K >= #empty cells: no cell sampling)."""
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + cet_target(w, iso, o, 16)
            if best_a < 0 or v > best:
                best = v
                best_a = a
    return best_a


@njit(cache=True)
def best_action(w, iso, s):
    """Greedy move; -1 only if s is terminal. Non-finite values (diverged weights) fall back to
    the first legal move so evaluation of a diverged network still terminates cleanly."""
    best = -1e300
    best_a = -1
    first = -1
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            if first < 0:
                first = a
            v = r + value(w, iso, o)
            if v > best:
                best = v
                best_a = a
    if best_a < 0:
        return first
    return best_a


@njit(cache=True)
def cet_target(w, iso, after, K):
    """K-cell / exact expectation of g over the spawn of ``after``."""
    cells = np.zeros(16, dtype=np.int64)
    e = bb.spawn_cells(after, cells)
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
        sh = np.uint64(4 * cells[j])
        tot += bb.P_TWO * g_value(w, iso, after | (np.uint64(1) << sh))
        tot += bb.P_FOUR * g_value(w, iso, after | (np.uint64(2) << sh))
    return tot / m


@njit(cache=True)
def upgrade_board(b, k):
    """Gap-preserving tile upgrade: raise every tile above the largest missing exponent by k.

    Tiles below the gap and tiles above it never interact until the gap is filled, so the
    upgraded board is a realistic late-game position (the inverse of Guei's tile-downgrading).
    Returns b unchanged if there is no gap or no headroom below the 32768 cap.
    """
    if k <= 0:
        return b
    present = np.zeros(16, dtype=np.bool_)
    m = 0
    for i in range(16):
        e = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
        present[e] = True
        if e > m:
            m = e
    g = -1
    for e in range(m - 1, 0, -1):
        if not present[e]:
            g = e
            break
    if g < 0:
        return b
    k = min(k, 15 - m)
    if k <= 0:
        return b
    out = np.uint64(0)
    for i in range(16):
        e = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
        if e > g:
            e += k
        out |= np.uint64(e) << np.uint64(4 * i)
    return out


@njit(cache=True)
def swap_cells(b, i, j):
    """Exchange the contents of cells i and j."""
    si = np.uint64(4 * i)
    sj = np.uint64(4 * j)
    ei = (b >> si) & np.uint64(0xF)
    ej = (b >> sj) & np.uint64(0xF)
    keep = np.uint64(0xFFFFFFFFFFFFFFFF) ^ ((np.uint64(0xF) << si) | (np.uint64(0xF) << sj))
    return (b & keep) | (ej << si) | (ei << sj)


RESTART_MODES = {"upgrade": 0, "swap": 1, "breakcorner": 2, "random_moves": 3, "worst_moves": 4}


@njit(cache=True)
def perturb_start(w, iso, b, mode, k):
    """Start position for a restart episode derived from a pooled late-game state b.

    mode 0 upgrade      : gap-preserving tile upgrade by U{0..k} levels (k = 0: plain archive restart)
    mode 1 swap         : k random swaps of adjacent cells -- same tiles, disorganised layout
    mode 2 breakcorner  : the largest tile is swapped with a uniformly random other cell
    mode 3 random_moves : k uniformly random legal moves with real spawns (realistic mistakes)
    mode 4 worst_moves  : k moves minimising R + V under the current values (adversarial mistakes)
    Modes 1-4 create recoverable-but-damaged positions: the learner must learn to re-organise
    the board, the situation it otherwise only meets after its own rare mistakes.
    """
    if mode == 0:
        return upgrade_board(b, np.random.randint(k + 1))
    if mode == 1:
        for _ in range(k):
            i = np.random.randint(16)
            if np.random.random() < 0.5:
                j = i + 1 if (i % 4) < 3 else i - 1
            else:
                j = i + 4 if i < 12 else i - 4
            b = swap_cells(b, i, j)
        return b
    if mode == 2:
        im = 0
        em = np.uint64(0)
        for i in range(16):
            e = (b >> np.uint64(4 * i)) & np.uint64(0xF)
            if e > em:
                em = e
                im = i
        j = np.random.randint(15)
        if j >= im:
            j += 1
        return swap_cells(b, im, j)
    s = b
    for _ in range(k):
        n_legal = 0
        best_a = -1
        best_v = 1e300
        legal = np.zeros(4, dtype=np.int64)
        for a in range(4):
            o, r = bb.move(s, a)
            if o != s:
                legal[n_legal] = a
                n_legal += 1
                if mode == 4:
                    v = r + value(w, iso, o)
                    if v < best_v:
                        best_v = v
                        best_a = a
        if n_legal == 0:
            break
        a = legal[np.random.randint(n_legal)] if mode == 3 else best_a
        o, _ = bb.move(s, a)
        s = bb.spawn(o)
    return s


@njit(cache=True)
def worst_spawn(w, iso, after):
    """The spawn outcome (with non-zero probability) that minimises g: adversarial chance."""
    ch = np.zeros(30, dtype=np.uint64)
    pr = np.zeros(30)
    n = bb.chance_children(after, ch, pr)
    if n == 0:
        return after
    best = 1e300
    out = ch[0]
    for j in range(n):
        if pr[j] > 0.0:
            v = g_value(w, iso, ch[j])
            if v < best:
                best = v
                out = ch[j]
    return out


@njit(cache=True)
def play_and_learn(w, iso, s0, alpha, K, cv, lam, buf_after, buf_next, buf_rew,
                   pool, pool_state, pool_min_exp, p_collect, adv_p, tc, tcE, tcA, search_below, search_empty, on_policy):
    """Play one greedy episode from s0, then update afterstate values backwards.

    Bootstrap b_t of the target for as_t (K = 0 sampled; K >= 1 CET; cv: CET as control variate):
        sampled: g(s_{t+1});  CET: E_c g(c);  CV: g_fresh(s_{t+1}) + [E_c g_stale(c) - g_stale(s_{t+1})]
    lambda-return (fresh values, backward sweep): G_t = (1-lam) b_t + lam (r_{t+1} + G_{t+1}).
    Late-game states (max exponent >= pool_min_exp) are added to the restart pool w.p. p_collect.
    adv_p: probability that the game continues from the *worst* spawn instead of a sampled one
    ("chance steering"). This changes only which states are visited; CET targets average over the
    true spawn distribution and stay unbiased, whereas sampled targets become pessimistic.
    tc: temporal-coherence per-weight step sizes (tcE / tcA accumulators).
    search_below / search_empty: behave with exact 2-ply expectimax (best_action_2ply) while the max
    exponent is below search_below, or the board has <= search_empty empty cells (targets unchanged).
    on_policy: bootstrap b_t = r_{t+1} + V(as_{t+1}) from the afterstate actually played (sampled targets only).
    Greedy targets with a search behaviour are off-policy and diverge with large (TC) steps; on-policy
    linear TD is convergent (Tsitsiklis & Van Roy 1997).
    Returns (score, final max exponent, length, sum of squared TD errors, number of updates).
    """
    cap = buf_after.shape[0]
    P = pool.shape[0]
    s = s0
    T = 0
    score = 0.0
    while True:
        if (search_below > 0 and bb.max_exponent(s) < search_below) or \
                (search_empty >= 0 and bb.count_empty(s) <= search_empty):
            a = best_action_2ply(w, iso, s)
        else:
            a = best_action(w, iso, s)
        if a < 0:
            break
        after, r = bb.move(s, a)
        score += r
        if adv_p > 0.0 and np.random.random() < adv_p:
            nxt = worst_spawn(w, iso, after)
        else:
            nxt = bb.spawn(after)
        if T < cap:
            buf_after[T] = after
            buf_next[T] = nxt
            buf_rew[T] = r
        T += 1
        s = nxt
        if P > 0 and p_collect > 0.0 and bb.max_exponent(s) >= pool_min_exp:
            if np.random.random() < p_collect:
                pool[pool_state[0] % P] = s
                pool_state[0] += 1
    Tm = min(T, cap)
    sq = 0.0
    e_stale = 0.0
    g_stale = 0.0
    if cv and Tm > 0:
        e_stale = cet_target(w, iso, buf_after[Tm - 1], K)
        g_stale = g_value(w, iso, buf_next[Tm - 1])
    G_next = 0.0
    for t in range(Tm - 1, -1, -1):
        after = buf_after[t]
        if on_policy and t < Tm - 1:  # SARSA-style: the move the behaviour (possibly search) actually made
            boot = buf_rew[t + 1] + value(w, iso, buf_after[t + 1])
        elif K == 0 or on_policy:
            boot = g_value(w, iso, buf_next[t])
        elif cv:
            boot = g_value(w, iso, buf_next[t]) + (e_stale - g_stale)
            if t > 0:  # stale quantities for t-1, taken before as_t is updated
                e_stale = cet_target(w, iso, buf_after[t - 1], K)
                g_stale = g_value(w, iso, buf_next[t - 1])
        else:
            boot = cet_target(w, iso, after, K)
        if lam > 0.0:
            if t == Tm - 1:
                cont = boot if T > cap else 0.0  # complete episode: realised continuation is terminal
            else:
                cont = buf_rew[t + 1] + G_next
            target = (1.0 - lam) * boot + lam * cont
        else:
            target = boot
        G_next = target
        delta = target - value(w, iso, after)
        if tc:
            update_tc(w, tcE, tcA, iso, after, alpha, delta)
        else:
            update(w, iso, after, alpha * delta)
        sq += delta * delta
    return score, bb.max_exponent(s), T, sq, Tm


@njit(cache=True)
def train_block(w, iso, n_episodes, alpha, K, buf_after, buf_next, buf_rew, cv, lam,
                pool, pool_state, p_restart, restart_mode, restart_k, pool_min_exp, p_collect,
                adv_p, tc, tcE, tcA, search_below, search_empty, on_policy):
    """Train for n_episodes (see play_and_learn). With probability p_restart an episode starts
    from a pooled late-game state transformed by perturb_start(restart_mode, restart_k).
    Returns per-episode score, max exponent, length, restart flag, and mean squared TD error."""
    scores = np.zeros(n_episodes)
    maxexp = np.zeros(n_episodes, dtype=np.int64)
    lengths = np.zeros(n_episodes, dtype=np.int64)
    restarted = np.zeros(n_episodes, dtype=np.bool_)
    P = pool.shape[0]
    sq_err = 0.0
    n_upd = 0
    for ep in range(n_episodes):
        s0 = bb.initial_board()
        n_pool = min(pool_state[0], P)
        if p_restart > 0.0 and n_pool > 0 and np.random.random() < p_restart:
            cand = perturb_start(w, iso, pool[np.random.randint(n_pool)], restart_mode, restart_k)
            if not bb.is_terminal(cand):
                s0 = cand
                restarted[ep] = True
        sc, mx, T, sq, nu = play_and_learn(w, iso, s0, alpha, K, cv, lam, buf_after, buf_next, buf_rew,
                                           pool, pool_state, pool_min_exp, p_collect, adv_p, tc, tcE, tcA, search_below, search_empty, on_policy)
        scores[ep] = sc
        maxexp[ep] = mx
        lengths[ep] = T
        sq_err += sq
        n_upd += nu
    return scores, maxexp, lengths, restarted, sq_err / max(n_upd, 1)


@njit(cache=True, parallel=True)
def train_parallel(w, iso, n_episodes, alpha, K, bufs_after, bufs_next, bufs_rew, cv, lam,
                   pool, pool_state, p_restart, restart_mode, restart_k, pool_min_exp, p_collect,
                   adv_p, tc, tcE, tcA, search_below, search_empty, on_policy):
    """Lock-free ("Hogwild") parallel version of train_block: one chunk of episodes per thread,
    all threads updating the shared weight tables (benign races, as in Jaskowski 2018)."""
    n_chunks = bufs_after.shape[0]
    per = (n_episodes + n_chunks - 1) // n_chunks
    scores = np.zeros(n_episodes)
    maxexp = np.zeros(n_episodes, dtype=np.int64)
    lengths = np.zeros(n_episodes, dtype=np.int64)
    restarted = np.zeros(n_episodes, dtype=np.bool_)
    sq = np.zeros(n_chunks)
    nu = np.zeros(n_chunks)
    P = pool.shape[0]
    for c in prange(n_chunks):
        for j in range(per):
            ep = c * per + j
            if ep >= n_episodes:
                break
            s0 = bb.initial_board()
            n_pool = min(pool_state[0], P)
            if p_restart > 0.0 and n_pool > 0 and np.random.random() < p_restart:
                cand = perturb_start(w, iso, pool[np.random.randint(n_pool)], restart_mode, restart_k)
                if not bb.is_terminal(cand):
                    s0 = cand
                    restarted[ep] = True
            sc, mx, T, e2, u = play_and_learn(w, iso, s0, alpha, K, cv, lam, bufs_after[c], bufs_next[c],
                                              bufs_rew[c], pool, pool_state, pool_min_exp, p_collect,
                                              adv_p, tc, tcE, tcA, search_below, search_empty, on_policy)
            scores[ep] = sc
            maxexp[ep] = mx
            lengths[ep] = T
            sq[c] += e2
            nu[c] += u
    return scores, maxexp, lengths, restarted, sq.sum() / max(nu.sum(), 1.0)


@njit(cache=True, parallel=True)
def greedy_actions_batch(w, iso, boards, legal):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        out[n] = best_action(w, iso, boards[n])
    return out


@njit(cache=True)
def spawn_noise_stats(w, iso, afters, nexts):
    """On (afterstate, realised successor) pairs return
    (mean sampled squared TD error E[(g(s') - V(as))^2], mean spawn variance E[Var_c g(c)])."""
    n = afters.shape[0]
    td_sq = 0.0
    var_tot = 0.0
    ch = np.zeros(30, dtype=np.uint64)
    pr = np.zeros(30)
    for i in range(n):
        k = bb.chance_children(afters[i], ch, pr)
        mean = 0.0
        sq = 0.0
        for j in range(k):
            gv = g_value(w, iso, ch[j])
            mean += pr[j] * gv
            sq += pr[j] * gv * gv
        var_tot += sq - mean * mean
        d = g_value(w, iso, nexts[i]) - value(w, iso, afters[i])
        td_sq += d * d
    return td_sq / max(n, 1), var_tot / max(n, 1)


class NTupleNet:
    REL_ROWS = {"none": 0, "plain": 1, "scaled": 2}  # extra rows: 0, P, P + 1

    def __init__(self, patterns: np.ndarray = PATTERNS_4x6, init: float = 0.0, pool_size: int = 0, threads: int = 1,
                 tc: bool = False, rel: str = "none", age: bool = False, pairs: bool = False, stages: int = 0):
        assert patterns.shape != (4, 6) or np.array_equal(patterns, PATTERNS_4x6), "(4,6) fast path assumes PATTERNS_4x6"
        assert patterns.shape != (8, 6) or np.array_equal(patterns, PATTERNS_8x6), "(8,6) fast path assumes PATTERNS_8x6"
        assert rel in self.REL_ROWS, rel
        self.patterns = patterns
        self.iso = build_isomorphisms(patterns)
        self.rel = rel
        P = patterns.shape[0]
        n_w = 16 ** patterns.shape[1]
        self.age, self.pairs, self.stages = bool(age), bool(pairs), int(stages)
        assert self.stages == 0 or rel == "none", "two-stage weights reuse the relative-table block"
        glob = self.age or self.pairs or self.stages > 0
        assert not glob or n_w > G_PAIR_OFF + 16 * 64, "global features need patterns of length >= 5"
        rows = P + {"none": 0, "plain": P, "scaled": P + 1}[rel] + (P if self.stages else 0) + (2 if glob else 0)
        self.w = np.zeros((rows, n_w), dtype=np.float32)
        self.w[:P] = init / (P * 8)  # optimistic init lives in the absolute tables
        if glob:
            self.w[-1, 0] = 1.0 * self.age + 2.0 * self.pairs + 4.0 * (self.stages > 0)  # flags
            self.w[-1, 1] = float(self.stages)  # stage-2 threshold (max exponent)
        cap = 400_000
        self._buf_after = np.zeros(cap, dtype=np.uint64)
        self._buf_next = np.zeros(cap, dtype=np.uint64)
        self._buf_rew = np.zeros(cap, dtype=np.float64)
        self.pool = np.zeros(pool_size, dtype=np.uint64)
        self.pool_state = np.zeros(1, dtype=np.int64)
        self.tc = bool(tc)
        shape = self.w.shape if self.tc else (1, 1)
        self.tcE = np.zeros(shape, dtype=np.float32)
        self.tcA = np.zeros(shape, dtype=np.float32)
        self.threads = threads
        if threads > 1:
            pcap = 200_000
            self._pbuf_after = np.zeros((threads, pcap), dtype=np.uint64)
            self._pbuf_next = np.zeros((threads, pcap), dtype=np.uint64)
            self._pbuf_rew = np.zeros((threads, pcap), dtype=np.float64)

    def train(self, n_episodes: int, alpha: float, K: int, cv: bool = False, lam: float = 0.0,
              p_restart: float = 0.0, up_max: int = 0, pool_min_exp: int = 11, p_collect: float = 0.0,
              restart_mode: int = 0, adv_p: float = 0.0, search_below: int = 0,
              search_empty: int = -1, on_policy: bool = False):
        """Returns (scores, maxexp, lengths, restarted, mse). up_max is the restart_k of perturb_start.
        search_below: behave with exact 2-ply expectimax while the max exponent is below it (0 = never).
        search_empty: ... and whenever the board has <= this many empty cells (-1 = never).
        on_policy: bootstrap from the afterstate actually played next (r' + V(as')) instead of the greedy max."""
        if self.threads > 1:
            return train_parallel(self.w, self.iso, n_episodes, alpha, K, self._pbuf_after, self._pbuf_next,
                                  self._pbuf_rew, cv, lam, self.pool, self.pool_state, p_restart, restart_mode,
                                  up_max, pool_min_exp, p_collect, adv_p, self.tc, self.tcE, self.tcA, search_below, search_empty, on_policy)
        return train_block(self.w, self.iso, n_episodes, alpha, K, self._buf_after, self._buf_next,
                           self._buf_rew, cv, lam, self.pool, self.pool_state, p_restart, restart_mode, up_max,
                           pool_min_exp, p_collect, adv_p, self.tc, self.tcE, self.tcA, search_below, search_empty, on_policy)

    def policy(self):
        def act(boards, legal):
            return greedy_actions_batch(self.w, self.iso, boards, legal)

        return act

    def value_batch(self, boards: np.ndarray) -> np.ndarray:
        return np.array([value(self.w, self.iso, b) for b in boards])

    def save(self, path):
        np.savez_compressed(path, w=self.w, patterns=self.patterns)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        P = d["patterns"].shape[0]
        x = d["w"].shape[0] - P
        rel = {0: "none", P: "plain", P + 1: "scaled", 2: "none", P + 2: "plain", P + 3: "scaled"}[x]
        flags = int(d["w"][-1, 0]) if x in (2, P + 2, P + 3) else 0
        stages = int(d["w"][-1, 1]) if flags & 4 else 0
        if stages:
            rel = "none"
        net = cls(d["patterns"], rel=rel, age=bool(flags & 1), pairs=bool(flags & 2), stages=stages)
        net.w[:] = d["w"]
        return net


@njit(cache=True)
def collect_transitions(w, iso, n):
    """Play greedy games and return n (afterstate, realised successor) pairs for diagnostics."""
    afters = np.zeros(n, dtype=np.uint64)
    nexts = np.zeros(n, dtype=np.uint64)
    k = 0
    while k < n:
        s = bb.initial_board()
        while k < n:
            a = best_action(w, iso, s)
            if a < 0:
                break
            after, _ = bb.move(s, a)
            nxt = bb.spawn(after)
            # subsample (1 in 8) to decorrelate within a game
            if np.random.random() < 0.125:
                afters[k] = after
                nexts[k] = nxt
                k += 1
            s = nxt
    return afters, nexts
