"""Monte Carlo planners over a fixed learned afterstate value function ("sum vs. sample" at search time).

All planners act on an n-tuple afterstate value V(as) = ntuple.value(w, iso, as) and differ only in how
they treat the two node types of the 2048 game tree: decision nodes (max over moves) and chance
nodes (the tile spawn, whose distribution is known exactly).

* ``expectimax``  depth-limited expectimax. Chance nodes are either *summed* exactly (k = 0), estimated
                  from k i.i.d. sampled spawns ("sparse sampling", Kearns et al. 2002), or from k
                  sampled cells w/o replacement with the 2-vs-4 tile summed exactly (``strat``; the
                  search-time analogue of K-cell CET). Ply convention as in search/expectimax.py.
* ``rollout``     truncated Monte Carlo rollouts (Tesauro & Galperin 1997): for each root move,
                  N rollouts of d greedy moves with sampled spawns, bootstrapped with V at the last
                  afterstate. d = 1 is exactly sampled 2-ply expectimax with k = N.
* ``mcts``        UCT over a tree of decision and chance nodes, leaves evaluated by R + V (no random
                  playouts). Three variants isolate the two design choices:
                    mode 0  classical: mean-of-returns backups, sampled chance outcomes
                            (the MuZero / Stochastic-MuZero family's treatment of chance)
                    mode 1  max backups at decision nodes, sampled chance outcomes; a chance node is
                            valued by the empirical frequency-weighted average of its sampled children
                    mode 2  max backups, chance-exact: a visited chance node enumerates all outcomes and
                            is valued by the true probability-weighted average (descent into the most
                            under-visited outcome relative to its probability)
                  With mode 2 and one simulation per legal root move, the root values equal exact
                  2-ply expectimax (tested).

Every leaf evaluation of V is counted so planners can be compared at matched compute. Randomness
inside planners uses a private xorshift64* stream per game (deterministic, thread-safe, and it does
not perturb the environment's spawn RNG).

numba: these functions call into other modules, so on-disk caching is disabled (stale-cache gotcha).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..agents import ntuple as NT
from ..env import bitboard as bb

NIB = np.uint64(0xF)
MODES = {"classic": 0, "max_sampled": 1, "max_exact": 2}


# --------------------------------------------------------------------------------------------- utils

if bb.DET_CELL:  # the Monte Carlo planners enumerate empty cells directly
    raise ImportError("search.planners does not support G2048_SPAWN=hash")

@njit(cache=False)
def _rand(st):
    """xorshift64* -> uniform float in [0, 1). ``st`` is a 1-element uint64 array (state != 0)."""
    x = st[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    st[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=False)
def _V(w, iso, after, cnt):
    cnt[0] += 1
    return NT.value(w, iso, after)


@njit(cache=False)
def _sample_spawn(after, st):
    """One spawn from the true distribution (uniform empty cell; 2 w.p. P_TWO, else 4)."""
    e = bb.count_empty(after)
    if e == 0:
        return after
    k = int(_rand(st) * e)
    if k >= e:
        k = e - 1
    tile = np.uint64(1) if _rand(st) < bb.P_TWO else np.uint64(2)
    j = 0
    for i in range(16):
        sh = np.uint64(4 * i)
        if ((after >> sh) & NIB) == 0:
            if j == k:
                return after | (tile << sh)
            j += 1
    return after


# ----------------------------------------------------------------------------------- expectimax
@njit(cache=False)
def _x_chance(w, iso, after, depth, k, strat, st, cnt):
    """Value below afterstate ``after`` with ``depth`` more max layers.
    k <= 0: exact sum over all 2E outcomes; strat: k cells w/o replacement, tile summed;
    otherwise: mean over k i.i.d. sampled spawns."""
    if depth == 0:
        return _V(w, iso, after, cnt)
    e = bb.count_empty(after)
    if e == 0:
        return _V(w, iso, after, cnt)
    if k <= 0 or (strat and k >= e):
        tot = 0.0
        for i in range(16):
            sh = np.uint64(4 * i)
            if ((after >> sh) & NIB) == 0:
                if bb.P_TWO > 0.0:
                    tot += bb.P_TWO * _x_max(w, iso, after | (np.uint64(1) << sh), depth - 1, k, strat, st, cnt)
                if bb.P_FOUR > 0.0:
                    tot += bb.P_FOUR * _x_max(w, iso, after | (np.uint64(2) << sh), depth - 1, k, strat, st, cnt)
        return tot / e
    if strat:
        cells = np.empty(16, dtype=np.int64)
        m = 0
        for i in range(16):
            if ((after >> np.uint64(4 * i)) & NIB) == 0:
                cells[m] = i
                m += 1
        tot = 0.0
        for j in range(k):  # partial Fisher-Yates
            r = j + int(_rand(st) * (m - j))
            if r >= m:
                r = m - 1
            t = cells[j]
            cells[j] = cells[r]
            cells[r] = t
            sh = np.uint64(4 * cells[j])
            if bb.P_TWO > 0.0:
                tot += bb.P_TWO * _x_max(w, iso, after | (np.uint64(1) << sh), depth - 1, k, strat, st, cnt)
            if bb.P_FOUR > 0.0:
                tot += bb.P_FOUR * _x_max(w, iso, after | (np.uint64(2) << sh), depth - 1, k, strat, st, cnt)
        return tot / k
    tot = 0.0
    for j in range(k):
        tot += _x_max(w, iso, _sample_spawn(after, st), depth - 1, k, strat, st, cnt)
    return tot / k


@njit(cache=False)
def _x_max(w, iso, s, depth, k, strat, st, cnt):
    best = 0.0  # terminal: no future reward
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + _x_chance(w, iso, o, depth, k, strat, st, cnt)
            if not found or v > best:
                best = v
                found = True
    return best


@njit(cache=False)
def expectimax_root(w, iso, s, depth, k, strat, st, cnt):
    """Root action values q[4] (-inf for illegal moves)."""
    q = np.full(4, -np.inf)
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            q[a] = r + _x_chance(w, iso, o, depth, k, strat, st, cnt)
    return q


# -------------------------------------------------------------------------------------- rollouts
@njit(cache=False)
def _greedy_step(w, iso, s, cnt):
    """Greedy move from s. Returns (afterstate, reward, R + V, found)."""
    best = -1e300
    ba = np.uint64(0)
    br = 0.0
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + _V(w, iso, o, cnt)
            if v > best:
                best = v
                ba = o
                br = r
                found = True
    return ba, br, best, found


@njit(cache=False)
def rollout_root(w, iso, s, n_roll, depth, st, cnt):
    """Root action values from n_roll truncated greedy rollouts of ``depth`` moves per root move."""
    q = np.full(4, -np.inf)
    for a in range(4):
        o, r = bb.move(s, a)
        if o == s:
            continue
        tot = 0.0
        for i in range(n_roll):
            G = r
            after = o
            for d in range(depth):
                s2 = _sample_spawn(after, st)
                a2, r2, v2, found = _greedy_step(w, iso, s2, cnt)
                if not found:  # terminal: V = 0
                    break
                if d == depth - 1:
                    G += v2  # r2 + V(a2): bootstrap at the last afterstate
                else:
                    G += r2
                after = a2
            tot += G
        q[a] = tot / n_roll
    return q


# ------------------------------------------------------------------------------------------- MCTS
@njit(cache=False)
def _sample_slot(p, m, st):
    """Index j < m drawn with probability p[j] (zero-probability slots are never returned)."""
    u = _rand(st)
    acc = 0.0
    last = 0
    for j in range(m):
        if p[j] > 0.0:
            last = j
            acc += p[j]
            if u < acc:
                return j
    return last


@njit(cache=False)
def _make_dnode(w, iso, s, i, d_val, d_n, e_after, e_r, e_q0, e_legal, e_chance, e_n, e_w, cnt):
    """Create decision node i for state s: evaluate every legal move once (R + V)."""
    d_n[i] = 0
    best = 0.0
    found = False
    for a in range(4):
        o, r = bb.move(s, a)
        e_chance[i, a] = -1
        e_n[i, a] = 0
        e_w[i, a] = 0.0
        if o != s:
            e_legal[i, a] = True
            e_after[i, a] = o
            e_r[i, a] = r
            q = r + _V(w, iso, o, cnt)
            e_q0[i, a] = q
            if not found or q > best:
                best = q
                found = True
        else:
            e_legal[i, a] = False
            e_q0[i, a] = -np.inf
    d_val[i] = best


@njit(cache=False)
def _edge_q(i, a, mode, e_r, e_q0, e_chance, e_n, e_w, c_val):
    if mode == 0:
        if e_n[i, a] > 0:
            return e_w[i, a] / e_n[i, a]
        return e_q0[i, a]
    ci = e_chance[i, a]
    if ci >= 0:
        return e_r[i, a] + c_val[ci]
    return e_q0[i, a]


@njit(cache=False)
def _select(i, mode, c_uct, d_n, e_r, e_q0, e_legal, e_chance, e_n, e_w, c_val):
    """UCB1 with per-node min-max normalised values; unvisited legal moves first (best prior first)."""
    qs = np.zeros(4)
    lo = 1e300
    hi = -1e300
    best_unv = -1
    best_unv_q = -1e300
    any_legal = False
    for a in range(4):
        if not e_legal[i, a]:
            continue
        any_legal = True
        q = _edge_q(i, a, mode, e_r, e_q0, e_chance, e_n, e_w, c_val)
        qs[a] = q
        if q < lo:
            lo = q
        if q > hi:
            hi = q
        if e_n[i, a] == 0 and q > best_unv_q:
            best_unv_q = q
            best_unv = a
    if not any_legal:
        return -1
    if best_unv >= 0:
        return best_unv
    span = hi - lo
    lnN = np.log(d_n[i] + 1.0)
    best = -1e300
    best_a = -1
    for a in range(4):
        if not e_legal[i, a]:
            continue
        qn = (qs[a] - lo) / span if span > 1e-9 else 0.5
        u = qn + c_uct * np.sqrt(lnN / e_n[i, a])
        if u > best:
            best = u
            best_a = a
    return best_a


@njit(cache=False)
def mcts_root(w, iso, s, sims, mode, c_uct, st, cnt):
    """Run ``sims`` simulations from s. Returns (q[4], visits[4]); q = -inf for illegal moves."""
    exact = mode == 2
    D_cap = 2 + (sims + 1) * (30 if exact else 1)
    C_cap = sims + 2
    d_val = np.empty(D_cap)
    d_n = np.empty(D_cap, dtype=np.int64)
    e_after = np.empty((D_cap, 4), dtype=np.uint64)
    e_r = np.empty((D_cap, 4))
    e_q0 = np.empty((D_cap, 4))
    e_legal = np.empty((D_cap, 4), dtype=np.bool_)
    e_chance = np.empty((D_cap, 4), dtype=np.int64)
    e_n = np.empty((D_cap, 4), dtype=np.int64)
    e_w = np.empty((D_cap, 4))
    c_n = np.zeros(C_cap, dtype=np.int64)
    c_val = np.zeros(C_cap)
    c_cnt = np.zeros(C_cap, dtype=np.int64)
    ch_p = np.empty((C_cap, 30))
    ch_node = np.empty((C_cap, 30), dtype=np.int64)
    ch_n = np.empty((C_cap, 30), dtype=np.int64)
    tmp_c = np.empty(30, dtype=np.uint64)
    tmp_p = np.empty(30)
    L_cap = sims + 2
    path_d = np.empty(L_cap, dtype=np.int64)
    path_a = np.empty(L_cap, dtype=np.int64)
    path_c = np.empty(L_cap, dtype=np.int64)
    path_j = np.empty(L_cap, dtype=np.int64)

    _make_dnode(w, iso, s, 0, d_val, d_n, e_after, e_r, e_q0, e_legal, e_chance, e_n, e_w, cnt)
    D = 1
    C = 0
    for _ in range(sims):
        node = 0
        L = 0
        leaf = 0.0
        while True:
            a = _select(node, mode, c_uct, d_n, e_r, e_q0, e_legal, e_chance, e_n, e_w, c_val)
            if a < 0:  # terminal decision node
                leaf = 0.0
                break
            path_d[L] = node
            path_a[L] = a
            ci = e_chance[node, a]
            if ci < 0:  # expand the chance node below (node, a)
                ci = C
                C += 1
                e_chance[node, a] = ci
                m = bb.chance_children(e_after[node, a], tmp_c, tmp_p)
                c_cnt[ci] = m
                c_n[ci] = 0
                for j in range(m):
                    ch_p[ci, j] = tmp_p[j]
                    ch_node[ci, j] = -1
                    ch_n[ci, j] = 0
                if exact:
                    tot = 0.0
                    for j in range(m):
                        if tmp_p[j] > 0.0:
                            _make_dnode(w, iso, tmp_c[j], D, d_val, d_n, e_after, e_r, e_q0, e_legal,
                                        e_chance, e_n, e_w, cnt)
                            ch_node[ci, j] = D
                            D += 1
                            tot += tmp_p[j] * d_val[ch_node[ci, j]]
                    c_val[ci] = tot
                    path_c[L] = ci
                    path_j[L] = -1
                    L += 1
                    leaf = tot
                    break
                j = _sample_slot(tmp_p, m, st)
                _make_dnode(w, iso, tmp_c[j], D, d_val, d_n, e_after, e_r, e_q0, e_legal, e_chance,
                            e_n, e_w, cnt)
                ch_node[ci, j] = D
                D += 1
                path_c[L] = ci
                path_j[L] = j
                L += 1
                leaf = d_val[ch_node[ci, j]]
                break
            # existing chance node: pick an outcome
            m = c_cnt[ci]
            if exact:
                j = -1
                bestr = -1.0
                for jj in range(m):
                    if ch_node[ci, jj] >= 0:
                        r = ch_p[ci, jj] / (ch_n[ci, jj] + 1.0)
                        if r > bestr:
                            bestr = r
                            j = jj
            else:
                j = _sample_slot(ch_p[ci], m, st)
            path_c[L] = ci
            path_j[L] = j
            L += 1
            if ch_node[ci, j] < 0:  # sampled modes: new outcome -> new leaf
                # child board: re-enumerate (cheap) to recover the board of outcome j
                bb.chance_children(e_after[node, a], tmp_c, tmp_p)
                _make_dnode(w, iso, tmp_c[j], D, d_val, d_n, e_after, e_r, e_q0, e_legal, e_chance,
                            e_n, e_w, cnt)
                ch_node[ci, j] = D
                D += 1
                leaf = d_val[ch_node[ci, j]]
                break
            node = ch_node[ci, j]
        # ---- backup
        G = leaf
        for l in range(L - 1, -1, -1):
            nd = path_d[l]
            a = path_a[l]
            ci = path_c[l]
            j = path_j[l]
            c_n[ci] += 1
            if j >= 0:
                ch_n[ci, j] += 1
            e_n[nd, a] += 1
            d_n[nd] += 1
            if mode == 0:
                G = e_r[nd, a] + G
                e_w[nd, a] += G
            else:
                tot = 0.0
                if exact:
                    for jj in range(c_cnt[ci]):
                        if ch_node[ci, jj] >= 0:
                            tot += ch_p[ci, jj] * d_val[ch_node[ci, jj]]
                    c_val[ci] = tot
                else:
                    nsum = 0
                    for jj in range(c_cnt[ci]):
                        if ch_n[ci, jj] > 0:
                            tot += ch_n[ci, jj] * d_val[ch_node[ci, jj]]
                            nsum += ch_n[ci, jj]
                    c_val[ci] = tot / nsum
                best = 0.0
                found = False
                for b in range(4):
                    if e_legal[nd, b]:
                        q = _edge_q(nd, b, mode, e_r, e_q0, e_chance, e_n, e_w, c_val)
                        if not found or q > best:
                            best = q
                            found = True
                d_val[nd] = best
    q = np.full(4, -np.inf)
    visits = np.zeros(4, dtype=np.int64)
    for a in range(4):
        if e_legal[0, a]:
            q[a] = _edge_q(0, a, mode, e_r, e_q0, e_chance, e_n, e_w, c_val)
            visits[a] = e_n[0, a]
    return q, visits


# ------------------------------------------------------------------------------- batched policies
@njit(cache=False, parallel=True)
def _expectimax_batch(w, iso, boards, depth, k, strat, rng, cnts):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        q = expectimax_root(w, iso, boards[n], depth, k, strat, rng[n:n + 1], cnts[n:n + 1])
        out[n] = np.argmax(q)
    return out


@njit(cache=False, parallel=True)
def _rollout_batch(w, iso, boards, n_roll, depth, rng, cnts):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        q = rollout_root(w, iso, boards[n], n_roll, depth, rng[n:n + 1], cnts[n:n + 1])
        out[n] = np.argmax(q)
    return out


@njit(cache=False, parallel=True)
def _mcts_batch(w, iso, boards, sims, mode, c_uct, rng, cnts):
    N = boards.shape[0]
    out = np.zeros(N, dtype=np.int64)
    for n in prange(N):
        q, visits = mcts_root(w, iso, boards[n], sims, mode, c_uct, rng[n:n + 1], cnts[n:n + 1])
        if mode == 0:  # classical: most visited, ties broken by value
            best = -1
            for a in range(4):
                if q[a] > -np.inf and (best < 0 or visits[a] > visits[best]
                                       or (visits[a] == visits[best] and q[a] > q[best])):
                    best = a
            out[n] = best
        else:
            out[n] = np.argmax(q)
    return out


class Planner:
    """Callable policy (boards, legal) -> actions that tracks leaf evaluations per decision.

    kind = "expectimax": ply (>= 1), k (0 = exact chance nodes), strat (bool)
    kind = "rollout":    n (rollouts per root move), depth (greedy moves per rollout)
    kind = "mcts":       sims, mode ("classic" | "max_sampled" | "max_exact"), c (UCB constant)
    """

    def __init__(self, net, kind: str, seed: int = 0, **p):
        self.w, self.iso = net.w, net.iso
        self.kind = kind
        self.p = p
        self.gen = np.random.default_rng(seed)
        self.evals = 0
        self.decisions = 0

    def __call__(self, boards, legal=None):
        boards = np.ascontiguousarray(boards, dtype=np.uint64)
        N = len(boards)
        rng = self.gen.integers(1, 2**63 - 1, size=N, dtype=np.uint64)
        cnts = np.zeros(N, dtype=np.int64)
        p = self.p
        if self.kind == "expectimax":
            acts = _expectimax_batch(self.w, self.iso, boards, int(p["ply"]) - 1, int(p.get("k", 0)),
                                     bool(p.get("strat", False)), rng, cnts)
        elif self.kind == "rollout":
            acts = _rollout_batch(self.w, self.iso, boards, int(p["n"]), int(p["depth"]), rng, cnts)
        elif self.kind == "mcts":
            acts = _mcts_batch(self.w, self.iso, boards, int(p["sims"]), MODES[p["mode"]],
                               float(p.get("c", 0.5)), rng, cnts)
        else:
            raise ValueError(self.kind)
        self.evals += int(cnts.sum())
        self.decisions += N
        return acts

    @property
    def evals_per_decision(self) -> float:
        return self.evals / max(self.decisions, 1)

    def label(self) -> str:
        return self.kind + ":" + ",".join(f"{k}={v}" for k, v in self.p.items())
