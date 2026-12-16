"""merge3 analogue of scripts/mistake_propagation.py --multi and scripts/density_search.py.

(1) Paired mistake injection: every game is played twice from the same seed, once greedily and once with
    the agent's second-best move played w.p. `rate` at each decision of one phase (by #empty cells of the
    state: dense <= 3, mid 4-6, sparse >= 7). Damage per injected mistake = mean paired score loss / mean
    #mistakes. (Chance draws use one RNG stream per game; the copies stay aligned until they diverge.)
(2) Density-gated 2-ply search: exact expectimax over the chance node (line x value x next hint) with the
    learned V, used only when the state has <= k empty cells.

uv run python scripts/merge3_density.py RUN_DIR [--games 400] -> results/summary/merge3_density_{inject,search}.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.merge3 import engine as E
from g2048.merge3 import ntuple3 as M

PHASES = ("dense", "mid", "sparse")


@njit(cache=False)
def _phase(s):
    e = E.count_empty(s)
    if e <= 3:
        return 0
    if e <= 6:
        return 1
    return 2


@njit(cache=False)
def _ranked(W, iso, s, h):
    q = np.full(4, -np.inf)
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            q[a] = r + M.V(W, iso, o, h)
    return np.argsort(-q), q


@njit(cache=False)
def _search_action(W, iso, s, h, deck):
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            v, _, _ = M.chance_moments(W, iso, o, a, m, h, deck[0], deck[1], deck[2], 1, 0, 0, 0)
            v += r
            if best_a < 0 or v > best:
                best = v
                best_a = a
    return best_a


@njit(cache=False)
def play(W, iso, seed, inject_phase, rate, max_empty_search):
    """Returns (score, #injected mistakes, phase counts[3], #searched decisions)."""
    np.random.seed(seed)
    deck = np.zeros(3, dtype=np.int64)
    s, h = E.initial_state(deck)
    pick = np.uint64(seed * 2654435761 + 12345)  # separate stream for the injection coin
    counts = np.zeros(3, np.int64)
    n_inj = 0
    n_search = 0
    while True:
        order, q = _ranked(W, iso, s, h)
        if q[order[0]] == -np.inf:
            break
        ph = _phase(s)
        counts[ph] += 1
        a = order[0]
        if max_empty_search >= 0 and E.count_empty(s) <= max_empty_search:
            a = _search_action(W, iso, s, h, deck)
            n_search += 1
        if inject_phase >= 0 and ph == inject_phase and q[order[1]] > -np.inf:
            pick = pick * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            if np.float64(pick >> np.uint64(11)) / 9007199254740992.0 < rate:
                a = order[1]
                n_inj += 1
        after, _, mask = E.move(s, a)
        s, _, _, h, _ = E.chance(after, a, mask, h, deck)
    return E.board_score(s), n_inj, counts, n_search


@njit(cache=False, parallel=True)
def paired(W, iso, n, phase, rate, seed0):
    base = np.zeros(n)
    inj = np.zeros(n)
    k = np.zeros(n)
    cnt = np.zeros((n, 3), np.int64)
    for g in prange(n):
        b, _, c, _ = play(W, iso, seed0 + g, -1, 0.0, -1)
        x, m, _, _ = play(W, iso, seed0 + g, phase, rate, -1)
        base[g] = b
        inj[g] = x
        k[g] = m
        cnt[g] = c
    return base, inj, k, cnt


@njit(cache=False, parallel=True)
def gated(W, iso, n, max_empty, seed0):
    sc = np.zeros(n)
    srch = np.zeros(n)
    tot = np.zeros(n)
    for g in prange(n):
        x, _, c, ns = play(W, iso, seed0 + g, -1, 0.0, max_empty)
        sc[g] = x
        srch[g] = ns
        tot[g] = c.sum()
    return sc, srch.sum() / max(tot.sum(), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--rate", type=float, default=0.05)
    ap.add_argument("--skip-search", action="store_true")
    args = ap.parse_args()
    net = M.Merge3Net.load(Path(args.run) / "weights.npz")
    out = Path("results/summary")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, ph in enumerate(PHASES):
        base, inj, m, cnt = paired(net.W, net.iso, args.games, k, args.rate, 70_000)
        d = base - inj
        boot = [d[i].mean() / max(m[i].mean(), 1e-9) for i in
                (np.random.default_rng(j).integers(0, len(d), len(d)) for j in range(2000))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        freq = cnt.sum(0) / cnt.sum()
        rows.append(dict(run=args.run, phase=ph, natural_freq=freq[k], rate=args.rate, mistakes_per_game=m.mean(),
                         base_mean=base.mean(), total_damage=d.mean(), rel_total_damage=d.mean() / base.mean(),
                         damage_per_mistake=d.mean() / max(m.mean(), 1e-9), ci_lo=lo, ci_hi=hi))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "merge3_density_inject.csv", index=False)
    if args.skip_search:
        return
    srows = []
    for name, k in (("greedy", -1), ("2-ply if empty<=1", 1), ("2-ply if empty<=3", 3), ("2-ply if empty<=6", 6),
                    ("2-ply always", 16)):
        t = time.time()
        sc, frac = gated(net.W, net.iso, args.games, k, 90_000)
        srows.append(dict(run=args.run, policy=name, frac_searched=frac, mean=sc.mean(),
                          se=sc.std(ddof=1) / np.sqrt(len(sc)), wall_s=time.time() - t))
        print(srows[-1], flush=True)
    pd.DataFrame(srows).to_csv(out / "merge3_density_search.csv", index=False)


if __name__ == "__main__":
    main()
