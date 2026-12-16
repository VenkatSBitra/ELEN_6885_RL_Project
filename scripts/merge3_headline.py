"""Threes-style (merge3) headline: the best learned value function with exact-chance expectimax at test time.

Policies (tiers by #empty cells of the state, as in scripts/density_search.py for 2048):
    greedy                argmax_a r + V_h(M(s, a))
    2-ply                 argmax_a r + E_chance[ r_ins + max_a' (r' + V_h'(M(s', a'))) ]   (chance = line x value x hint)
    3-ply                 one more max/chance layer, deck tracked exactly (a drawn card leaves the deck; refill at 0)
    gated                 2-ply always + 3-ply when #empty <= k; 3-ply always + 4-ply when #empty <= k

uv run python scripts/merge3_headline.py [run_dir] --games 300 -> results/summary/merge3_headline.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.eval import bootstrap_ci
from g2048.merge3 import engine as E
from g2048.merge3 import ntuple3 as N3
from g2048.merge3.train import REACH


@njit(cache=False)
def exp1(W, iso, after, a, mask, h, d0, d1, d2):
    m, _, _ = N3.chance_moments(W, iso, after, a, mask, h, d0, d1, d2, 1, 0, 0, 0)
    return m


@njit(cache=False)
def exp2(W, iso, after, a, mask, h, d0, d1, d2):
    """E over (line, value, next hint) of r_ins + max_a' [r' + exp1(after', a', ...)] with the exact deck."""
    m = E.popcount4(mask)
    lo, hi = 4, 0
    if h == E.BONUS:
        lo, hi = E.bonus_range(after)
        if hi < lo:
            hi = lo
    nv = 1 if h < 3 else hi - lo + 1
    hd = np.zeros(4)
    tot = 0.0
    for k in range(m):
        j = E.nth_line(mask, k)
        cell = np.uint64(4 * E.trailing_cell(a, j))
        for iv in range(nv):
            code = h + 1 if h < 3 else lo + iv
            s1 = after | (np.uint64(code) << cell)
            ins = E.TILE_SCORE[code]
            N3._hint_dist(s1, d0, d1, d2, hd)
            for h2 in range(4):
                ph = hd[h2]
                if ph <= 0.0:
                    continue
                e0, e1, e2 = d0, d1, d2
                if h2 < 3:
                    if e0 + e1 + e2 == 0:
                        e0, e1, e2 = 4, 4, 4
                    if h2 == 0:
                        e0 -= 1
                    elif h2 == 1:
                        e1 -= 1
                    else:
                        e2 -= 1
                best = 0.0
                found = False
                for a2 in range(4):
                    o2, r2, m2 = E.move(s1, a2)
                    if m2 != 0:
                        v = r2 + exp1(W, iso, o2, a2, m2, h2, e0, e1, e2)
                        if not found or v > best:
                            best = v
                            found = True
                tot += (1.0 / m) * (1.0 / nv) * ph * (ins + best)
    return tot


@njit(cache=False)
def exp3(W, iso, after, a, mask, h, d0, d1, d2):
    """One more chance/max layer on top of exp2 (4-ply)."""
    m = E.popcount4(mask)
    lo, hi = 4, 0
    if h == E.BONUS:
        lo, hi = E.bonus_range(after)
        if hi < lo:
            hi = lo
    nv = 1 if h < 3 else hi - lo + 1
    hd = np.zeros(4)
    tot = 0.0
    for k in range(m):
        j = E.nth_line(mask, k)
        cell = np.uint64(4 * E.trailing_cell(a, j))
        for iv in range(nv):
            code = h + 1 if h < 3 else lo + iv
            s1 = after | (np.uint64(code) << cell)
            ins = E.TILE_SCORE[code]
            N3._hint_dist(s1, d0, d1, d2, hd)
            for h2 in range(4):
                ph = hd[h2]
                if ph <= 0.0:
                    continue
                e0, e1, e2 = d0, d1, d2
                if h2 < 3:
                    if e0 + e1 + e2 == 0:
                        e0, e1, e2 = 4, 4, 4
                    if h2 == 0:
                        e0 -= 1
                    elif h2 == 1:
                        e1 -= 1
                    else:
                        e2 -= 1
                best = 0.0
                found = False
                for a2 in range(4):
                    o2, r2, m2 = E.move(s1, a2)
                    if m2 != 0:
                        v = r2 + exp2(W, iso, o2, a2, m2, h2, e0, e1, e2)
                        if not found or v > best:
                            best = v
                            found = True
                tot += (1.0 / m) * (1.0 / nv) * ph * (ins + best)
    return tot


@njit(cache=False)
def choose(W, iso, s, h, deck, d2_empty, d3_empty, d4_empty):
    """Tiered policy: 4-ply if #empty <= d4_empty, else 3-ply if <= d3_empty, else 2-ply if <= d2_empty, else greedy."""
    e = E.count_empty(s)
    depth = 1
    if e <= d4_empty:
        depth = 4
    elif e <= d3_empty:
        depth = 3
    elif e <= d2_empty:
        depth = 2
    if depth == 1:
        return N3.best_action(W, iso, s, h), 1
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            if depth == 2:
                v = r + exp1(W, iso, o, a, m, h, deck[0], deck[1], deck[2])
            elif depth == 3:
                v = r + exp2(W, iso, o, a, m, h, deck[0], deck[1], deck[2])
            else:
                v = r + exp3(W, iso, o, a, m, h, deck[0], deck[1], deck[2])
            if best_a < 0 or v > best:
                best = v
                best_a = a
    return best_a, depth


@njit(cache=False, parallel=True)
def play(W, iso, n, seed0, d2_empty, d3_empty, d4_empty):
    scores = np.zeros(n)
    maxc = np.zeros(n, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    depth_counts = np.zeros((n, 5), dtype=np.int64)
    for g in prange(n):
        np.random.seed(seed0 + g)
        deck = np.zeros(3, dtype=np.int64)
        s, h = E.initial_state(deck)
        t = 0
        while True:
            a, d = choose(W, iso, s, h, deck, d2_empty, d3_empty, d4_empty)
            if a < 0:
                break
            depth_counts[g, d] += 1
            after, r, mask = E.move(s, a)
            s, _, _, h, _ = E.chance(after, a, mask, h, deck)
            t += 1
        scores[g] = E.board_score(s)
        maxc[g] = E.max_code(s)
        lengths[g] = t
    return scores, maxc, lengths, depth_counts


POLICIES = {  # name: (2-ply if #empty <= k2, 3-ply if <= k3, 4-ply if <= k4); -1 = never
    "greedy": (-1, -1, -1),
    "2-ply if empty<=3": (3, -1, -1),
    "2-ply always": (16, -1, -1),
    "2-ply always + 3-ply if empty<=1": (16, 1, -1),
    "2-ply always + 3-ply if empty<=3": (16, 3, -1),
    "3-ply always": (16, 16, -1),
    "3-ply always + 4-ply if empty<=1": (16, 16, 1),
    "3-ply always + 4-ply if empty<=3": (16, 16, 3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/m3/m3_tc_8x6/exact/seed0")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--policies", nargs="*", default=list(POLICIES))
    ap.add_argument("--out", default="results/summary/merge3_headline.csv")
    args = ap.parse_args()
    net = N3.Merge3Net.load(Path(args.run) / "weights.npz")
    rows = []
    for name in args.policies:
        k2, k3, k4 = POLICIES[name]
        t0 = time.time()
        sc, mc, ln, dc = play(net.W, net.iso, args.games, 424_242, k2, k3, k4)
        lo, hi = bootstrap_ci(sc)
        frac = dc.sum(0) / max(dc.sum(), 1)
        row = dict(run=args.run, policy=name, games=args.games, mean=float(sc.mean()), ci_lo=float(lo), ci_hi=float(hi),
                   median=float(np.median(sc)), mean_length=float(ln.mean()), frac_2ply=float(frac[2]),
                   frac_3ply=float(frac[3]), frac_4ply=float(frac[4]), wall_s=time.time() - t0,
                   **{f"reach_{v}": float((mc >= c).mean()) for v, c in REACH.items()})
        rows.append(row)
        print(f"{name:34s} mean {row['mean']:9.0f} [{lo:8.0f},{hi:8.0f}] 768 {row['reach_768']:.3f} "
              f"1536 {row['reach_1536']:.3f} 3072 {row['reach_3072']:.3f} 6144 {row['reach_6144']:.3f} "
              f"len {row['mean_length']:.0f} 3ply {row['frac_3ply']:.2f} 4ply {row['frac_4ply']:.2f} ({row['wall_s']:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
