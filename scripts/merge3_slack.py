"""Does the 2048 slack law transfer to merge3 (Threes-style)?

2048: the board must hold >= popcount(S) tiles (S = tile sum); inside phase m (max tile 2^m) the counter reaches
m-1 set bits just before each chain completes, so crunches force >= m-1 tiles and leave
16 - (m-1) - excess cells, where excess = #tiles - popcount(S) is the agent's clutter (~2.3 late).

merge3 analogue. Tiles >= 3 are 3 * 2^k and merge like 2048 tiles, so their count is >= popcount(T), with
T = sum over tiles >= 3 of value / 3 (the "3-counter"). Tiles 1 and 2 only merge with each other and are pure
clutter for the counter. Phase m = max code m (tile 3 * 2^(m-3)): T < 2^(m-2), at most m-2 set bits, and the
crunch moments have popcount(T) >= m-3. Clutter = #tiles - popcount(T) = (#1 + #2) + (duplicate tiles >= 3).
Slack-law prediction: empty cells at a crunch = 16 - popcount(T) - clutter, and phase completion falls with it.

uv run python scripts/merge3_slack.py [weights.npz] --games 5000 [--search-empty 6 --tag _s6]
-> results/summary/endgame/merge3_slack.csv (per game x phase) + printed tables
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.merge3 import engine as E
from g2048.merge3 import ntuple3 as N3

_s = importlib.util.spec_from_file_location("merge3_headline", Path(__file__).with_name("merge3_headline.py"))
MH = importlib.util.module_from_spec(_s)
_s.loader.exec_module(MH)

CAP = 6000


@njit(cache=False)
def search_action(W, iso, s, h, deck):
    """2-ply: exact expectation over the chance node (line x value x next hint), then the greedy value."""
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r, m = E.move(s, a)
        if m != 0:
            v, _, _ = N3.chance_moments(W, iso, o, a, m, h, deck[0], deck[1], deck[2], 1, 0, 0, 0)
            if best_a < 0 or r + v > best:
                best = r + v
                best_a = a
    return best_a


@njit(cache=False, parallel=True)
def record(W, iso, n, seed0, search_empty, k3):
    """Greedy games (2-ply search on states with <= search_empty empty cells; -1 = never); boards after every
    chance step (the states the agent faces). Returns (boards, lengths)."""
    boards = np.zeros((n, CAP), dtype=np.uint64)
    T = np.zeros(n, dtype=np.int64)
    for g in prange(n):
        np.random.seed(seed0 + g)
        deck = np.zeros(3, dtype=np.int64)
        s, h = E.initial_state(deck)
        t = 0
        while True:
            if t < CAP:
                boards[g, t] = s
            t += 1
            if k3 >= 0:  # tiered expectimax (scripts/merge3_headline.py): 2-ply if <= search_empty, 3-ply if <= k3
                a, _ = MH.choose(W, iso, s, h, deck, search_empty, k3, -1)
            elif search_empty >= 0 and E.count_empty(s) <= search_empty:
                a = search_action(W, iso, s, h, deck)
            else:
                a = N3.best_action(W, iso, s, h)
            if a < 0:
                break
            after, r, mask = E.move(s, a)
            s, _, _, h, _ = E.chance(after, a, mask, h, deck)
        T[g] = t
    return boards, T


def decode_stats(boards):
    """Per board: #tiles, #1 + #2, 3-counter T, max code."""
    codes = np.stack([(boards >> np.uint64(4 * i)) & np.uint64(0xF) for i in range(16)], -1).astype(np.int64)
    ntile = (codes > 0).sum(-1)
    n12 = ((codes == 1) | (codes == 2)).sum(-1)
    big = np.where(codes >= 3, np.left_shift(1, np.maximum(codes - 3, 0)), 0)
    Tc = big.sum(-1)
    return ntile, n12, Tc, codes.max(-1)


def popcount(x):
    x = x.astype(np.int64)
    c = np.zeros_like(x)
    while (x > 0).any():
        c += x & 1
        x >>= 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default="results/runs/m3_pilot/m3_tc/exact/seed0/weights.npz")
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--search-empty", type=int, default=-1, help="2-ply search when #empty <= k (-1: greedy)")
    ap.add_argument("--k3", type=int, default=-1, help="3-ply search when #empty <= k3 (-1: never)")
    args = ap.parse_args()
    net = N3.Merge3Net.load(args.weights)
    boards, T = record(net.W, net.iso, args.games, 555_555, args.search_empty, args.k3)
    rows, crunch = [], []
    for g in range(args.games):
        L = min(T[g], CAP)
        nt, n12, Tc, top = decode_stats(boards[g, :L])
        p = popcount(Tc)
        for m in range(8, 15):  # 96 .. 6144 phases
            ph = top == m
            if not ph.any():
                continue
            completed = bool((top > m).any())
            c = ph & (p >= m - 3)
            clutter = nt[c] - p[c]
            emp = 16 - nt[c]
            rows.append(dict(game=g, phase=int(E.TILE_VALUE[m]), completed=completed, n_crunch=int(c.sum()),
                             clutter_crunch=float(clutter.mean()) if c.any() else np.nan,
                             small_crunch=float(n12[c].mean()) if c.any() else np.nan,
                             empty_crunch=float(emp.mean()) if c.any() else np.nan,
                             forced_crunch=float(p[c].mean()) if c.any() else np.nan))
            if c.any():
                crunch.append(pd.DataFrame(dict(phase=int(E.TILE_VALUE[m]), forced=p[c], clutter=clutter,
                                                small=n12[c], empty=emp)))
    df = pd.DataFrame(rows)
    cr = pd.concat(crunch)
    out = Path("results/summary/endgame")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"merge3_slack{args.tag}.csv", index=False)
    print(f"games {args.games}, mean length {T.mean():.0f}")
    print("== crunch moments by phase (forced >= m-3 tiles of size >= 3); clutter = tiles - forced; small = #1 + #2")
    print(cr.groupby("phase").agg(n=("clutter", "size"), forced=("forced", "mean"), clutter=("clutter", "mean"),
                                  small=("small", "mean"), empty=("empty", "mean"),
                                  p_empty0=("empty", lambda v: (v == 0).mean()),
                                  p_empty_le1=("empty", lambda v: (v <= 1).mean())).round(3).to_string())
    print("\n== phase completion vs room at its crunches (mean empty cells, binned)")
    d = df.dropna(subset=["empty_crunch"]).copy()
    d["room"] = pd.cut(d.empty_crunch, [-0.01, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 16])
    print(d.groupby(["phase", "room"], observed=True).agg(n=("completed", "size"), p_complete=("completed", "mean"))
          .round(3).to_string())
    print("\n== completion rate by phase (entered -> completed)")
    print(df.groupby("phase").agg(n=("completed", "size"), p_complete=("completed", "mean"),
                                  clutter=("clutter_crunch", "mean"), small=("small_crunch", "mean"),
                                  empty=("empty_crunch", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
