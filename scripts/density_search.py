"""Spend search where mistakes propagate: dense boards. The mistake-injection experiment showed a
near-miss costs ~2.8k final score on boards with <= 3 empty cells, ~1.5k with 4-9 and ~0.3k in the
opening. Gate exact expectimax by the number of empty cells; optionally go 3-ply on the densest boards.

uv run python scripts/density_search.py [run_dir] [--configs NAME ...] [--out CSV]
    -> results/summary/density_search.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.eval import play_games, summarize
from g2048.search import expectimax as EX


def empties(boards):
    return np.array([bb.count_empty(b) for b in boards])


def gated(net, max_empty2, max_empty3, counter, max_empty4=-1):
    """2-ply iff #empty <= max_empty2; 3-ply iff #empty <= max_empty3; 4-ply iff #empty <= max_empty4
    (deeper takes precedence)."""
    def act(boards, legal):
        a = NT.greedy_actions_batch(net.w, net.iso, boards, legal)
        e = empties(boards)
        m4 = e <= max_empty4
        m3 = (e <= max_empty3) & ~m4
        m2 = (e <= max_empty2) & ~m3 & ~m4
        for m, depth in ((m2, 1), (m3, 2), (m4, 3)):
            if m.any():
                a[m] = EX._ntuple_search_batch(net.w, net.iso, boards[m], depth)
        counter[0] += len(boards)
        counter[1] += int(m2.sum())
        counter[2] += int(m3.sum())
        counter[3] += int(m4.sum())
        return a
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext/tc_a1.0/k2/seed0")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--configs", nargs="*", default=None, help="subset of policy names to run")
    ap.add_argument("--out", default="results/summary/density_search.csv")
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    cfgs = [("greedy", -1, -1), ("2-ply always", 16, -1), ("2-ply if empty<=1", 1, -1),
            ("2-ply if empty<=3", 3, -1), ("2-ply if empty<=5", 5, -1),
            ("2-ply always + 3-ply if empty<=1", 16, 1), ("2-ply always + 3-ply if empty<=3", 16, 3),
            ("3-ply always", 16, 16), ("2-ply always + 3-ply if empty<=3 + 4-ply if empty<=1", 16, 3, 1),
            ("3-ply always + 4-ply if empty<=1", 16, 16, 1)]
    if args.configs:
        cfgs = [c for c in cfgs if c[0] in args.configs]
    rows = []
    for name, e2, e3, *e4 in cfgs:
        cnt = [0, 0, 0, 0]
        t = time.time()
        s = summarize(play_games(gated(net, e2, e3, cnt, e4[0] if e4 else -1), args.games, seed=777, batch=args.games))
        rows.append(dict(policy=name, frac_2ply=cnt[1] / max(cnt[0], 1), frac_3ply=cnt[2] / max(cnt[0], 1), frac_4ply=cnt[3] / max(cnt[0], 1),
                         mean=s["mean"], ci_lo=s.get("ci95_lo", np.nan), ci_hi=s.get("ci95_hi", np.nan),
                         reach_16384=s.get("reach_16384", np.nan), reach_32768=s.get("reach_32768", np.nan),
                         wall_s=time.time() - t))
        print(rows[-1], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(run=args.run).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
