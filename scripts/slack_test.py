"""Test the one-fewer-cell ("slack") explanation of the 16384-phase cliff on the agent's own games.

Phase m = the part of a game whose largest tile is 2^m (building 2^(m+1)). Binary-counter bound: the board
holds >= popcount(S) tiles (S = tile sum). Within phase m the counter reaches popcount m-1 just before each
chain stage completes, so the tightest moments ("crunches") force >= m-1 tiles: 12 in the 8192 phase,
13 in the 16384 phase -> one cell less room for the same play.
For every phase-m crunch (popcount(S) >= m-1) we record excess = #tiles - popcount(S) and #empty, then:
  * compare the excess distribution at crunches between phases (same agent habits?),
  * P(phase completed) as a function of the mean empty cells at its crunches (does room predict survival?).

uv run python scripts/slack_test.py [run_dir] --games 3000 -> results/summary/endgame/slack_test.csv
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from g2048.agents import ntuple as NT

_s = importlib.util.spec_from_file_location("ea", Path(__file__).with_name("endgame_analysis.py"))
EA = importlib.util.module_from_spec(_s)
_s.loader.exec_module(EA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext3/best_8x6_tc_1M/k2/seed0")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--policy", type=int, default=0)
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    S, N, TOP, T, _, _, final, _, _ = EA.full_games(net.w, net.iso, args.games, 777_777, args.policy)
    pop = np.vectorize(lambda x: bin(int(x)).count("1"))
    rows, crunch = [], []
    for g in range(args.games):
        L = min(T[g], EA.CAP)
        s, n, top = S[g, :L], N[g, :L].astype(np.int64), TOP[g, :L].astype(np.int64)
        p = pop(s)
        for m in (11, 12, 13, 14):
            ph = top == m
            if not ph.any():
                continue
            completed = bool((top > m).any())
            c = ph & (p >= m - 1)
            exc = n[c] - p[c]
            emp = 16 - n[c]
            rows.append(dict(game=g, phase=2 ** m, completed=completed, n_crunch=int(c.sum()),
                             excess_crunch=float(exc.mean()) if c.any() else np.nan,
                             empty_crunch=float(emp.mean()) if c.any() else np.nan,
                             min_empty_crunch=int(emp.min()) if c.any() else -1))
            if c.any():
                crunch.append(pd.DataFrame(dict(phase=2 ** m, excess=exc, empty=emp)))
    df = pd.DataFrame(rows)
    cr = pd.concat(crunch)
    out = Path("results/summary/endgame")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"slack_test_p{args.policy}.csv", index=False)
    print("== crunch moments by phase (forced tiles >= m-1)")
    print(cr.groupby("phase").agg(n=("excess", "size"), excess_mean=("excess", "mean"), empty_mean=("empty", "mean"),
                                  p_empty0=("empty", lambda v: (v == 0).mean()),
                                  p_empty_le1=("empty", lambda v: (v <= 1).mean())).round(3).to_string())
    print("\n== phase completion vs room at its crunches (mean empty cells, binned)")
    d = df.dropna(subset=["empty_crunch"]).copy()
    d["room"] = pd.cut(d.empty_crunch, [-0.01, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 16])
    print(d.groupby(["phase", "room"], observed=True).agg(n=("completed", "size"), p_complete=("completed", "mean"))
          .round(3).to_string())
    print("\n== completion rate by phase (entered -> completed)")
    print(df.groupby("phase").agg(n=("completed", "size"), p_complete=("completed", "mean"),
                                  excess_crunch=("excess_crunch", "mean"), empty_crunch=("empty_crunch", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
