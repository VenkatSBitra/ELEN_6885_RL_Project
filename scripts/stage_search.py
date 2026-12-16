"""Is the n-tuple's opening really weak? Stage-gated search: exact 2-ply expectimax only while the max
tile is below T ("opening search") or only once it has reached T ("endgame search"), greedy otherwise.
If the opening is weak, opening search earns a share of the full-search gain far above its share of moves.

uv run python scripts/stage_search.py [run_dir] -> results/summary/stage_search.csv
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


def gated(net, lo, hi, counter):
    """Search iff lo <= max exponent < hi."""
    def act(boards, legal):
        a = NT.greedy_actions_batch(net.w, net.iso, boards, legal)
        mx = bb.max_exponent_batch(boards)
        m = (mx >= lo) & (mx < hi)
        if m.any():
            a[m] = EX._ntuple_search_batch(net.w, net.iso, boards[m], 1)
        counter[0] += len(boards)
        counter[1] += int(m.sum())
        return a
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext/tc_a1.0/k2/seed0")
    ap.add_argument("--games", type=int, default=300)
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    cfgs = [("greedy", 0, 0), ("always", 0, 99)]
    for T in (9, 10, 11, 12):  # 512, 1024, 2048, 4096
        cfgs += [(f"opening<{2**T}", 0, T), (f"endgame>={2**T}", T, 99)]
    rows = []
    for name, lo, hi in cfgs:
        cnt = [0, 0]
        t = time.time()
        s = summarize(play_games(gated(net, lo, hi, cnt), args.games, seed=777, batch=args.games))
        rows.append(dict(policy=name, searched_frac=cnt[1] / max(cnt[0], 1), mean=s["mean"],
                         ci_lo=s.get("ci95_lo", np.nan), ci_hi=s.get("ci95_hi", np.nan),
                         reach_8192=s.get("reach_8192", np.nan), reach_16384=s.get("reach_16384", np.nan),
                         wall_s=time.time() - t))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    g, f = df.loc[df.policy == "greedy", "mean"].item(), df.loc[df.policy == "always", "mean"].item()
    df["share_of_gain"] = (df["mean"] - g) / (f - g)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/summary/stage_search.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
