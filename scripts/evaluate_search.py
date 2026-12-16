"""Test-time search on trained agents (Table 2).

For every run directory given, evaluate the 1-ply greedy policy and the 2-ply chance-exact
lookahead (any learner); n-tuple networks additionally get exact 3-ply expectimax.

uv run python scripts/evaluate_search.py results/runs/main/afterstate/exact/seed0 ... \
    --games 300 --out results/summary/search.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from g2048.eval import format_summary, play_games, summarize
from g2048.loaders import load_run
from g2048.search.expectimax import lookahead_policy, ntuple_expectimax_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--games3", type=int, default=100)
    ap.add_argument("--plies", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--out", default="results/summary/search.csv")
    args = ap.parse_args()
    rows = []
    for rd in args.runs:
        ag = load_run(rd)
        parts = Path(rd).parts
        label = "/".join(parts[-3:])
        for ply in args.plies:
            if ply == 1:
                pol, n = ag.policy, args.games
            elif ply == 2:
                pol = ntuple_expectimax_policy(ag.obj, 2) if ag.kind == "ntuple" else lookahead_policy(ag.g_fn, ag.gamma)
                n = args.games
            elif ply == 3 and ag.kind == "ntuple":
                pol, n = ntuple_expectimax_policy(ag.obj, 3), args.games3
            else:
                continue
            s = summarize(play_games(pol, n, seed=4242, batch=min(n, 500)))
            print(format_summary(f"{label} {ply}-ply", s), flush=True)
            rows.append({"run": label, "kind": ag.kind, "ply": ply, **s})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates(["run", "ply"], keep="last")
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
