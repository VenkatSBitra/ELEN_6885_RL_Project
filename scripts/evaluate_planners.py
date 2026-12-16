"""Test-time planners over one fixed n-tuple value function, at matched compute (sum vs. sample).

Suites (run in this order by default; each config is appended to the CSV as soon as it finishes and
skipped on re-runs, so the sweep is resumable):
  x2      expectimax 2-ply: exact chance nodes vs. k sampled spawns (sparse sampling) vs. k cells
  roll    truncated greedy rollouts, N x depth
  x3      expectimax 3-ply: exact vs. sampled vs. k cells
  mcts_c  UCB constant sweep for the three MCTS variants (50 games, 128 simulations)
  mcts    MCTS variants x simulation budget (uses the best c per variant from mcts_c)

uv run python scripts/evaluate_planners.py --run results/runs/main/nt_cetk2_a0.4/k2/seed0 \
    --suites x2 roll x3 mcts_c mcts --out results/summary/planners.csv
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from g2048.agents.ntuple import NTupleNet
from g2048.eval import format_summary, play_games, summarize
from g2048.search.planners import Planner

SEED = 4242  # same game seed as scripts/evaluate_search.py
C_GRID = (0.1, 0.5, 2.0)
MCTS_MODES = ("classic", "max_sampled", "max_exact")


def suite_configs(suite: str, best_c: dict) -> list[tuple[str, dict, int]]:
    """(kind, params, n_games) per config."""
    if suite == "x2":
        out = [("expectimax", dict(ply=1, k=0), 300), ("expectimax", dict(ply=2, k=0), 300)]
        out += [("expectimax", dict(ply=2, k=k), 300) for k in (1, 2, 4, 8, 16)]
        out += [("expectimax", dict(ply=2, k=k, strat=True), 300) for k in (1, 2, 4)]
        return out
    if suite == "roll":
        return [("rollout", dict(n=n, depth=d), 300 if n * d <= 64 else 100)
                for d in (1, 3, 10) for n in (4, 16, 64)]
    if suite == "x3":
        out = [("expectimax", dict(ply=3, k=0), 100)]
        out += [("expectimax", dict(ply=3, k=k), 100) for k in (1, 2, 4, 8)]
        out += [("expectimax", dict(ply=3, k=k, strat=True), 100) for k in (1, 2, 4)]
        return out
    if suite == "mcts_c":
        return [("mcts", dict(sims=128, mode=m, c=c), 50) for m in MCTS_MODES for c in C_GRID]
    if suite == "mcts":
        out = []
        for m in MCTS_MODES:
            sims = (32, 128, 512) if m == "max_exact" else (32, 128, 512, 2048)
            out += [("mcts", dict(sims=s, mode=m, c=best_c.get(m, 0.5)), 100) for s in sims]
        return out
    raise ValueError(suite)


def label(kind, p):
    return kind + ":" + ",".join(f"{k}={v}" for k, v in p.items())


def best_c_from(df: pd.DataFrame) -> dict:
    out = {}
    if df.empty or "suite" not in df:
        return out
    sub = df[df.suite == "mcts_c"]
    for m in MCTS_MODES:
        s = sub[sub["mode"] == m]
        if len(s):
            out[m] = float(s.sort_values("mean").iloc[-1]["c"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/runs/main/nt_cetk2_a0.4/k2/seed0")
    ap.add_argument("--suites", nargs="+", default=["x2", "roll", "x3", "mcts_c", "mcts"])
    ap.add_argument("--games", type=int, default=None, help="override the per-config game count")
    ap.add_argument("--out", default="results/summary/planners.csv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    net = NTupleNet.load(Path(args.run) / "weights.npz")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for suite in args.suites:
        for kind, p, n in suite_configs(suite, best_c_from(df)):
            lab = label(kind, p)
            if not args.force and not df.empty and (df["label"] == lab).any():
                continue
            n = args.games or n
            pol = Planner(net, kind, seed=0, **p)
            t0 = time.perf_counter()
            res = play_games(pol, n, seed=SEED, batch=n)
            s = summarize(res)
            row = dict(suite=suite, label=lab, kind=kind, ply=p.get("ply"), k=p.get("k"), strat=p.get("strat", False),
                       n=p.get("n"), depth=p.get("depth"), sims=p.get("sims"), mode=p.get("mode"), c=p.get("c"),
                       evals_per_decision=pol.evals_per_decision, wall_s=time.perf_counter() - t0,
                       run="/".join(Path(args.run).parts[-3:]), params=json.dumps(p), **s)
            print(format_summary(lab, s) + f"  evals/dec {pol.evals_per_decision:.0f}", flush=True)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            if not df.empty:
                df = df.drop_duplicates("label", keep="last")
            df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
