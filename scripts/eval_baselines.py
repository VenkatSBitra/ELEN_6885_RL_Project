"""Evaluate the non-learning reference agents (random, greedy, heuristic expectimax)."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p4", type=float, default=None, help="spawn probability of a 4 (default 0.1)")
    ap.add_argument("--spawn", default=None, choices=["random", "hash"], help="spawn cell rule (default random)")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--exp-games", type=int, default=100)
    ap.add_argument("--depths", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/summary/baselines.json")
    args = ap.parse_args()
    if args.p4 is not None:  # must precede the first g2048 import (compile-time constant)
        assert "g2048" not in sys.modules
        os.environ["G2048_P4"] = str(args.p4)
    if args.spawn is not None:
        assert "g2048" not in sys.modules
        os.environ["G2048_SPAWN"] = args.spawn
    from g2048.agents import baselines as B
    from g2048.eval import format_summary, play_games, summarize

    out = {}
    agents = [("random", B.random_policy(args.seed), args.games), ("greedy", B.greedy_policy(args.seed), args.games)]
    agents += [(f"expectimax_d{d}", B.expectimax_policy(d), args.exp_games) for d in args.depths]
    for name, pol, n in agents:
        s = summarize(play_games(pol, n, seed=args.seed, batch=min(n, 1000)))
        out[name] = s
        print(format_summary(name, s), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
