"""Selective search: run exact 2-ply expectimax only on decisions the greedy n-tuple policy is unsure
about (relative action gap below tau), greedy elsewhere. Motivated by the failure atlas: the top 1% /
10% of decisions carry ~1/3 / ~85-90% of the n-tuple's regret.

uv run python scripts/selective_search.py [run_dir] -> results/summary/selective_search.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.eval import play_games, summarize
from g2048.search import expectimax as EX


@njit(cache=False, parallel=True)
def greedy_gap(w, iso, boards):
    N = boards.shape[0]
    act = np.zeros(N, np.int64)
    gap = np.full(N, np.inf)
    for n in prange(N):
        q = np.full(4, -np.inf)
        for a in range(4):
            o, r = bb.move(boards[n], a)
            if o != boards[n]:
                q[a] = r + NT.value(w, iso, o)
        qs = np.sort(q)
        act[n] = np.argmax(q)
        if qs[2] > -np.inf:
            gap[n] = (qs[3] - qs[2]) / max(abs(qs[3]), 1.0)
    return act, gap


def selective_policy(net, tau, counter):
    def act(boards, legal):
        a, gap = greedy_gap(net.w, net.iso, boards)
        m = gap < tau
        if m.any():
            a[m] = EX._ntuple_search_batch(net.w, net.iso, boards[m], 1)
        counter[0] += len(boards)
        counter[1] += int(m.sum())
        return a
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext/tc_a1.0/k2/seed0")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--taus", type=float, nargs="*", default=[0.0, 0.001, 0.003, 0.01, 0.03, 1e9])
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    rows = []
    for tau in args.taus:
        cnt = [0, 0]
        t = time.time()
        s = summarize(play_games(selective_policy(net, tau, cnt), args.games, seed=4242, batch=args.games))
        rows.append(dict(tau=tau, searched_frac=cnt[1] / max(cnt[0], 1), mean=s["mean"], ci_lo=s.get("ci95_lo", np.nan),
                         ci_hi=s.get("ci95_hi", np.nan), reach_16384=s.get("reach_16384", np.nan),
                         reach_32768=s.get("reach_32768", np.nan), wall_s=time.time() - t))
        print(rows[-1], flush=True)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("results/summary/selective_search.csv", index=False)


if __name__ == "__main__":
    main()
