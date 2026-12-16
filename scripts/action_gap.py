"""How precise must a value function be to play 2048 well? The relative action gap.

For states visited by a strong agent's greedy play, the relative gap between the best and the
second-best move under that agent's own afterstate values,

    gap(s) = (Q_(1) - Q_(2)) / |Q_(1)|,    Q(s, a) = R(s, a) + V(M(s, a)),

is the largest *independent* relative error per afterstate that cannot flip the decision. A
function approximator whose errors on sibling afterstates are not strongly correlated must be
more precise than the typical gap; n-tuple networks share most features between siblings, so
their (large) absolute errors largely cancel in the comparison.

uv run python scripts/action_gap.py [run_dir] -> results/summary/action_gap.csv (quantiles)
                                                 results/summary/action_gap.npz (all gaps)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb


@njit(cache=False)
def gaps_from_games(w, iso, n_games, keep):
    out = np.zeros(10_000_000)
    stage = np.zeros(10_000_000, dtype=np.int64)
    k = 0
    for _ in range(n_games):
        s = bb.initial_board()
        while True:
            q = np.full(4, -1e300)
            n_legal = 0
            for a in range(4):
                o, r = bb.move(s, a)
                if o != s:
                    q[a] = r + NT.value(w, iso, o)
                    n_legal += 1
            if n_legal == 0:
                break
            qs = np.sort(q)
            best_a = np.argmax(q)
            if n_legal >= 2 and np.random.random() < keep and k < out.shape[0]:
                out[k] = (qs[3] - qs[2]) / max(abs(qs[3]), 1e-9)
                stage[k] = bb.max_exponent(s)
                k += 1
            o, _ = bb.move(s, best_a)
            s = bb.spawn(o)
    return out[:k], stage[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/main/nt_cetk2_a0.4/k2/seed0")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--keep", type=float, default=0.2)
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    bb.seed_numba(11)
    g, st = gaps_from_games(net.w, net.iso, args.games, args.keep)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    np.savez_compressed("results/summary/action_gap.npz", gap=g, stage=st)
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    rows = [dict(subset="all", n=len(g), **{f"q{int(100*q)}": float(np.quantile(g, q)) for q in qs},
                 frac_below_1pct=float((g < 0.01).mean()), frac_below_2pct=float((g < 0.02).mean()))]
    for lo, hi, lab in ((0, 10, "max<1024"), (10, 12, "1024-2048"), (12, 13, "4096"), (13, 16, ">=8192")):
        m = (st >= lo) & (st < hi)
        if m.sum() > 100:
            x = g[m]
            rows.append(dict(subset=lab, n=int(m.sum()), **{f"q{int(100*q)}": float(np.quantile(x, q)) for q in qs},
                             frac_below_1pct=float((x < 0.01).mean()), frac_below_2pct=float((x < 0.02).mean())))
    df = pd.DataFrame(rows)
    df.to_csv("results/summary/action_gap.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
