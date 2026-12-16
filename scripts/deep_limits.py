"""Where do the deep agents lose, compared with n-tuple agents? Error rate and regret by action gap.

Policy agreement is not diagnostic in 2048: two strong n-tuple networks agree on only 57-64% of moves,
because most decisions are near-ties (median relative action gap ~0.5%). What separates strong from weak
agents is WHICH decisions they get wrong. Every agent plays its own games; a fixed reference (strongest
n-tuple network, 1-ply: Q_ref(s,a) = r + V_ref(M(s,a))) scores every legal move of sampled decisions:
    relative gap   g = (Q_ref(best) - Q_ref(second)) / |Q_ref(best)|
    relative regret  = (Q_ref(best) - Q_ref(agent's move)) / |Q_ref(best)|
and we report, per agent, the error rate and the share of total regret in each gap bin. A "noise floor"
agent (value error sigma) errs mostly where g < sigma; an agent that misunderstands the game errs also on
clear decisions (large g).

uv run python scripts/deep_limits.py -> results/summary/deep_limits.csv
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb

spec = importlib.util.spec_from_file_location("fa", Path(__file__).with_name("failure_atlas.py"))
FA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FA)

REF = "results/runs/ext3/best_8x6_tc_1M/k2/seed0"
AGENTS = [
    ("greedy (immediate reward)", "baseline", "greedy"),
    ("DQN", "run", "results/runs/main/dqn/none/seed0"),
    ("DDQN+", "run", "results/runs/main/ddqn_plus/none/seed0"),
    ("PPO", "run", "results/runs/main/ppo/none/seed0"),
    ("afterstate CNN (MC)", "run", "results/runs/main/afterstate/none/seed0"),
    ("afterstate CNN onehot+aux", "run", "results/runs/representation/rep_aux_cnn/none/seed0"),
    ("n-tuple TD (decayed)", "run", "results/runs/main/nt_sampled_a0.2_decay/none/seed1"),
    ("n-tuple TC+CET", "run", "results/runs/ext/tc_a1.0/k2/seed0"),
]
BINS = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2, np.inf]


@njit(cache=False, parallel=True)
def ref_q(w, iso, states):
    N = states.shape[0]
    q = np.full((N, 4), -np.inf)
    for n in prange(N):
        s = states[n]
        for a in range(4):
            o, r = bb.move(s, a)
            if o != s:
                q[n, a] = r + NT.value(w, iso, o)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--target-states", type=int, default=30000)
    args = ap.parse_args()
    ref = NT.NTupleNet.load(Path(REF) / "weights.npz")
    rows = []
    for label, kind, src in AGENTS:
        pol = FA.make_policy(kind, src)
        _, _, _, pl, _ = FA.play_and_record(pol, 8, 0.0, seed=1)
        keep = min(1.0, args.target_states / max(1.0, pl.mean() * args.games))
        st, ac, sc, ln, _ = FA.play_and_record(pol, args.games, keep, seed=2026)
        q = ref_q(ref.w, ref.iso, st)
        srt = np.sort(q, 1)[:, ::-1]
        best = srt[:, 0]
        gap = (srt[:, 0] - srt[:, 1]) / np.maximum(np.abs(best), 1.0)
        qa = q[np.arange(len(st)), ac]
        rreg = (best - qa) / np.maximum(np.abs(best), 1.0)
        err = rreg > 1e-12
        tot = rreg.sum()
        row = dict(agent=label, score=sc.mean(), judged=len(st), error_rate=err.mean(), rel_regret_per_move=rreg.mean(),
                   frac_moves_rel_regret_gt_5pct=(rreg > 0.05).mean())
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (gap >= lo) & (gap < hi)
            tag = f"{lo:g}-{hi:g}"
            row[f"share_decisions_{tag}"] = m.mean()
            row[f"err_{tag}"] = err[m].mean() if m.any() else np.nan
            row[f"regret_share_{tag}"] = rreg[m].sum() / tot if tot > 0 else np.nan
        rows.append(row)
        print(f"{label:28s} score {sc.mean():8.0f} err {err.mean():.3f} rel-regret/move {rreg.mean():.4f} "
              f"moves losing >5%: {(rreg > 0.05).mean():.3f}", flush=True)
        print("   error rate by gap bin: " + "  ".join(
            f"{lo:g}-{hi:g}: {row[f'err_{lo:g}-{hi:g}']:.2f}" for lo, hi in zip(BINS[:-1], BINS[1:])), flush=True)
        print("   regret share by bin:   " + "  ".join(
            f"{lo:g}-{hi:g}: {row[f'regret_share_{lo:g}-{hi:g}']:.2f}" for lo, hi in zip(BINS[:-1], BINS[1:])), flush=True)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("results/summary/deep_limits.csv", index=False)


if __name__ == "__main__":
    main()
