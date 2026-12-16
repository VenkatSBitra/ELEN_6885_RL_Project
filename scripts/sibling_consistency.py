"""Do a learner's random errors cancel when it compares two moves? A test that needs no true values.

Train the same algorithm twice (two seeds) and ask the two networks about the same positions. Their
disagreement is the random part of each network's error. Split it into two parts:

    level disagreement   L = |Q_i(s,a1) - Q_j(s,a1)| / level            (about the value of one move)
    move disagreement    D = |[Q_i(s,a1) - Q_i(s,a2)] - [Q_j(s,a1) - Q_j(s,a2)]| / level
                                                                         (about the difference between two moves)

with a1, a2 the best and second-best moves of a fixed strong reference player, and level the mean |Q(s,a1)|
of the two networks. A decision only depends on the difference, so only D matters for play. If the random
errors of sibling afterstates are independent, D is about sqrt(2) * L. If they are shared, D << L.
We also report rho, the correlation of the two seeds' disagreement on a1 and on a2, the fraction of positions
where D is larger than the reference gap (the decision is then decided by noise), and how often the two seeds
pick the same move, by reference gap.

For n-tuple networks we also count how many of the table lookups (patterns x 8 symmetries) are identical for
the two sibling afterstates: those entries add exactly the same error to both moves.

Positions: greedy games of the strongest n-tuple network (8x6 TC CET), the reference that also gives the gap.

uv run python scripts/sibling_consistency.py  ->  results/summary/sibling_consistency.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.loaders import load_run

_here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dl", _here / "deep_limits.py")
DL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DL)
FA = DL.FA

REF = DL.REF
ALGOS = [  # label, kind, run dirs (one per seed)
    # seeds 2-4 were retrained on the desktop (bit-identical scores and move counts to the laptop runs)
    ("n-tuple 4x6, decayed step", "ntuple", [f"results/runs/main/nt_sampled_a0.2_decay/none/seed{s}" for s in (0, 1)]
     + [f"results/runs/nt_seeds_5080/nt_sampled_a0.2_decay/none/seed{s}" for s in (2, 3, 4)]),
    ("n-tuple 4x6, TC + CET", "ntuple", [f"results/runs/ext/tc_a1.0/k2/seed{s}" for s in (0, 1)]
     + ["results/runs/nt_seeds_5080/tc_a1.0/k2/seed2"]),
    ("Afterstate CNN (MC)", "deep", [f"results/runs/main/afterstate/none/seed{s}" for s in (0, 1, 2)]),
    ("Afterstate CNN + 3 planes", "deep", [f"results/runs/representation/rep_aux_cnn/none/seed{s}" for s in (0, 1, 2)]),
    ("DQN", "deep", [f"results/runs/main/dqn/none/seed{s}" for s in (0, 1, 2)]),
    ("DDQN+", "deep", [f"results/runs/main/ddqn_plus/none/seed{s}" for s in (0, 1, 2)]),
]
GAP_BINS = [0, 0.002, 0.005, 0.02, 0.05, np.inf]
CHUNK = 16384  # keep forwards small (Apple MPS limit; harmless on CUDA)


def q_values(kind: str, run: str, states: np.ndarray) -> np.ndarray:
    """Q(s, a) = R(s, a) + V(afterstate) (or the DQN head) for every action; -inf for illegal moves."""
    if kind == "ntuple":
        net = NT.NTupleNet.load(Path(run) / "weights.npz")
        return DL.ref_q(net.w, net.iso, states)
    ag = load_run(run)
    out = []
    with torch.no_grad():
        for i in range(0, len(states), CHUNK):
            b = states[i:i + CHUNK]
            if ag.kind == "afterstate":
                v, _ = ag.obj.move_values(b)
                q = v.cpu().numpy().astype(np.float64)
            else:  # dqn
                q = ag.obj.q_raw(b).cpu().numpy().astype(np.float64)
            out.append(q)
    q = np.concatenate(out)
    legal = bb.legal_mask_batch(np.ascontiguousarray(states, dtype=np.uint64))
    return np.where(legal, q, -np.inf)


def lookup_indices(iso: np.ndarray, boards: np.ndarray) -> np.ndarray:
    """Table index of every (pattern, symmetry) lookup: (N, P*8)."""
    e = bb.exponents_batch(np.ascontiguousarray(boards, dtype=np.uint64)).astype(np.int64)  # (N, 16)
    P, S, L = iso.shape
    idx = np.zeros((len(boards), P * S), dtype=np.int64)
    for p in range(P):
        for s in range(S):
            cells = iso[p, s]
            v = np.zeros(len(boards), dtype=np.int64)
            for k in range(L):
                v = v * 16 + e[:, cells[k]]
            idx[:, p * S + s] = v
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--target-states", type=int, default=40000)
    ap.add_argument("--out", default="results/summary/sibling_consistency.csv")
    ap.add_argument("--max-tile", type=int, default=0,
                    help="keep only positions whose largest tile is at most this (0 = all). The deep networks rarely "
                         "pass the 1024 tile, so --max-tile 1024 tests them on boards they know.")
    args = ap.parse_args()

    ref = NT.NTupleNet.load(Path(REF) / "weights.npz")
    pol = FA.make_policy("run", REF)
    _, _, _, pl, _ = FA.play_and_record(pol, 4, 0.0, seed=1)
    keep = min(1.0, args.target_states / max(1.0, pl.mean() * args.games))
    if args.max_tile:
        keep = 1.0
    states, _, scores, _, _ = FA.play_and_record(pol, args.games, keep, seed=777)
    if args.max_tile:
        expo = (states[:, None] >> (4 * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(15)
        states = states[expo.max(1) <= int(np.log2(args.max_tile))]
        if len(states) > args.target_states:
            states = states[np.random.default_rng(0).choice(len(states), args.target_states, replace=False)]
        print(f"kept {len(states)} positions with largest tile <= {args.max_tile}", flush=True)
    qr = DL.ref_q(ref.w, ref.iso, states)
    ok = np.isfinite(qr).sum(1) >= 2
    states, qr = states[ok], qr[ok]
    order = np.argsort(-qr, 1)
    a1, a2 = order[:, 0], order[:, 1]
    rows_idx = np.arange(len(states))
    best = qr[rows_idx, a1]
    gap = (best - qr[rows_idx, a2]) / np.maximum(np.abs(best), 1.0)
    print(f"{len(states)} positions from {args.games} reference games (mean score {scores.mean():.0f}); "
          f"median gap {np.median(gap):.4f}", flush=True)

    # shared lookups between the two sibling afterstates (n-tuple structure; same for every 4x6 network)
    A, R, L = bb.all_moves_batch(np.ascontiguousarray(states, dtype=np.uint64))
    shared = {}
    for name, net in [("4x6", NT.NTupleNet.load(Path(ALGOS[0][2][0]) / "weights.npz")), ("8x6", ref)]:
        i1 = lookup_indices(net.iso, A[rows_idx, a1])
        i2 = lookup_indices(net.iso, A[rows_idx, a2])
        shared[name] = float((i1 == i2).mean())
        print(f"shared table lookups between the two best afterstates ({name}): {shared[name]:.3f}", flush=True)

    rows = []
    for label, kind, runs in ALGOS:
        runs = [r for r in runs if Path(r).exists()]
        Q = [q_values(kind, r, states) for r in runs]
        for (i, qi), (j, qj) in itertools.combinations(enumerate(Q), 2):
            lvl = 0.5 * (np.abs(qi[rows_idx, a1]) + np.abs(qj[rows_idx, a1]))
            lvl = np.maximum(lvl, 1.0)
            e1 = (qi[rows_idx, a1] - qj[rows_idx, a1]) / lvl
            e2 = (qi[rows_idx, a2] - qj[rows_idx, a2]) / lvl
            Ld, Dd = np.abs(e1), np.abs(e1 - e2)
            same = qi.argmax(1) == qj.argmax(1)
            row = dict(algorithm=label, seed_i=i, seed_j=j, positions=len(states),
                       level_disagreement=float(np.median(Ld)), move_disagreement=float(np.median(Dd)),
                       ratio=float(np.median(Dd) / max(np.median(Ld), 1e-12)), rho=float(np.corrcoef(e1, e2)[0, 1]),
                       frac_noise_above_gap=float((Dd > gap).mean()), same_move=float(same.mean()),
                       shared_lookups=shared["4x6"] if kind == "ntuple" else np.nan)
            for lo, hi in zip(GAP_BINS[:-1], GAP_BINS[1:]):
                m = (gap >= lo) & (gap < hi)
                row[f"same_move_gap_{lo:g}-{hi:g}"] = float(same[m].mean())
                row[f"share_gap_{lo:g}-{hi:g}"] = float(m.mean())
            rows.append(row)
            print(f"{label:28s} seeds {i}-{j}: level {row['level_disagreement']:.4f}  move {row['move_disagreement']:.4f}  "
                  f"ratio {row['ratio']:.3f}  rho {row['rho']:.3f}  noise>gap {row['frac_noise_above_gap']:.3f}  "
                  f"same move {row['same_move']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summ = df.groupby("algorithm", sort=False).mean(numeric_only=True)
    cols = ["level_disagreement", "move_disagreement", "ratio", "rho", "frac_noise_above_gap", "same_move"] + \
        [c for c in df.columns if c.startswith("same_move_gap")]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ[cols].to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
