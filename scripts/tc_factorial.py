"""Causal decomposition of the CET x TC interaction (2048, 4x6 n-tuple, TC alpha 1.0).

Each TC update needs two things: the error that moves the weight, and the error that feeds the per-weight
step-size accumulators (E_i += step, A_i += |step|, beta_i = |E_i| / A_i). CET could help a TC learner
through either. We compute both the sampled target y_s = g(s') and the chance-exact target y_c = E_c g(c)
at every update and cross them:

    beta source  x  target  ->  4 cells
    sampled  / sampled      = plain TC              (cell ss)
    CET      / CET          = CET TC                (cell cc)
    CET      / sampled      = step-size effect only (cell cs: CET-quality step sizes, noisy targets)
    sampled  / CET          = target effect only    (cell sc: noisy step sizes, clean targets)

Step-size mechanism predicts cs ~ cc > sc ~ ss; target-noise mechanism predicts sc ~ cc > cs ~ ss.

uv run python scripts/tc_factorial.py --cell cs --seed 0 --episodes 200000
-> results/summary/tc_factorial/<cell>_s<seed>.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

from g2048.agents import ntuple as NT
from g2048.agents.common import evaluate_policy
from g2048.env import bitboard as bb


@njit(cache=False)
def _tc_update(w, E, A, iso, b, alpha, delta_w, delta_b):
    """Weights move by alpha * beta * delta_w / PS; accumulators see delta_b / PS."""
    P, S, L = iso.shape
    sw = delta_w / (P * S)
    sb = delta_b / (P * S)
    asb = abs(sb)
    for p in range(P):
        for s in range(S):
            idx = 0
            for k in range(L):
                idx |= np.int64((b >> np.uint64(4 * iso[p, s, k])) & np.uint64(0xF)) << (4 * k)
            a_ = A[p, idx]
            beta = 1.0 if a_ <= 0.0 else abs(E[p, idx]) / a_
            w[p, idx] += alpha * beta * sw
            E[p, idx] += sb
            A[p, idx] += asb


@njit(cache=False)
def train_block(w, E, A, iso, n, alpha, K, beta_cet, target_cet, buf_a, buf_n):
    scores = np.zeros(n)
    sq = 0.0
    nu = 0
    cap = buf_a.shape[0]
    for ep in range(n):
        s = bb.initial_board()
        T = 0
        sc = 0.0
        while True:
            a = NT.best_action(w, iso, s)
            if a < 0:
                break
            o, r = bb.move(s, a)
            sc += r
            nx = bb.spawn(o)
            if T < cap:
                buf_a[T] = o
                buf_n[T] = nx
            T += 1
            s = nx
        scores[ep] = sc
        for t in range(min(T, cap) - 1, -1, -1):
            o = buf_a[t]
            v = NT.value(w, iso, o)
            ys = NT.g_value(w, iso, buf_n[t])
            yc = NT.cet_target(w, iso, o, K)
            dw = (yc if target_cet else ys) - v
            db = (yc if beta_cet else ys) - v
            _tc_update(w, E, A, iso, o, alpha, dw, db)
            sq += dw * dw
            nu += 1
    return scores, sq / max(nu, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["ss", "cc", "cs", "sc"], required=True, help="<beta source><target>")
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=200_000)
    ap.add_argument("--eval-at", type=int, nargs="*", default=[20000, 50000, 100000, 200000])
    ap.add_argument("--final-games", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    beta_cet, target_cet = args.cell[0] == "c", args.cell[1] == "c"
    out = Path("results/summary/tc_factorial")
    out.mkdir(parents=True, exist_ok=True)
    bb.seed_numba(args.seed)
    net = NT.NTupleNet(tc=True)
    buf_a = np.zeros(200_000, np.uint64)
    buf_n = np.zeros(200_000, np.uint64)
    log, done, t0 = [], 0, time.time()
    for cp in sorted(c for c in args.eval_at if c <= args.episodes) + ([args.episodes] if args.episodes not in args.eval_at else []):
        while done < cp:
            n = min(1000, cp - done)
            sc, mse = train_block(net.w, net.tcE, net.tcA, net.iso, n, args.alpha, args.K, beta_cet, target_cet, buf_a, buf_n)
            done += n
        a = net.tcA.ravel()
        coh = float(np.abs(net.tcE.ravel()).sum() / max(a.sum(), 1e-12))
        ev, _ = evaluate_policy(net.policy(), 1000 if done < args.episodes else args.final_games, seed=10_000 + done)
        row = dict(episodes=done, train_score=float(sc.mean()), td_mse=float(mse), coh_weighted=coh,
                   wall=time.time() - t0, **{k: v for k, v in ev.items() if k in ("eval_mean", "eval_reach_8192", "eval_reach_16384")})
        log.append(row)
        print(f"[{args.cell} s{args.seed}] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})}", flush=True)
    (out / f"{args.cell}_s{args.seed}.json").write_text(json.dumps(dict(args=vars(args), log=log), indent=1))


if __name__ == "__main__":
    main()
