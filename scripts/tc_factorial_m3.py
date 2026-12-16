"""Causal decomposition of the CET x TC interaction on merge3 (Threes-style), the twin of tc_factorial.py.

Each TC update needs the error that moves the weight (delta_w) and the error that feeds the per-weight
step-size accumulators (delta_b; E_i += step, A_i += |step|, beta_i = |E_i| / A_i). Both the sampled target
y_s = r_ins + g(s', h') and the chance-exact target y_c = E[r_ins + g(s', h')] (line x value x next hint)
are computed at every update and crossed:

    cell <beta source><target>:  ss = plain TC, cc = CET TC, cs = CET step sizes + sampled targets,
                                 sc = sampled step sizes + CET targets.

2048 result (200k episodes, 3 seeds): both channels help about equally and add up (ss 153k, cs 157k, sc 157k,
cc 162k). In merge3 the CET gain under TC is much larger (+56% vs +7%), so: which channel carries it?

uv run python scripts/tc_factorial_m3.py --cell cs --seed 0 --episodes 1000000
-> results/summary/tc_factorial_m3/<cell>_s<seed>.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

from g2048.agents import ntuple as NT
from g2048.merge3 import engine as E
from g2048.merge3 import ntuple3 as N3
from g2048.merge3.train import summarize


@njit(cache=False)
def _tc_update(w, Ea, Aa, iso, b, alpha, delta_w, delta_b):
    """Weights move by alpha * beta * delta_w / PS; accumulators see delta_b / PS (cf. NT.update_tc_abs)."""
    P, S, L = iso.shape
    sw = delta_w / (P * S)
    sb = delta_b / (P * S)
    asb = abs(sb)
    for p in range(P):
        for s in range(S):
            idx = 0
            for k in range(L):
                idx |= np.int64((b >> np.uint64(4 * iso[p, s, k])) & np.uint64(0xF)) << (4 * k)
            a_ = Aa[p, idx]
            beta = 1.0 if a_ <= 0.0 else abs(Ea[p, idx]) / a_
            w[p, idx] += alpha * beta * sw
            Ea[p, idx] += sb
            Aa[p, idx] += asb


@njit(cache=False)
def train_block(W, tcE, tcA, iso, n, alpha, beta_cet, target_cet, buf_after, buf_next, buf_info, buf_ins):
    scores = np.zeros(n)
    deck = np.zeros(3, dtype=np.int64)
    cap = buf_after.shape[0]
    sq = 0.0
    nu = 0
    for ep in range(n):
        s, h = E.initial_state(deck)
        T = 0
        while True:
            a = N3.best_action(W, iso, s, h)
            if a < 0:
                break
            after, r, mask = E.move(s, a)
            d0, d1, d2 = deck[0], deck[1], deck[2]
            s2, j, code, h2, ins = E.chance(after, a, mask, h, deck)
            if T < cap:
                buf_after[T] = after
                buf_next[T] = s2
                buf_info[T] = N3.pack(a, mask, h, d0, d1, d2, j, code, h2)
                buf_ins[T] = ins
            T += 1
            s = s2
            h = h2
        scores[ep] = E.board_score(s)
        for t in range(min(T, cap) - 1, -1, -1):
            after = buf_after[t]
            a, mask, ht, d0, d1, d2, j, code, h2 = N3.unpack(buf_info[t])
            v = NT.value(W[ht], iso, after)
            ys = buf_ins[t] + N3.g_value(W, iso, buf_next[t], h2)
            yc, _, _ = N3.chance_moments(W, iso, after, a, mask, ht, d0, d1, d2, 1, j, code, h2)
            dw = (yc if target_cet else ys) - v
            db = (yc if beta_cet else ys) - v
            _tc_update(W[ht], tcE[ht], tcA[ht], iso, after, alpha, dw, db)
            sq += dw * dw
            nu += 1
    return scores, sq / max(nu, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["ss", "cc", "cs", "sc"], required=True, help="<beta source><target>")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=1_000_000)
    ap.add_argument("--eval-at", type=int, nargs="*", default=[50000, 100000, 200000, 500000, 1000000])
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--final-games", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    beta_cet, target_cet = args.cell[0] == "c", args.cell[1] == "c"
    out = Path("results/summary/tc_factorial_m3")
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    E.seed_numba(args.seed)
    net = N3.Merge3Net(tc=True)
    log, done, t0 = [], 0, time.time()
    cps = sorted({c for c in args.eval_at if c <= args.episodes} | {args.episodes})
    for cp in cps:
        tr = []
        while done < cp:
            n = min(1000, cp - done)
            sc, mse = train_block(net.W, net.tcE, net.tcA, net.iso, n, args.alpha, beta_cet, target_cet,
                                  net._after, net._next, net._info, net._ins)
            tr.append(sc)
            done += n
        a = net.tcA.ravel()
        coh = float(np.abs(net.tcE.ravel()).sum() / max(a.sum(), 1e-12))
        ng = args.final_games if done == args.episodes else args.eval_games
        ev = summarize(*net.play(ng, 10_000 + done))
        row = dict(episodes=done, train_score=float(np.concatenate(tr)[-1000:].mean()), td_mse=float(mse),
                   coh_weighted=coh, wall=time.time() - t0,
                   **{k: v for k, v in ev.items() if k in ("eval_mean", "eval_ci95_lo", "eval_ci95_hi",
                                                           "eval_reach_768", "eval_reach_1536", "eval_reach_3072")})
        log.append(row)
        print(f"[m3 {args.cell} s{args.seed}] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})}",
              flush=True)
    (out / f"{args.cell}_s{args.seed}.json").write_text(json.dumps(dict(args=vars(args), log=log), indent=1))


if __name__ == "__main__":
    main()
