"""Do mistakes in some phases propagate into worse outcomes? Paired mistake-injection experiment.

Hypothesis tested (user's): the n-tuple agent fails when the grid is sparse (the opening) or right after a
very large tile is made, and mistakes made then propagate into worse outcomes.

For each phase, every game is played twice from the same seed: once purely greedy, once with exactly ONE
injected mistake, the agent's own second-best move (a realistic near-miss), at a random eligible moment of
that phase. Spawns use the same random-number stream in both copies (the engine draws a fixed number of
random numbers per move), so the paired score difference isolates the damage of that single mistake.
Phases (evaluated on the state before the move):
    opening      max tile < 512
    sparse       >= 10 empty cells, max tile >= 512 (sparse but not the opening: after big merges)
    post_merge   within 30 moves after the max tile grew to >= 2048 ("a very large tile was just made")
    mid          4..9 empty cells, not post_merge
    dense        <= 3 empty cells, not post_merge
Also reports the agent's natural frequency of each phase and the per-phase relative action gap, so damage
per mistake x mistake frequency gives each phase's share of the total loss.

uv run python scripts/mistake_propagation.py [run_dir] -> results/summary/mistake_propagation.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb

PHASES = ["opening", "sparse", "post_merge", "mid", "dense"]


@njit(cache=False)
def _phase(s, since_big):
    e = bb.count_empty(s)
    m = bb.max_exponent(s)
    if m < 9:
        return 0
    if since_big >= 0 and since_big < 30:
        return 2
    if e >= 10:
        return 1
    if e >= 4:
        return 3
    return 4


@njit(cache=False)
def _ranked(w, iso, s):
    q = np.full(4, -np.inf)
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            q[a] = r + NT.value(w, iso, o)
    order = np.argsort(-q)
    return order, q


@njit(cache=False)
def play(w, iso, seed, inject_phase, p_pick, multi=False):
    """Greedy game; if inject_phase >= 0, play the 2nd-best move once at a random eligible step.
    Returns (score, injected?, step of injection, phase counts[5])."""
    np.random.seed(seed)
    s = bb.initial_board()
    score = 0.0
    done_inject = False
    t = 0
    t_inj = -1
    since_big = -1
    prev_max = bb.max_exponent(s)
    counts = np.zeros(5, np.int64)
    n_inj = 0
    pick_rng = np.uint64(seed * 2654435761 + 12345)  # separate stream: injection choice must not
    while True:                                       # perturb the spawn random numbers
        order, q = _ranked(w, iso, s)
        if q[order[0]] == -np.inf:
            break
        ph = _phase(s, since_big)
        counts[ph] += 1
        a = order[0]
        if inject_phase >= 0 and (multi or not done_inject) and ph == inject_phase and q[order[1]] > -np.inf:
            pick_rng = pick_rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u = np.float64(pick_rng >> np.uint64(11)) / 9007199254740992.0
            if u < p_pick:
                a = order[1]
                done_inject = True
                t_inj = t if t_inj < 0 else t_inj
                n_inj += 1
        o, r = bb.move(s, a)
        score += r
        s = bb.spawn(o)
        t += 1
        m = bb.max_exponent(s)
        if m > prev_max:
            prev_max = m
            if m >= 11:
                since_big = 0
        elif since_big >= 0:
            since_big += 1
    return score, done_inject, n_inj, counts


@njit(cache=False, parallel=True)
def paired(w, iso, n, inject_phase, p_pick, seed0):
    base = np.zeros(n)
    inj = np.zeros(n)
    ok = np.zeros(n, np.bool_)
    for g in prange(n):
        b, _, _, _ = play(w, iso, seed0 + g, -1, 0.0)
        x, d, _, _ = play(w, iso, seed0 + g, inject_phase, p_pick)
        base[g] = b
        inj[g] = x
        ok[g] = d
    return base, inj, ok


@njit(cache=False, parallel=True)
def paired_multi(w, iso, n, inject_phase, rate, seed0):
    base = np.zeros(n)
    inj = np.zeros(n)
    k = np.zeros(n)
    for g in prange(n):
        b, _, _, _ = play(w, iso, seed0 + g, -1, 0.0)
        x, _, m, _ = play(w, iso, seed0 + g, inject_phase, rate, True)
        base[g] = b
        inj[g] = x
        k[g] = m
    return base, inj, k


@njit(cache=False, parallel=True)
def phase_stats(w, iso, n, seed0):
    counts = np.zeros((n, 5), np.int64)
    for g in prange(n):
        _, _, _, c = play(w, iso, seed0 + g, -1, 0.0)
        counts[g] = c
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext/tc_a1.0/k2/seed0")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--multi", type=float, default=0.0, help="rate of 2nd-best moves at every step of the phase")
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    cnt = phase_stats(net.w, net.iso, 200, 10_000).sum(0)
    freq = cnt / cnt.sum()
    rows = []
    if args.multi > 0:
        for k, ph in enumerate(PHASES):
            if freq[k] == 0:
                continue
            base, inj, m = paired_multi(net.w, net.iso, args.games, k, args.multi, 70_000)
            d = base - inj
            boot = [np.mean(d[i]) / np.mean(m[i]) for i in
                    (np.random.default_rng(j).integers(0, len(d), len(d)) for j in range(2000))]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(phase=ph, natural_freq=freq[k], rate=args.multi, mistakes_per_game=m.mean(),
                             base_mean=base.mean(), total_damage=d.mean(), rel_total_damage=d.mean() / base.mean(),
                             damage_per_mistake=d.mean() / max(m.mean(), 1e-9), ci_lo=lo, ci_hi=hi,
                             rel_damage_per_mistake=d.mean() / max(m.mean(), 1e-9) / base.mean()))
            print(rows[-1], flush=True)
        df = pd.DataFrame(rows)
        df.to_csv("results/summary/mistake_propagation_multi.csv", index=False)
        print(df.round(5).to_string(index=False))
        return
    for k, ph in enumerate(PHASES):
        p_pick = 0.05 if ph in ("opening", "post_merge") else 0.01
        base, inj, ok = paired(net.w, net.iso, args.games, k, p_pick, 50_000)
        d = (inj - base)[ok]
        lo, hi = np.percentile([np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(2000)], [2.5, 97.5])
        rows.append(dict(phase=ph, natural_freq=freq[k], n_pairs=int(ok.sum()), base_mean=base[ok].mean(),
                         damage_per_mistake=-d.mean(), ci_lo=-hi, ci_hi=-lo,
                         rel_damage=-d.mean() / base[ok].mean(), frac_games_hurt=(d < 0).mean(),
                         frac_games_unchanged=(d == 0).mean()))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/summary/mistake_propagation.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
