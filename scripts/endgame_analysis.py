"""Why do games die between 16384 and 32768? Move-by-move trace of the binary-counter quantities.

Binary-counter bound (tile sum S grows by 2 or 4 per move; merges keep S): the board holds at least
popcount(S) tiles. Just before 32768 is made, S ~ 32766 has popcount 14, so at least 14 of 16 cells are
forced to be occupied whatever the policy does. excess = #tiles - popcount(S) (unmerged duplicates /
fragmentation) must then be <= 2. This script measures, for the agent's own games:
  * where in the 16384 -> 32768 phase games die (progress x = S - S at first 16384, and chain level: how many
    consecutive powers 16384, 8192, 4096, ... were held at once),
  * excess as a function of popcount(S) (does the agent shed excess when the counter forces it to?),
  * the conversion probability from the moment 16384 is made, under different search policies, with several
    continuations per snapshot (same snapshots, common random numbers across policies).

uv run python scripts/endgame_analysis.py [run_dir] --games 1000 --policy 0
policy: 0 greedy | 1 2-ply | 2 2-ply + 3-ply if #empty <= 3 | 3 3-ply + 4-ply if #empty <= 1
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.search import expectimax as EX

CAP = 40_000  # max moves recorded per game


@njit(cache=False)
def _popc(x):
    c = 0
    while x:
        c += x & 1
        x >>= 1
    return c


@njit(cache=False)
def _present(b):
    """bitmask of exponents present on the board."""
    m = 0
    for i in range(16):
        e = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        if e:
            m |= 1 << np.int64(e)
    return m


@njit(cache=False)
def _chain_level(mask, top):
    """number of consecutive exponents top, top-1, ... present."""
    n = 0
    e = top
    while e >= 1 and (mask >> e) & 1:
        n += 1
        e -= 1
    return n


@njit(cache=False)
def act(w, iso, s, policy):
    if policy == 0:
        return NT.best_action(w, iso, s)
    e = bb.count_empty(s)
    if policy == 1:
        depth = 1
    elif policy == 2:
        depth = 2 if e <= 3 else 1
    else:
        depth = 3 if e <= 1 else 2
    best = -1e300
    best_a = -1
    for a in range(4):
        o, r = bb.move(s, a)
        if o != s:
            v = r + EX._chance(w, iso, o, depth)
            if best_a < 0 or v > best:
                best = v
                best_a = a
    return best_a


@njit(cache=False)
def play(w, iso, s, seed, policy, S_arr, n_arr, top_arr):
    """Play from s to the end; record per move tile sum, #tiles, max exponent. Returns (#moves, final board)."""
    np.random.seed(seed)
    t = 0
    while True:
        if t < S_arr.shape[0]:
            S_arr[t] = NT.tile_sum(s)
            n_arr[t] = 16 - bb.count_empty(s)
            top_arr[t] = bb.max_exponent(s)
        a = act(w, iso, s, policy)
        if a < 0:
            break
        o, _ = bb.move(s, a)
        s = bb.spawn(o)
        t += 1
    return t, s


@njit(cache=False, parallel=True)
def full_games(w, iso, n, seed0, policy):
    S = np.zeros((n, CAP), np.int64)
    N = np.zeros((n, CAP), np.int8)
    TOP = np.zeros((n, CAP), np.int8)
    T = np.zeros(n, np.int64)
    snap = np.zeros(n, np.uint64)       # board when 16384 first appears (0 if never)
    level = np.zeros(n, np.int64)       # max chain level from 16384 down, over the game
    level13 = np.zeros(n, np.int64)     # max chain level from 8192 down while 8192 is the max tile
    level12 = np.zeros(n, np.int64)     # max chain level from 4096 down while 4096 is the max tile
    final = np.zeros(n, np.uint64)
    for g in prange(n):
        np.random.seed(seed0 + g)
        s = bb.initial_board()
        t = 0
        lv = 0
        while True:
            if t < CAP:
                S[g, t] = NT.tile_sum(s)
                N[g, t] = 16 - bb.count_empty(s)
                TOP[g, t] = bb.max_exponent(s)
            if snap[g] == 0 and bb.max_exponent(s) >= 14:
                snap[g] = s
            if bb.max_exponent(s) >= 14:
                c = _chain_level(_present(s), 14)
                if c > lv:
                    lv = c
            mx = bb.max_exponent(s)
            if mx == 13:
                c = _chain_level(_present(s), 13)
                if c > level13[g]:
                    level13[g] = c
            if mx == 12:
                c = _chain_level(_present(s), 12)
                if c > level12[g]:
                    level12[g] = c
            a = act(w, iso, s, policy)
            if a < 0:
                break
            o, _ = bb.move(s, a)
            s = bb.spawn(o)
            t += 1
        T[g] = t
        level[g] = lv
        final[g] = s
    return S, N, TOP, T, snap, level, final, level13, level12


@njit(cache=False, parallel=True)
def conversions(w, iso, snaps, reps, seed0, policy):
    """From each snapshot, reps continuations: did the game make 32768? and progress S_end - S_snap."""
    n = snaps.shape[0]
    made = np.zeros((n, reps), np.bool_)
    prog = np.zeros((n, reps), np.int64)
    for k in prange(n * reps):
        i = k // reps
        j = k % reps
        np.random.seed(seed0 + 7919 * i + j)
        s = snaps[i]
        s0 = NT.tile_sum(s)
        while True:
            if bb.max_exponent(s) >= 15:
                made[i, j] = True
                break
            a = act(w, iso, s, policy)
            if a < 0:
                break
            o, _ = bb.move(s, a)
            s = bb.spawn(o)
        prog[i, j] = NT.tile_sum(s) - s0
    return made, prog


def death_shape(b):
    """Shape of the terminal board: duplicated exponents, corner, monotone snake chain length."""
    ex = [int((int(b) >> (4 * i)) & 0xF) for i in range(16)]
    cnt = np.bincount(ex, minlength=16)
    dups = [e for e in range(1, 16) if cnt[e] >= 2]
    top = max(ex)
    corner = top in (ex[0], ex[3], ex[12], ex[15])
    return dict(dup_max_exp=max(dups) if dups else 0, dup_tiles=int(sum(max(c - 1, 0) for c in cnt[1:])),
                n_distinct=int((cnt[1:] > 0).sum()), max_in_corner=bool(corner),
                big_dup=bool(any(e >= 8 for e in dups)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/runs/ext3/best_8x6_tc_1M/k2/seed0")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--policy", type=int, default=0)
    ap.add_argument("--conv-policies", type=int, nargs="*", default=[])
    ap.add_argument("--snaps", type=int, default=200)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    net = NT.NTupleNet.load(Path(args.run) / "weights.npz")
    out = Path("results/summary/endgame")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S, N, TOP, T, snap, level, final, level13, level12 = full_games(net.w, net.iso, args.games, 424242, args.policy)
    print(f"played {args.games} games (policy {args.policy}) in {time.time()-t0:.0f}s; mean length {T.mean():.0f}", flush=True)
    reached = snap > 0
    rows = []
    # per-game summary
    for g in range(args.games):
        L = min(T[g], CAP)
        s_end = int(NT.tile_sum(np.uint64(final[g])))
        n_end = 16 - bb.count_empty(np.uint64(final[g]))
        i16 = int(np.argmax(TOP[g, :L] >= 14)) if reached[g] else -1
        rows.append(dict(game=g, moves=int(T[g]), max_exp=int(bb.max_exponent(np.uint64(final[g]))),
                         S_end=s_end, pop_end=bin(s_end).count("1"), tiles_end=n_end,
                         excess_end=n_end - bin(s_end).count("1"),
                         reached_16384=bool(reached[g]), chain_level=int(level[g]),
                         progress=(s_end - int(S[g, i16])) if reached[g] else np.nan,
                         **death_shape(np.uint64(final[g]))))
    df = pd.DataFrame(rows)
    df["chain_level13"] = level13
    df["chain_level12"] = level12
    # stage-by-stage conversion: P(level >= k+1 | level >= k); for the 8192 / 4096 phases, completing the
    # phase (making the next max tile) counts as passing every remaining level
    conv_rows = []
    for name, col, top, nxt in (("4096 phase", "chain_level12", 12, 13), ("8192 phase", "chain_level13", 13, 14),
                                ("16384 phase", "chain_level", 14, 15)):
        made_next = df.max_exp >= nxt
        lv = np.where(made_next, 99, df[col].values)
        entered = df.max_exp >= top
        for k in range(1, 8):
            a = (entered & (lv >= k)).sum()
            b = (entered & (lv >= k + 1)).sum()
            conv_rows.append(dict(phase=name, holding=k, building=f"2^{top - k}", n=int(a),
                                  p_next_level=b / a if a else np.nan))
    cv = pd.DataFrame(conv_rows)
    cv.to_csv(out / f"stage_conversion_p{args.policy}{args.tag}.csv", index=False)
    print(cv.pivot(index="holding", columns="phase", values="p_next_level").round(3).to_string())
    df.to_csv(out / f"games_p{args.policy}{args.tag}.csv", index=False)
    r = df[df.reached_16384]
    print(f"reach 16384 {df.reached_16384.mean():.3f}  reach 32768 {(df.max_exp >= 15).mean():.3f}")
    print("progress after 16384 (S_end - S_16384, 16384 needed): quantiles",
          np.nanpercentile(r.progress, [10, 25, 50, 75, 90]).round(0))
    print("chain level reached (1 = 16384 only, 2 = +8192, 3 = +4096 ...):")
    print(r.chain_level.value_counts(normalize=True).sort_index().round(3).to_string())
    print("at death: popcount(S) mean %.2f, excess mean %.2f" % (df.pop_end.mean(), df.excess_end.mean()))
    print("late-phase deaths (reached 16384): largest duplicated exponent at death:")
    print(r.dup_max_exp.value_counts(normalize=True).sort_index().round(3).to_string())
    print("  share with a duplicated tile >= 256: %.3f; max in corner %.3f; distinct exps %.1f; dup tiles %.1f"
          % (r.big_dup.mean(), r.max_in_corner.mean(), r.n_distinct.mean(), r.dup_tiles.mean()))
    print("  by chain level: progress median / big_dup share")
    print(r.groupby("chain_level").agg(n=("game", "size"), progress=("progress", "median"),
                                       big_dup=("big_dup", "mean"), dup_max=("dup_max_exp", "median")).round(2).to_string())
    # excess as a function of popcount(S), late phase (max >= 16384) vs before
    rec = []
    for g in range(args.games):
        L = min(T[g], CAP)
        s = S[g, :L]
        p = np.array([bin(int(x)).count("1") for x in s])
        exc = N[g, :L].astype(np.int64) - p
        late = TOP[g, :L] >= 14
        rec.append(pd.DataFrame(dict(pop=p, excess=exc, late=late, empty=16 - N[g, :L])))
    ex = pd.concat(rec)
    tab = ex.groupby(["late", "pop"]).agg(n=("excess", "size"), excess_mean=("excess", "mean"),
                                          excess_p90=("excess", lambda v: np.percentile(v, 90)),
                                          empty_mean=("empty", "mean"),
                                          p_empty0=("empty", lambda v: (v == 0).mean())).reset_index()
    tab.to_csv(out / f"excess_by_pop_p{args.policy}{args.tag}.csv", index=False)
    print(tab[tab.n > 200].round(2).to_string(index=False))
    # conversion experiment from 16384 snapshots
    snaps = snap[reached][: args.snaps]
    conv = []
    for pol in args.conv_policies:
        t0 = time.time()
        made, prog = conversions(net.w, net.iso, snaps, args.reps, 99, pol)
        pi = made.mean(1)
        conv.append(dict(policy=pol, snaps=len(snaps), reps=args.reps, p_32768=made.mean(),
                         se=pi.std(ddof=1) / np.sqrt(len(pi)), frac_snaps_never=(pi == 0).mean(),
                         frac_snaps_always=(pi == 1).mean(), median_progress=float(np.median(prog)),
                         wall_s=time.time() - t0))
        print(conv[-1], flush=True)
    if conv:
        pd.DataFrame(conv).to_csv(out / f"conversion{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
