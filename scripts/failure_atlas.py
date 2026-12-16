"""Failure atlas: where, how and why does each method lose?

Every agent plays its own games. A fixed reference ("oracle": a strong n-tuple value function from an
independent training seed + exact 2-ply expectimax) scores every legal move of sampled decisions:

    regret(s) = Q_ref(s, a_ref) - Q_ref(s, a_agent)        (score-to-go units, >= 0)

and each costly decision is attributed to one mistake type (first that applies):
    corner_break   the max tile sat in a corner, the agent's move takes it out, the reference move keeps it
    wall_hole      max tile in a corner with a full wall (its row or column); the agent's move opens a hole
                   in every such wall (a spawn can land behind the big tiles), the reference's does not
    chain_break    the agent's afterstate has a shorter monotone snake chain from the max corner
    fewer_merges   the agent's afterstate has more tiles than the reference's (it skipped a merge, so it
                   raised the board's excess over the binary-counter minimum popcount(S))
    positional     everything else
Per game, the cause of death is decomposed as 16 = popcount(S_death) (forced by the tile-sum clock)
+ excess (fragmentation: unmerged duplicate tiles).

uv run python scripts/failure_atlas.py  ->  results/summary/failure_atlas.csv, failure_atlas_stage.csv,
                                             failure_atlas_states.npz
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from g2048.agents import baselines as B
from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb
from g2048.env import symmetry as sym
from g2048.eval import _advance, _init_boards
from g2048.loaders import load_run
from g2048.search import expectimax as EX

ORACLE = "results/runs/ext/tc_a1.0/k2/seed1"
CATS = ((1, "corner_break"), (2, "wall_hole"), (3, "chain_break"), (4, "fewer_merges"), (5, "positional"))
AGENTS = [  # label, kind, source
    ("random", "baseline", "random"),
    ("greedy", "baseline", "greedy"),
    ("heuristic expectimax d2", "baseline", "expectimax2"),
    ("DQN", "run", "results/runs/main/dqn/none/seed0"),
    ("DDQN+", "run", "results/runs/main/ddqn_plus/none/seed0"),
    ("PPO", "run", "results/runs/main/ppo/none/seed0"),
    ("afterstate CNN (MC)", "run", "results/runs/main/afterstate/none/seed0"),
    ("afterstate CNN onehot+aux", "run", "results/runs/representation/rep_aux_cnn/none/seed0"),
    ("n-tuple TD (decayed)", "run", "results/runs/main/nt_sampled_a0.2_decay/none/seed1"),
    ("n-tuple TC+CET", "run", "results/runs/ext/tc_a1.0/k2/seed0"),
    ("n-tuple TC+CET + 2-ply", "search", "results/runs/ext/tc_a1.0/k2/seed0"),
]


@njit(cache=False)
def _popc(x):
    c = 0
    while x:
        c += x & 1
        x >>= 1
    return c


@njit(cache=False)
def _ntiles(b):
    return 16 - bb.count_empty(b)


@njit(cache=False)
def _corner(b):
    m = bb.max_exponent(b)
    for c in (0, 3, 12, 15):
        if np.int64((b >> np.uint64(4 * c)) & np.uint64(0xF)) == m:
            return True
    return False


SYM_DEST = sym.DEST.astype(np.int64)
SNAKE = np.array([0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12], dtype=np.int64)


@njit(cache=False)
def _chain(b):
    """Longest non-increasing snake chain starting at the max tile in a corner (max over D4 images)."""
    m = bb.max_exponent(b)
    best = 0
    for t in range(8):
        n = 0
        prev = 99
        for k in range(16):
            c = SYM_DEST[t, SNAKE[k]]
            e = np.int64((b >> np.uint64(4 * c)) & np.uint64(0xF))
            if e == 0 or e > prev or (k == 0 and e != m):
                break
            prev = e
            n += 1
        if n > best:
            best = n
    return best


@njit(cache=False)
def _wall_full(b):
    """Max tile in a corner and that corner's row or column completely filled."""
    m = bb.max_exponent(b)
    for c in (0, 3, 12, 15):
        if np.int64((b >> np.uint64(4 * c)) & np.uint64(0xF)) != m:
            continue
        r = c // 4
        col = c % 4
        row_full = True
        col_full = True
        for k in range(4):
            if ((b >> np.uint64(4 * (4 * r + k))) & np.uint64(0xF)) == 0:
                row_full = False
            if ((b >> np.uint64(4 * (4 * k + col))) & np.uint64(0xF)) == 0:
                col_full = False
        if row_full or col_full:
            return True
    return False


@njit(cache=False, parallel=True)
def judge(w, iso, states, chosen, depth):
    """Reference Q for every legal move; returns q[N,4] (-inf if illegal), best[N], regret[N], cat[N]
    (0 none, 1 corner_break, 2 wall_hole, 3 chain_break, 4 fewer_merges, 5 positional), stage[N], excess[N], corner[N]."""
    N = states.shape[0]
    q = np.full((N, 4), -np.inf)
    best = np.zeros(N, np.int64)
    regret = np.zeros(N)
    cat = np.zeros(N, np.int64)
    stage = np.zeros(N, np.int64)
    excess = np.zeros(N, np.int64)
    corner = np.zeros(N, np.bool_)
    for n in prange(N):
        s = states[n]
        bq = -np.inf
        for a in range(4):
            o, r = bb.move(s, a)
            if o != s:
                q[n, a] = r + EX._chance(w, iso, o, depth)
                if q[n, a] > bq:
                    bq = q[n, a]
                    best[n] = a
        a = chosen[n]
        regret[n] = bq - q[n, a] if q[n, a] > -np.inf else 0.0
        stage[n] = bb.max_exponent(s)
        excess[n] = _ntiles(s) - _popc(NT.tile_sum(s))
        corner[n] = _corner(s)
        if regret[n] > 0.0:
            oa, _ = bb.move(s, a)
            ob, _ = bb.move(s, best[n])
            if corner[n] and (not _corner(oa)) and _corner(ob):
                cat[n] = 1
            elif _wall_full(s) and _wall_full(ob) and not _wall_full(oa):
                cat[n] = 2
            elif _chain(oa) < _chain(ob):
                cat[n] = 3
            elif _ntiles(oa) > _ntiles(ob):
                cat[n] = 4
            else:
                cat[n] = 5
    return q, best, regret, cat, stage, excess, corner


def make_policy(kind, src):
    if kind == "baseline":
        return {"random": B.random_policy(0), "greedy": B.greedy_policy(0), "expectimax2": B.expectimax_policy(2)}[src]
    ag = load_run(src)
    if kind == "search":
        return EX.ntuple_expectimax_policy(ag.obj, ply=2)
    return ag.policy


def play_and_record(policy, n_games, keep, seed):
    """Play n_games; return sampled (state, action) pairs plus per-game score/length/final board."""
    bb.seed_numba(seed)
    rng = np.random.default_rng(seed)
    boards = _init_boards(n_games)
    scores = np.zeros(n_games)
    lengths = np.zeros(n_games, dtype=np.int64)
    active = np.ones(n_games, dtype=bool)
    S, A = [], []
    while active.any():
        idx = np.flatnonzero(active)
        sub = boards[idx]
        legal = bb.legal_mask_batch(sub)
        acts = np.asarray(policy(sub, legal), dtype=np.int64)
        multi = legal.sum(1) >= 2  # only real decisions
        take = multi & (rng.random(len(idx)) < keep)
        S.append(sub[take].copy())
        A.append(acts[take].copy())
        if _advance(boards, idx, acts, scores, lengths, active) >= 0:
            raise ValueError("illegal move")
    return np.concatenate(S), np.concatenate(A), scores, lengths, boards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--target-states", type=int, default=40000, help="decisions judged per agent (approx.)")
    ap.add_argument("--depth", type=int, default=1, help="reference chance layers (1 = 2-ply)")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    ref = NT.NTupleNet.load(Path(ORACLE) / "weights.npz")
    out = Path("results/summary")
    out.mkdir(parents=True, exist_ok=True)
    rows, stage_rows, dump = [], [], {}
    for label, kind, src in AGENTS:
        if args.only and label not in args.only:
            continue
        pol = make_policy(kind, src)
        # pilot to size the sampling rate so each agent gets ~target decisions judged
        _, _, _, pl, _ = play_and_record(pol, 8, 0.0, seed=1)
        keep = min(1.0, args.target_states / max(1.0, pl.mean() * args.games))
        st, ac, sc, ln, fin = play_and_record(pol, args.games, keep, seed=2026)
        q, best, reg, cat, stg, exc, cor = judge(ref.w, ref.iso, st, ac, args.depth)
        qb = q[np.arange(len(st)), best]
        pcd = np.array([bin(int(NT.tile_sum(np.uint64(b)))).count("1") for b in fin])
        row = dict(agent=label, games=args.games, mean_score=sc.mean(), moves=ln.mean(), judged=len(st),
                   chain_len=float(np.mean([_chain(np.uint64(b)) for b in st[np.random.default_rng(0).permutation(len(st))[:5000]]])),
                   error_rate=(reg > 0).mean(), regret_per_move=reg.mean(),
                   rel_regret_per_move=np.mean(reg / np.maximum(np.abs(qb), 1.0)),
                   regret_per_game=reg.mean() * ln.mean(),
                   corner_rate=cor.mean(), mean_excess=exc.mean(),
                   death_forced=pcd.mean(), death_excess=16 - pcd.mean())
        tot = reg.sum() if reg.sum() > 0 else 1.0
        rs = np.sort(reg)[::-1]
        row["blunder_top1pct_share"] = rs[: max(1, len(rs) // 100)].sum() / tot   # concentration of losses
        row["blunder_top10pct_share"] = rs[: max(1, len(rs) // 10)].sum() / tot
        for k, name in CATS:
            row[f"share_{name}"] = reg[cat == k].sum() / tot
            row[f"rate_{name}"] = (cat == k).mean()
        rows.append(row)
        for lo, hi, lab in ((0, 9, "<512"), (9, 10, "512"), (10, 11, "1024"), (11, 12, "2048"), (12, 13, "4096"),
                            (13, 14, "8192"), (14, 16, ">=16384")):
            m = (stg >= lo) & (stg < hi)
            if m.sum() < 50:
                continue
            stage_rows.append(dict(agent=label, stage=lab, n=int(m.sum()), error_rate=(reg[m] > 0).mean(),
                                   regret_per_move=reg[m].mean(), mean_excess=exc[m].mean(),
                                   corner_rate=cor[m].mean(),
                                   share_of_total_regret=reg[m].sum() / tot,
                                   **{f"share_{n_}": reg[m & (cat == k)].sum() / max(reg[m].sum(), 1e-9)
                                      for k, n_ in CATS}))
        dump[label] = dict(regret=reg, cat=cat, stage=stg, excess=exc)
        print(f"{label:28s} score {sc.mean():9.0f} moves {ln.mean():7.0f} err {row['error_rate']:.3f} "
              f"regret/move {row['regret_per_move']:7.1f} corner {row['corner_rate']:.2f} excess {row['mean_excess']:.2f} "
              f"| shares corner {row['share_corner_break']:.2f} wall {row['share_wall_hole']:.2f} "
              f"chain {row['share_chain_break']:.2f} merges {row['share_fewer_merges']:.2f} "
              f"pos {row['share_positional']:.2f} | death forced {row['death_forced']:.1f} excess {row['death_excess']:.1f}",
              flush=True)
    df = pd.DataFrame(rows)
    sfx = "" if not args.only else "_partial"
    df.to_csv(out / f"failure_atlas{sfx}.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(out / f"failure_atlas_stage{sfx}.csv", index=False)
    np.savez_compressed(out / f"failure_atlas_states{sfx}.npz",
                        **{f"{k}__{f}": v[f] for k, v in dump.items() for f in v})


if __name__ == "__main__":
    main()
