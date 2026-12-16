"""Engine speed study: what the bitboard representation buys, and n-tuple vs CNN throughput.

    uv run python scripts/benchmark_engine.py --out results/summary/engine_speed.csv

Implementations (all verified bit-exact against bitboard.py in tests/test_engine_variants.py):
  python      list-of-lists 4x4 grid (textbook)            g2048.env.reference.py_*
  numpy       4x4 int8 array, np.rot90 + row slides        g2048.env.reference.np_*
  numba-array 4x4 int8 array logic compiled with numba     g2048.env.reference.nb_*
  bitboard    ours: uint64 nibble board + 65,536-row move/reward tables, bit-trick transpose
  bb-fast     + column tables (one transpose), SWAR legal mask / empty count / spawn,
              and fixed-position n-tuple extraction from 8 bit-permuted symmetric boards
Metrics (ops/s, best of --reps): single moves, legal masks, empty counts, full random-play games
(single thread and numba prange over 1/4 threads), n-tuple afterstate evaluations, and CNN
afterstate-network evaluations (CUDA or MPS, and CPU, one-hot encoding included / excluded).
Run on an otherwise idle machine for the paper numbers (the load average is recorded).
"""

from __future__ import annotations

import argparse
import os
import platform
import random
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import torch
from numba import njit

from g2048.agents import ntuple as NT
from g2048.agents.nets import VNet
from g2048.encode import one_hot
from g2048.env import bitboard as bb
from g2048.env import bitboard_fast as bf
from g2048.env import reference as ref


# ----------------------------------------------------------------------------- compiled kernels
@njit(cache=False)
def collect_boards(n):
    """States visited by uniformly random legal play (realistic early/mid-game boards)."""
    out = np.zeros(n, dtype=np.uint64)
    k = 0
    while k < n:
        b = bb.initial_board()
        while k < n:
            m = bb.legal_mask(b)
            if not m.any():
                break
            out[k] = b
            k += 1
            idx = np.flatnonzero(m)
            o, _ = bb.move(b, idx[np.random.randint(len(idx))])
            b = bb.spawn(o)
    return out


@njit(cache=False)
def k_moves_bb(boards):
    acc = np.uint64(0)
    r = 0.0
    for i in range(boards.shape[0]):
        for a in range(4):
            o, x = bb.move(boards[i], a)
            acc ^= o
            r += x
    return acc, r


@njit(cache=False)
def k_moves_bf(boards):
    acc = np.uint64(0)
    r = 0.0
    for i in range(boards.shape[0]):
        for a in range(4):
            o, x = bf.move(boards[i], a)
            acc ^= o
            r += x
    return acc, r


@njit(cache=False)
def k_all_moves_bf(boards):
    acc = np.uint64(0)
    r = 0.0
    af = np.zeros(4, dtype=np.uint64)
    rw = np.zeros(4)
    for i in range(boards.shape[0]):
        bf.all_moves(boards[i], af, rw)
        for a in range(4):
            acc ^= af[a]
            r += rw[a]
    return acc, r


@njit(cache=False)
def k_moves_nb(grids):
    acc = 0
    for i in range(grids.shape[0]):
        for a in range(4):
            o, x = ref.nb_move(grids[i], a)
            acc += x + o[0]
    return acc


@njit(cache=False)
def k_legal_bb(boards):
    c = 0
    for i in range(boards.shape[0]):
        c += bb.legal_mask(boards[i]).sum()
    return c


@njit(cache=False)
def k_legal_bb_noalloc(boards):
    """Current engine without the per-call array allocation: legal iff move(b, a) != b."""
    c = 0
    for i in range(boards.shape[0]):
        b = boards[i]
        for a in range(4):
            o, _ = bb.move(b, a)
            if o != b:
                c += 1 << a
    return c


@njit(cache=False)
def k_spawn_bb(boards):
    acc = np.uint64(0)
    for i in range(boards.shape[0]):
        acc ^= bb.spawn(boards[i])
    return acc


@njit(cache=False)
def k_spawn_bf(boards):
    acc = np.uint64(0)
    for i in range(boards.shape[0]):
        acc ^= bf.spawn(boards[i])
    return acc


@njit(cache=False)
def k_rng(n):
    acc = 0.0
    for i in range(n):
        acc += np.random.randint(16) + np.random.random()
    return acc


@njit(cache=False)
def collect_greedy_boards(w, iso, n, every):
    """Afterstates visited by the trained n-tuple agent's greedy play (realistic late-game boards)."""
    out = np.zeros(n, dtype=np.uint64)
    k = 0
    t = 0
    while k < n:
        s = bb.initial_board()
        while k < n:
            a = NT.best_action(w, iso, s)
            if a < 0:
                break
            o, _ = bb.move(s, a)
            t += 1
            if t % every == 0:
                out[k] = o
                k += 1
            s = bb.spawn(o)
    return out


@njit(cache=False)
def k_legal_bf(boards):
    c = 0
    for i in range(boards.shape[0]):
        c += bf.legal_mask(boards[i]).sum()
    return c


@njit(cache=False)
def k_legal_bits_bf(boards):
    c = 0
    for i in range(boards.shape[0]):
        c += bf.legal_bits(boards[i])
    return c


@njit(cache=False)
def k_legal_nb(grids):
    c = 0
    for i in range(grids.shape[0]):
        c += ref.nb_legal(grids[i]).sum()
    return c


@njit(cache=False)
def k_empty_bb(boards):
    c = 0
    for i in range(boards.shape[0]):
        c += bb.count_empty(boards[i])
    return c


@njit(cache=False)
def k_empty_bf(boards):
    c = 0
    for i in range(boards.shape[0]):
        c += bf.count_empty(boards[i])
    return c


@njit(cache=False)
def k_empty_nb(grids):
    c = 0
    for i in range(grids.shape[0]):
        c += ref.nb_count_empty(grids[i])
    return c


@njit(cache=False)
def k_games_nb(n):
    s = 0
    m = 0
    for _ in range(n):
        a, b = ref.nb_random_game()
        s += a
        m += b
    return s, m


@njit(cache=False)
def k_games_bb(n):
    s = 0.0
    m = 0
    for _ in range(n):
        a, b = bf.random_game_bb()
        s += a
        m += b
    return s, m


@njit(cache=False)
def k_games_bf(n):
    s = 0.0
    m = 0
    for _ in range(n):
        a, b = bf.random_game_fast()
        s += a
        m += b
    return s, m


@njit(cache=False)
def k_value_nt(w, iso, boards):
    v = 0.0
    for i in range(boards.shape[0]):
        v += NT.value(w, iso, boards[i])
    return v


@njit(cache=False)
def k_value_bf(w, boards):
    v = 0.0
    for i in range(boards.shape[0]):
        v += bf.value_4x6(w, boards[i])
    return v


@njit(cache=False)
def k_greedy_nt(w, iso, boards):
    """A full greedy decision: 4 moves + 4 afterstate evaluations (ntuple.best_action)."""
    c = 0
    for i in range(boards.shape[0]):
        c += NT.best_action(w, iso, boards[i])
    return c


@njit(cache=False)
def k_greedy_bf(w, boards):
    c = 0
    af = np.zeros(4, dtype=np.uint64)
    rw = np.zeros(4)
    for i in range(boards.shape[0]):
        b = boards[i]
        bf.all_moves(b, af, rw)
        best = -1e300
        ba = -1
        for a in range(4):
            if af[a] != b:
                v = rw[a] + bf.value_4x6(w, af[a])
                if v > best:
                    best = v
                    ba = a
        c += ba
    return c


# ----------------------------------------------------------------------------- timing helpers
def best_rate(fn, n_ops, reps):
    fn()  # warm-up / JIT compile
    best = 0.0
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = max(best, n_ops / (time.perf_counter() - t))
    return best


def best_rate_games(fn, reps):
    """fn() -> number of moves played; returns (games/s, moves/s) of the best repetition."""
    fn()
    best_g, best_m = 0.0, 0.0
    for _ in range(reps):
        t = time.perf_counter()
        n_games, n_moves = fn()
        dt = time.perf_counter() - t
        if n_games / dt > best_g:
            best_g, best_m = n_games / dt, n_moves / dt
    return best_g, best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/summary/engine_speed.csv")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-boards", type=int, default=200_000)
    ap.add_argument("--weights", default="results/runs/main/nt_sampled_a0.2_decay/none/seed0/weights.npz",
                    help="trained n-tuple weights (realistic memory access); random weights if missing")
    args = ap.parse_args()
    R = args.reps
    load0 = os.getloadavg()
    print(f"load average at start: {load0}", flush=True)
    rows = []

    def add(group, impl, metric, value, **kw):
        rows.append(dict(group=group, impl=impl, metric=metric, per_s=value, **kw))
        print(f"  {group:10s} {impl:22s} {metric:16s} {value:14,.0f}/s", flush=True)

    bb.seed_numba(0)
    boards = collect_boards(args.n_boards)
    grids_nb = bb.exponents_batch(boards).astype(np.int8)
    n_py, n_np = 20_000, 4_000
    py_grids = [ref.board_to_grid_list(b) for b in boards[:n_py]]
    np_grids = [g.reshape(4, 4).copy() for g in grids_nb[:n_np]]
    N = len(boards)

    # ---- single moves (each board x 4 actions)
    print("moves", flush=True)

    def py_moves():
        for g in py_grids:
            for a in range(4):
                ref.py_move(g, a)

    def np_moves():
        for g in np_grids:
            for a in range(4):
                ref.np_move(g, a)

    add("move", "python", "moves", best_rate(py_moves, 4 * n_py, R))
    add("move", "numpy", "moves", best_rate(np_moves, 4 * n_np, R))
    add("move", "numba-array", "moves", best_rate(lambda: k_moves_nb(grids_nb), 4 * N, R))
    add("move", "bitboard", "moves", best_rate(lambda: k_moves_bb(boards), 4 * N, R))
    add("move", "bb-fast (col tables)", "moves", best_rate(lambda: k_moves_bf(boards), 4 * N, R))
    add("move", "bb-fast (all_moves)", "moves", best_rate(lambda: k_all_moves_bf(boards), 4 * N, R))

    # ---- legal masks
    print("legal masks", flush=True)
    add("legal", "python", "masks", best_rate(lambda: [ref.py_legal(g) for g in py_grids], n_py, R))
    add("legal", "numpy", "masks",
        best_rate(lambda: [[not np.array_equal(ref.np_move(g, a)[0], g) for a in range(4)] for g in np_grids], n_np, R))
    add("legal", "numba-array", "masks", best_rate(lambda: k_legal_nb(grids_nb), N, R))
    add("legal", "bitboard", "masks", best_rate(lambda: k_legal_bb(boards), N, R))
    add("legal", "bitboard (4 moves, no alloc)", "masks", best_rate(lambda: k_legal_bb_noalloc(boards), N, R))
    add("legal", "bb-fast (SWAR)", "masks", best_rate(lambda: k_legal_bf(boards), N, R))
    add("legal", "bb-fast (SWAR bits)", "masks", best_rate(lambda: k_legal_bits_bf(boards), N, R))

    # ---- empty-cell counts
    print("empty counts", flush=True)
    add("empty", "python", "counts", best_rate(lambda: [sum(x == 0 for row in g for x in row) for g in py_grids], n_py, R))
    add("empty", "numpy", "counts", best_rate(lambda: [int((g == 0).sum()) for g in np_grids], n_np, R))
    add("empty", "numba-array", "counts", best_rate(lambda: k_empty_nb(grids_nb), N, R))
    add("empty", "bitboard", "counts", best_rate(lambda: k_empty_bb(boards), N, R))
    add("empty", "bb-fast (SWAR)", "counts", best_rate(lambda: k_empty_bf(boards), N, R))

    # ---- spawns (same RNG calls in both; the difference is cell selection) and the RNG floor
    print("spawns", flush=True)
    add("spawn", "bitboard", "spawns", best_rate(lambda: k_spawn_bb(boards), N, R))
    add("spawn", "bb-fast (SWAR)", "spawns", best_rate(lambda: k_spawn_bf(boards), N, R))
    add("spawn", "numba RNG only (randint+random)", "draws", best_rate(lambda: k_rng(N), N, R))

    # ---- full random-play games (single thread)
    print("random games", flush=True)
    rng_py = random.Random(0)
    rng_np = np.random.default_rng(0)

    def py_games(n=40):
        m = sum(ref.py_random_game(rng_py)[1] for _ in range(n))
        return n, m

    def np_games(n=6):
        m = sum(ref.np_random_game(rng_np)[1] for _ in range(n))
        return n, m

    def wrap(k, n):
        def f():
            _, m = k(n)
            return n, m
        return f

    for impl, fn in [("python", py_games), ("numpy", np_games), ("numba-array", wrap(k_games_nb, 20_000)),
                     ("bitboard", wrap(k_games_bb, 20_000)), ("bb-fast", wrap(k_games_bf, 20_000))]:
        g, m = best_rate_games(fn, R)
        add("game", impl, "games", g)
        add("game", impl, "game-moves", m)

    # ---- batched random games with numba prange
    print("batched games (prange)", flush=True)
    for th in (1, 4):
        numba.set_num_threads(th)
        for fast, impl in [(False, "bitboard"), (True, "bb-fast")]:
            def f(fast=fast):
                _, ln = bf.random_games_batch(40_000, fast)
                return 40_000, int(ln.sum())
            g, m = best_rate_games(f, R)
            add("game-batch", f"{impl} x{th} threads", "games", g, threads=th)
            add("game-batch", f"{impl} x{th} threads", "game-moves", m, threads=th)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

    # ---- n-tuple afterstate evaluations (single core)
    print("n-tuple evaluations", flush=True)
    net = NT.NTupleNet()
    wsrc = "random"
    if Path(args.weights).exists():
        net.w[:] = np.load(args.weights)["w"]
        wsrc = args.weights
    else:
        net.w[:] = np.random.default_rng(0).standard_normal(net.w.shape).astype(np.float32)
    if wsrc != "random":  # trained agent's own afterstates: realistic tiles and memory access
        bb.seed_numba(1)
        sub = collect_greedy_boards(net.w, net.iso, 100_000, 7)
    else:
        sub = boards[:100_000]
    add("ntuple", "ntuple.value (iso loop)", "evals", best_rate(lambda: k_value_nt(net.w, net.iso, sub), len(sub), R), weights=wsrc)
    add("ntuple", "bb-fast value_4x6", "evals", best_rate(lambda: k_value_bf(net.w, sub), len(sub), R), weights=wsrc)
    add("ntuple", "ntuple.best_action", "decisions", best_rate(lambda: k_greedy_nt(net.w, net.iso, sub), len(sub), R), weights=wsrc)
    add("ntuple", "bb-fast greedy", "decisions", best_rate(lambda: k_greedy_bf(net.w, sub), len(sub), R), weights=wsrc)

    # ---- end-to-end n-tuple TD training throughput (trained weights, greedy episodes)
    print("n-tuple training throughput", flush=True)
    cap = 400_000
    ba, bn = np.zeros(cap, np.uint64), np.zeros(cap, np.uint64)
    ref_net = NT.NTupleNet()  # the production learner, through its stable high-level API
    for K, lab, n_ep in [(0, "sampled", 20), (2, "CET k2", 10)]:
        # alpha = 0: identical work per update, weights (hence episode lengths) stay realistic
        ref_net.w[:] = net.w
        w2 = net.w.copy()

        def ref_train():
            _, _, ln, _, _ = ref_net.train(n_ep, 0.0, K)
            return n_ep, int(ln.sum())

        def fast_train():
            return n_ep, int(bf.train_block_4x6(w2, n_ep, 0.0, K, ba, bn))

        bb.seed_numba(5)
        _, m_ref = best_rate_games(ref_train, R)
        bb.seed_numba(5)
        _, m_fast = best_rate_games(fast_train, R)
        add("nt-train", f"ntuple.train_block ({lab})", "train-moves", m_ref, weights=wsrc)
        add("nt-train", f"bb-fast replica ({lab})", "train-moves", m_fast, weights=wsrc)
    del ref_net, w2

    # ---- CNN afterstate network (deep learners' VNet, filters 64, hidden 256)
    print("CNN evaluations", flush=True)
    B = 4096
    cnn_boards = boards[:B].copy()
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])
    for dname in devs:
        dev = torch.device(dname)
        model = VNet(64, 256).to(dev).eval()

        def sync():
            if dev.type == "mps":
                torch.mps.synchronize()
            elif dev.type == "cuda":
                torch.cuda.synchronize()

        x = one_hot(cnn_boards, dev)
        iters = 5 if dname == "cpu" else 30

        def fwd_only():
            with torch.no_grad():
                for _ in range(iters):
                    model(x)
            sync()

        def fwd_enc():
            with torch.no_grad():
                for _ in range(iters):
                    model(one_hot(cnn_boards, dev)).cpu()
            sync()

        add("cnn", f"VNet {dname} (net only)", "evals", best_rate(fwd_only, B * iters, R), batch=B)
        add("cnn", f"VNet {dname} (+encode, ->cpu)", "evals", best_rate(fwd_enc, B * iters, R), batch=B)

    df = pd.DataFrame(rows)
    # speedups: vs the pure-Python implementation, and vs the current engine (bitboard.py /
    # ntuple.py code path) measured in the same group and metric
    current = {"move": "bitboard", "legal": "bitboard", "empty": "bitboard", "game": "bitboard",
               "spawn": "bitboard", "game-batch": "bitboard x1 threads"}
    for (grp, metric), sub_df in df.groupby(["group", "metric"]):
        msk = (df.group == grp) & (df.metric == metric)
        py = sub_df[sub_df.impl == "python"].per_s
        if len(py):
            df.loc[msk, "speedup_vs_python"] = df[msk].per_s / float(py.iloc[0])
        cur = sub_df[sub_df.impl == current.get(grp, "")].per_s
        if len(cur):
            df.loc[msk, "speedup_vs_current"] = df[msk].per_s / float(cur.iloc[0])
    pairs = [("ntuple.value (iso loop)", "bb-fast value_4x6"), ("ntuple.best_action", "bb-fast greedy"),
             ("ntuple.train_block (sampled)", "bb-fast replica (sampled)"),
             ("ntuple.train_block (CET k2)", "bb-fast replica (CET k2)")]
    for base, new_impl in pairs:
        b = df[df.impl == base].per_s
        if len(b):
            df.loc[df.impl == base, "speedup_vs_current"] = 1.0
            df.loc[df.impl == new_impl, "speedup_vs_current"] = df[df.impl == new_impl].per_s / float(b.iloc[0])
    nt = df[(df.group == "ntuple") & (df.impl == "ntuple.value (iso loop)")].per_s.iloc[0]
    for dname in devs:
        cnn = df[(df.group == "cnn") & (df.impl == f"VNet {dname} (+encode, ->cpu)")].per_s.iloc[0]
        print(f"n-tuple evals per CNN eval ({dname}, encode incl.; 1 CPU core vs device): {nt / cnn:.1f}x")
        df.loc[len(df)] = dict(group="ratio", impl=f"ntuple(1 core) / VNet {dname}", metric="evals ratio", per_s=nt / cnn)
    df["load_avg_start"] = load0[0]
    df["machine"] = f"{platform.machine()} {platform.processor()} {os.cpu_count()} cores; torch {torch.__version__}; numba {numba.__version__}"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"load average at end: {os.getloadavg()}; written {args.out}")


if __name__ == "__main__":
    main()
