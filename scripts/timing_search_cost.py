"""uv run python scripts/timing_search_cost.py  (NUMBA_NUM_THREADS=1)
Time per move of greedy (1-ply) vs 2-ply expectimax on one 4x6 n-tuple network, same code path, one thread."""
import json, time, sys
from g2048.agents.ntuple import NTupleNet
from g2048.search.expectimax import ntuple_expectimax_policy
from g2048.eval import play_games
net = NTupleNet.load("results/runs/timebench/nt_decay/none/seed0/weights.npz")
out = {}
for ply, n in ((1, 200), (2, 30)):
    pol = ntuple_expectimax_policy(net, ply=ply)
    play_games(pol, 2, seed=99)  # JIT warm-up
    t = time.perf_counter(); r = play_games(pol, n, seed=1); dt = time.perf_counter() - t
    moves = int(r["length"].sum()); out[ply] = moves / dt
    print(f"ply {ply}: {n} games, {moves} moves, {dt:.1f} s, {moves/dt:,.0f} moves/s, mean score {r["score"].mean():,.0f}", flush=True)
print(f"2-ply is {out[1]/out[2]:.1f} times slower per move")
