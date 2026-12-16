"""Non-learning Threes baselines (random, greedy, heuristic 2-ply expectimax) -> results/summary/merge3_baselines.json."""
import json, os, time
import numpy as np
from g2048.merge3 import baselines as B, engine as E
out = {}
for name, pol, n in [("random", 0, 1000), ("greedy", 1, 1000), ("expectimax2", 2, 1000)]:
    t = time.time()
    s, m, l = B.play(n, 123_000, pol)
    out[name] = dict(n_games=n, mean=float(s.mean()), median=float(np.median(s)), mean_length=float(l.mean()),
                     max_tile=int(E.TILE_VALUE[int(m.max())]), reach_384=float((m >= 10).mean()), reach_768=float((m >= 11).mean()))
    print(name, out[name], f"{time.time()-t:.1f}s", flush=True)
os.makedirs("results/summary", exist_ok=True)
json.dump(out, open("results/summary/merge3_baselines.json", "w"), indent=1)
