"""Training driver for merge3 n-tuple afterstate TD (scripts/train.py algo ``merge3_ntuple``).

Config keys: alpha, alpha_decay_at, episodes, block, eval_at / eval_every, eval_games, final_games,
cet (none | exact | val | pos; see ntuple3), tc, patterns (4x6 | 8x6), seed, name.
Outputs (like the 2048 trainer): config.yaml, progress.jsonl, final.json, weights.npz, final_games.npz.
"""

from __future__ import annotations

import random
import time

import numpy as np

from ..agents.common import RunLogger
from ..agents.ntuple import PATTERN_SETS
from ..eval import bootstrap_ci, iqm
from . import engine as E
from .ntuple3 import MODES, Merge3Net, spawn_decomposition

REACH = {192: 9, 384: 10, 768: 11, 1536: 12, 3072: 13, 6144: 14}

DEFAULTS = dict(
    algo="merge3_ntuple",
    alpha=0.1,
    alpha_decay_at=[],
    episodes=200_000,
    block=1000,
    eval_every=50_000,
    eval_at=None,
    eval_games=1000,
    final_games=10_000,
    cet="none",
    tc=False,
    patterns="4x6",
    seed=0,
)


def summarize(scores, maxc, lengths, prefix="eval_") -> dict:
    lo, hi = bootstrap_ci(scores)
    out = dict(n_games=len(scores), mean=float(scores.mean()), std=float(scores.std()), ci95_lo=float(lo),
               ci95_hi=float(hi), median=float(np.median(scores)), iqm=float(iqm(scores)),
               mean_length=float(lengths.mean()), max_tile=int(E.TILE_VALUE[int(maxc.max())]))
    for v, c in REACH.items():
        out[f"reach_{v}"] = float((maxc >= c).mean())
    return {prefix + k: v for k, v in out.items()}


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    E.seed_numba(int(cfg["seed"]))
    mode = MODES[str(cfg["cet"])]
    log = RunLogger(out_dir, cfg)
    net = Merge3Net(PATTERN_SETS[str(cfg["patterns"])], tc=bool(cfg["tc"]))
    total = int(cfg["episodes"])
    schedule = sorted(int(x) for x in cfg["eval_at"]) if cfg["eval_at"] else None

    def upcoming(done):
        if schedule is None:
            return (done // cfg["eval_every"] + 1) * cfg["eval_every"]
        later = [x for x in schedule if x > done]
        return later[0] if later else total

    eps, steps, next_eval = 0, 0, upcoming(0)
    acc_s, acc_m, acc_l, acc_mse = [], [], [], []
    while eps < total:
        frac = eps / total
        alpha = cfg["alpha"] * (0.1 ** sum(frac >= f for f in cfg["alpha_decay_at"]))
        n = min(cfg["block"], total - eps, max(next_eval - eps, 1))
        sc, mc, ln, mse = net.train(n, alpha, mode)
        eps += n
        steps += int(ln.sum())
        acc_s.append(sc)
        acc_m.append(mc)
        acc_l.append(ln)
        acc_mse.append(mse)
        if not np.isfinite(mse) or mse > 1e30 or not np.isfinite(net.W).all():
            print(f"[{cfg.get('name', 'merge3')} {cfg['cet']} s{cfg['seed']}] DIVERGED at {eps} episodes", flush=True)
            log.final({"episodes": eps, "env_steps": steps, "wall": log.wall(), "diverged": True, "eval_mean": 0.0,
                       **{f"eval_reach_{v}": 0.0 for v in REACH}})
            return {"diverged": True}
        if eps >= next_eval or eps >= total:
            next_eval = upcoming(eps)
            t0 = time.perf_counter()
            ev = summarize(*net.play(int(cfg["eval_games"]), 10_000 + eps))
            td_sq, svar, within = spawn_decomposition(net.W, net.iso, 100, 0.05, 20_000 + eps)
            m = np.concatenate(acc_m)
            row = dict(episodes=eps, env_steps=steps, alpha=alpha, train_score=float(np.concatenate(acc_s).mean()),
                       train_reach_768=float((m >= 11).mean()), train_len=float(np.concatenate(acc_l).mean()),
                       td_mse=float(np.mean(acc_mse)), diag_td_sq=float(td_sq), diag_spawn_var=float(svar),
                       diag_spawn_share=float(svar / max(td_sq, 1e-9)),
                       diag_value_share=float(within / max(svar, 1e-9)), eval_wall=time.perf_counter() - t0, **ev)
            log.log(row)
            print(f"[{cfg.get('name', 'merge3')} {cfg['cet']} s{cfg['seed']}] eps {eps:>8d} steps {steps:>11d} "
                  f"train {row['train_score']:9.0f} eval {ev['eval_mean']:9.0f} 768 {100 * ev['eval_reach_768']:5.1f}% "
                  f"1536 {100 * ev['eval_reach_1536']:5.1f}% 3072 {100 * ev['eval_reach_3072']:5.1f}% "
                  f"tdmse {row['td_mse']:.3g} spawn-share {row['diag_spawn_share']:.2f} "
                  f"value-share {row['diag_value_share']:.2f} ({log.wall() / 60:.1f} min)", flush=True)
            acc_s, acc_m, acc_l, acc_mse = [], [], [], []
    sc, mc, ln = net.play(int(cfg["final_games"]), 999_999)
    final = summarize(sc, mc, ln)
    net.save(log.dir / "weights.npz")
    np.savez_compressed(log.dir / "final_games.npz", scores=sc, max_code=mc, lengths=ln)
    log.final({"episodes": eps, "env_steps": steps, "wall": log.wall(), **final})
    return final
