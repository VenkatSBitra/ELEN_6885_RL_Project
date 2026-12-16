"""Training driver for the n-tuple afterstate TD learner (sampled vs. CET targets)."""

from __future__ import annotations

import time

import numpy as np

from .. import targets as T
from ..env import bitboard as bb
from .common import RunLogger, evaluate_policy, seed_everything
from .ntuple import PATTERN_SETS, RESTART_MODES, NTupleNet, collect_transitions, spawn_noise_stats

DEFAULTS = dict(
    algo="ntuple",
    alpha=0.1,
    alpha_decay_at=[],  # fractions of the budget at which alpha is divided by 10
    episodes=1_000_000,
    block=1000,
    eval_every=100_000,
    eval_at=None,  # optional explicit list of episode counts to evaluate at (log-spaced curves)
    eval_games=1000,
    final_games=10_000,
    wall_hours=None,
    clock_schedule=False,  # True (needs wall_hours): budget-relative schedules follow the clock, progress = elapsed / wall time
    cet="none",
    lam=0.0,  # TD(lambda) via backward lambda-returns with fresh values
    restart_p=0.0,  # restart curriculum: prob. an episode starts from a pooled late-game state
    restart_mode="upgrade",  # how the pooled state is transformed (ntuple.perturb_start):
    #   upgrade | swap | breakcorner | random_moves | worst_moves
    upgrade_max=0,  # upgrade: k ~ U{0..upgrade_max} levels (gap-preserving); 0 = plain archive restart
    perturb_k=0,  # swap / random_moves / worst_moves: number of perturbation steps
    adv_spawn_p=0.0,  # chance steering: continue from the worst spawn w.p. adv_spawn_p (use with CET)
    tc=False,  # temporal-coherence per-weight step sizes
    init=0.0,  # optimistic initialisation: initial value of every afterstate
    patterns="4x6",  # n-tuple pattern set (representation): 4x6 | 8x6 | 5x4
    rel="none",  # scale-tied relative tables: none | plain | scaled (see ntuple.rel_board)
    age=False,  # age-baseline table B[S/2] (shared by sibling afterstates; see ntuple.global_value)
    pairs=False,  # duplicate-pair (fragmentation) features
    stages=0,  # two-stage weights: separate tables once the max exponent reaches this (0 = off; 11 = 2048)
    search_below=0,  # behave with exact 2-ply expectimax while max exponent < this (0 = never, 16 = always)
    search_empty=-1,  # ... and whenever the board has <= this many empty cells (-1 = never; dense boards are
    #   where near-miss mistakes propagate, see scripts/mistake_propagation.py)
    on_policy=False,  # bootstrap from the afterstate actually played next (needed with search behaviour)
    pool_size=200_000,
    pool_min_exp=11,  # pool states whose max tile >= 2^11 = 2048
    pool_collect_p=0.02,
    threads=1,  # >1: lock-free parallel training on this many threads
    seed=0,
)


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    spec = str(cfg["cet"])
    cv = spec.startswith("cv")  # "cvexact" / "cvk2": CET as a control variate (see ntuple.train_block)
    mode, K = T.parse_mode(spec[2:] if cv else spec)
    Kn = 0 if mode == "sampled" else K
    if cfg["on_policy"] and (Kn > 0 or cv):
        raise ValueError("on_policy targets are sampled targets: use cet none")
    log = RunLogger(out_dir, cfg)
    use_pool = cfg["restart_p"] > 0
    rmode = RESTART_MODES[str(cfg["restart_mode"])]
    rk = int(cfg["upgrade_max"]) if rmode == 0 else int(cfg["perturb_k"])
    if cfg["adv_spawn_p"] > 0 and mode == "sampled":
        print("WARNING: adversarial spawns with sampled targets bias the targets (intended only as a control)")
    net = NTupleNet(PATTERN_SETS[str(cfg["patterns"])], init=float(cfg["init"]), pool_size=cfg["pool_size"] if use_pool else 0,
                    threads=int(cfg["threads"]), tc=bool(cfg["tc"]), rel=str(cfg["rel"]),
                    age=bool(cfg["age"]), pairs=bool(cfg["pairs"]), stages=int(cfg["stages"]))
    total = int(cfg["episodes"])
    eps_done, env_steps = 0, 0
    schedule = sorted(int(x) for x in cfg["eval_at"]) if cfg["eval_at"] else None

    def upcoming(done):
        if schedule is None:
            return (done // cfg["eval_every"] + 1) * cfg["eval_every"]
        later = [x for x in schedule if x > done]
        return later[0] if later else total

    next_eval = upcoming(0)
    acc_s, acc_e, acc_l, acc_mse, acc_restart = [], [], [], [], []
    t_start = time.perf_counter()
    wall_limit = None if cfg["wall_hours"] is None else 3600 * float(cfg["wall_hours"])
    while eps_done < total:
        frac = eps_done / total
        if cfg["clock_schedule"]:  # time bench: alpha decays at fractions of the wall-clock budget
            frac = (time.perf_counter() - t_start) / wall_limit
        alpha = cfg["alpha"] * (0.1 ** sum(frac >= f for f in cfg["alpha_decay_at"]))
        n = min(cfg["block"], total - eps_done, max(next_eval - eps_done, 1))
        sc, mx, ln, rs, mse = net.train(
            n, alpha, Kn, cv, float(cfg["lam"]), float(cfg["restart_p"]), rk,
            int(cfg["pool_min_exp"]), float(cfg["pool_collect_p"]) if use_pool else 0.0,
            rmode, float(cfg["adv_spawn_p"]), int(cfg["search_below"]), int(cfg["search_empty"]), bool(cfg["on_policy"]),
        )
        eps_done += n
        env_steps += int(ln.sum())
        normal = ~rs  # training statistics only from games started at a normal initial board
        acc_s.append(sc[normal])
        acc_e.append(mx[normal])
        acc_l.append(ln[normal])
        acc_mse.append(mse)
        acc_restart.append(rs.mean())
        if not np.isfinite(mse) or mse > 1e30 or not np.isfinite(net.w).all():
            log.log(dict(episodes=eps_done, env_steps=env_steps, alpha=alpha, diverged=True, td_mse=float(mse)))
            print(f"[{cfg.get('name', 'ntuple')} {cfg['cet']} s{cfg['seed']}] DIVERGED at {eps_done} episodes", flush=True)
            log.final({"episodes": eps_done, "env_steps": env_steps, "wall": log.wall(), "diverged": True,
                       "eval_mean": 0.0, "eval_median": 0.0, "eval_iqm": 0.0, "eval_max_tile": 0,
                       **{f"eval_reach_{1 << k}": 0.0 for k in (11, 12, 13, 14, 15)}})
            return {"diverged": True}
        out_of_time = wall_limit is not None and time.perf_counter() - t_start > wall_limit
        if eps_done >= next_eval or eps_done >= total or out_of_time:
            next_eval = upcoming(eps_done)
            s = np.concatenate(acc_s)
            e = np.concatenate(acc_e)
            t_ev = time.perf_counter()  # periodic evaluation does not count as training time
            ev, _ = evaluate_policy(net.policy(), cfg["eval_games"], seed=10_000 + eps_done)
            aft, nxt = collect_transitions(net.w, net.iso, 2000)
            td_sq, svar = spawn_noise_stats(net.w, net.iso, aft, nxt)
            row = dict(
                episodes=eps_done,
                env_steps=env_steps,
                alpha=alpha,
                train_score=float(s.mean()),
                train_reach_2048=float((e >= 11).mean()),
                train_reach_8192=float((e >= 13).mean()),
                train_len=float(np.concatenate(acc_l).mean()),
                td_mse=float(np.mean(acc_mse)),
                diag_spawn_var=float(svar),
                diag_td_sq=float(td_sq),
                diag_spawn_share=float(svar / max(td_sq, 1e-9)),
                restart_frac=float(np.mean(acc_restart)) if acc_restart else 0.0,
                pool_filled=int(min(net.pool_state[0], len(net.pool))),
                **ev,
            )
            row["train_time"] = t_ev - t_start  # training seconds so far, evaluations excluded
            log.log(row)
            t_start += time.perf_counter() - t_ev
            print(
                f"[{cfg.get('name', 'ntuple')} {cfg['cet']} s{cfg['seed']}] eps {eps_done:>8d} steps {env_steps:>11d} "
                f"train {row['train_score']:8.0f} eval {ev['eval_mean']:8.0f} "
                f"2048 {100*ev['eval_reach_2048']:5.1f}% 8192 {100*ev['eval_reach_8192']:5.1f}% "
                f"16384 {100*ev['eval_reach_16384']:5.1f}% tdmse {row['td_mse']:.0f} "
                f"spawn-share {row['diag_spawn_share']:.2f} ({log.wall()/60:.1f} min)",
                flush=True,
            )
            acc_s, acc_e, acc_l, acc_mse, acc_restart = [], [], [], [], []
            if out_of_time:
                break
    final, res = evaluate_policy(net.policy(), cfg["final_games"], seed=999_999)
    net.save(log.dir / "weights.npz")
    np.savez_compressed(log.dir / "final_games.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    log.final({"episodes": eps_done, "env_steps": env_steps, "wall": log.wall(), **final})
    return final
