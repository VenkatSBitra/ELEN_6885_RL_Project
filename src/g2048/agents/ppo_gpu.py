"""PPO with the whole training loop on the GPU (games in env/torch_env.py).

Same algorithm, network, loss and defaults as agents/ppo.py (sampled targets only). What changes is the data
path: the games, rollouts, advantages and minibatches stay on the GPU, so no board is copied to the CPU
during training, and many more games run at once (n_envs). The minibatch size and the number of passes
over each rollout are those of ppo.py (4096 positions, 4 epochs), so every move is used in the same number
of gradient steps. Evaluation uses the CPU engine and evaluator of every other run (g2048.eval), so scores
are comparable with Table 1.

Why: in agents/ppo.py the games run on the CPU and every move crosses to the GPU and back, which kept the
GPU mostly idle. This version measures how far PPO gets when that overhead is removed.

Checkpoints: after every evaluation the run writes ckpt.pt (network, optimizer, counters, the games in
progress and the random states) next to progress.jsonl. If ckpt.pt exists when the run starts, training
continues from it, so a restart of the machine loses at most one evaluation interval. The checkpoint is kept
after the run ends: to extend a finished run, raise env_steps or wall_hours, delete final.json and start it
again. wall_hours counts training time over all resumes.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..encode import h, h_inv
from ..env.torch_env import TorchEnv, one_hot
from . import ppo
from .common import EpisodeTracker, RunLogger, evaluate_policy, seed_everything
from .nets import masked_logits

DEFAULTS = {
    **ppo.DEFAULTS,
    "algo": "ppo_gpu",
    "n_envs": 4096,  # games played at once on the GPU
    "rollout": 32,  # moves per game per iteration (131k moves per iteration)
    "minibatch_size": 4096,  # as ppo.py: 256 games x 128 moves / 8 minibatches
    "tf32": True,  # TF32 matrix products on the GPU (about 10 bits of mantissa in products, fp32 sums)
    "lr_drop_at": [],  # env steps (absolute, so resumed runs keep them) at which lr is divided by 10, the rule of
    # the decayed n-tuple network (alpha / 10 at 50% and again at 75% of its budget). Empty: constant rate.
}


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    assert cfg["cet"] == "none", "ppo_gpu supports sampled targets only"
    seed_everything(cfg["seed"])
    agent = ppo.PPOAgent(cfg)
    dev = agent.dev
    ckpt_path = Path(out_dir) / "ckpt.pt"
    state = torch.load(ckpt_path, map_location=dev, weights_only=False) if ckpt_path.exists() else None
    if state is not None:  # drop rows logged after the checkpoint (a crash between logging and saving)
        prog = Path(out_dir) / "progress.jsonl"
        rows = [l for l in prog.read_text().splitlines() if l.strip()] if prog.exists() else []
        prog.write_text("".join(l + "\n" for l in rows if json.loads(l)["env_steps"] <= state["steps"]))
    log = RunLogger(out_dir, cfg, append=state is not None, wall_offset=0.0 if state is None else state["wall"])
    if cfg["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    net, opt = agent.net, agent.opt
    env = TorchEnv(cfg["n_envs"], dev, seed=cfg["seed"])
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(cfg["seed"]) + 12345)
    tracker = EpisodeTracker()
    N, Tn = cfg["n_envs"], cfg["rollout"]
    gamma, lam = cfg["gamma"], cfg["lam"]
    n = N * Tn
    mb = int(cfg["minibatch_size"])
    n_mb = max(1, n // mb)
    S = torch.empty((Tn, N, 16), dtype=torch.int8, device=dev)
    NX = torch.empty((Tn, N, 16), dtype=torch.int8, device=dev)
    Lg = torch.empty((Tn, N, 4), dtype=torch.bool, device=dev)
    A = torch.empty((Tn, N), dtype=torch.int64, device=dev)
    LP = torch.empty((Tn, N), dtype=torch.float32, device=dev)
    V = torch.empty((Tn, N), dtype=torch.float32, device=dev)
    Rw = torch.empty((Tn, N), dtype=torch.float32, device=dev)
    D = torch.empty((Tn, N), dtype=torch.bool, device=dev)
    steps, iters = 0, 0
    next_eval = cfg["eval_every"]
    total = int(cfg["env_steps"])
    if state is not None:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        if agent.sched is not None and state["sched"] is not None:
            agent.sched.load_state_dict(state["sched"])
        steps, iters, next_eval, tracker.total = state["steps"], state["iters"], state["next_eval"], state["episodes"]
        env.boards, env.scores, env.lengths = state["boards"], state["scores"], state["lengths"]
        env.afters, env.rewards, env.legal = env.all_moves(env.boards)
        env.gen.set_state(state["env_gen"].cpu())
        gen.set_state(state["gen"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:  # CPU-only machines have no CUDA RNG
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        print(f"[{cfg.get('name', 'ppo_gpu')} s{cfg['seed']}] resumed from {ckpt_path} at {steps} env steps "
              f"({state['wall']/60:.1f} min of training)", flush=True)
    t_start = time.perf_counter() - (0.0 if state is None else state["wall"])

    def save_ckpt():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                    "sched": None if agent.sched is None else agent.sched.state_dict(),
                    "steps": steps, "iters": iters, "next_eval": next_eval, "episodes": tracker.total,
                    "wall": time.perf_counter() - t_start, "boards": env.boards, "scores": env.scores,
                    "lengths": env.lengths, "env_gen": env.gen.get_state(), "gen": gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None, "cfg": cfg}, tmp)
        os.replace(tmp, ckpt_path)  # atomic: a crash while saving keeps the previous checkpoint
    wall_limit = None if cfg.get("wall_hours") is None else 3600.0 * float(cfg["wall_hours"])
    ep_buf, stats_acc = [], []
    while steps < total:
        if wall_limit is not None and time.perf_counter() - t_start > wall_limit:
            print(f"[{cfg.get('name', 'ppo_gpu')}] wall-clock limit reached at {steps} env steps", flush=True)
            break
        # ---- rollout, all on the GPU
        with torch.no_grad():
            for t in range(Tn):
                logits, v = net(one_hot(env.boards))
                dist = torch.distributions.Categorical(logits=masked_logits(logits, env.legal))
                a = dist.sample()
                S[t], Lg[t], A[t], LP[t], V[t] = env.boards, env.legal, a, dist.log_prob(a), h_inv(v)
                out = env.step(a)
                r = out["reward"]
                Rw[t] = r if cfg["reward"] == "raw" else torch.log2(1.0 + r)
                NX[t], D[t] = out["next"], out["done"]
                d = out["done"]
                ep_buf.append((out["ep_score"][d], out["ep_maxexp"][d], out["ep_len"][d]))
            steps += n
            iters += 1
            # ---- successor values V(s_{t+1}), 0 at the end of a game, then GAE (as ppo.py, sampled targets)
            nx = NX.reshape(-1, 16)
            v_next = torch.cat([h_inv(net(one_hot(nx[i : i + 65536]))[1]) for i in range(0, n, 65536)])
            v_next = torch.where(D.reshape(-1), torch.zeros_like(v_next), v_next).view(Tn, N)
            delta = Rw + gamma * v_next - V
            adv = torch.zeros_like(delta)
            last = torch.zeros(N, device=dev)
            notdone = (~D).float()
            for t in range(Tn - 1, -1, -1):
                last = delta[t] + gamma * lam * notdone[t] * last
                adv[t] = last
            ret = adv + V
        # ---- PPO update (loss as ppo.py)
        lr_now = cfg["lr"] * 0.1 ** sum(steps >= int(x) for x in cfg["lr_drop_at"])
        for g in opt.param_groups:
            g["lr"] = lr_now
        b_s, b_l, b_a = S.reshape(-1, 16), Lg.reshape(-1, 4), A.reshape(-1)
        b_lp, b_adv, b_ret = LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        ent_t, pg_t, vf_t, kl_t = [], [], [], []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(n, device=dev, generator=gen)
            for i in range(n_mb):
                idx = perm[i * mb : (i + 1) * mb]
                logits, vh = net(one_hot(b_s[idx]))
                dist = torch.distributions.Categorical(logits=masked_logits(logits, b_l[idx]))
                lp = dist.log_prob(b_a[idx])
                ratio = torch.exp(lp - b_lp[idx])
                ad = b_adv[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = -torch.min(ratio * ad, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad).mean()
                vf = F.smooth_l1_loss(vh, h(b_ret[idx]))
                ent = dist.entropy().mean()
                loss = pg + cfg["vf_coef"] * vf - cfg["ent_coef"] * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                opt.step()
                if agent.sched is not None:
                    agent.sched.step()
                with torch.no_grad():
                    ent_t.append(ent.detach())
                    pg_t.append(pg.detach())
                    vf_t.append(vf.detach())
                    kl_t.append(((ratio - 1) - torch.log(ratio)).mean().detach())
        st = torch.stack([torch.stack(x).mean() for x in (ent_t, pg_t, vf_t, kl_t)]).tolist()  # one sync per iteration
        stats_acc.append(dict(entropy=st[0], pg_loss=st[1], vf_loss=st[2], approx_kl=st[3],
                              adv_var=float(adv.var()), delta_sq=float((delta**2).mean())))
        if steps >= next_eval or steps >= total:
            next_eval += cfg["eval_every"]
            if ep_buf:
                sc, mx, ln = (torch.cat([e[k] for e in ep_buf]).cpu().numpy() for k in range(3))
                tracker.add(sc, mx, ln)
                ep_buf = []
            t_ev = time.perf_counter()  # periodic evaluation does not count as training time
            ev_s, _ = evaluate_policy(agent.policy(), cfg["eval_games"], seed=10_000 + steps)
            row = {"env_steps": steps, "iters": iters, **tracker.flush(), **ev_s}
            row.update({k: float(np.mean([d[k] for d in stats_acc])) for k in stats_acc[0]})
            row["moves_per_s"] = steps / max(1e-9, t_ev - t_start)
            row["lr"] = lr_now
            stats_acc = []
            row["train_time"] = t_ev - t_start  # training seconds so far, evaluations excluded
            log.log(row)
            t_start += time.perf_counter() - t_ev
            print(
                f"[{cfg.get('name', 'ppo_gpu')} s{cfg['seed']}] steps {steps:>11d} it {iters:>5d} "
                f"train {row.get('train_score', 0):8.0f} eval {ev_s['eval_mean']:8.0f} "
                f"2048 {100*ev_s['eval_reach_2048']:5.1f}% 4096 {100*ev_s['eval_reach_4096']:5.1f}% "
                f"ent {row['entropy']:.3f} kl {row['approx_kl']:.4f} vf {row['vf_loss']:.3f} lr {lr_now:.1e} "
                f"{row['moves_per_s']/1e3:.0f}k moves/s ({log.wall()/60:.1f} min)",
                flush=True,
            )
            save_ckpt()
        elif ep_buf and len(ep_buf) > 4096:  # keep the GPU buffer of finished games small
            sc, mx, ln = (torch.cat([e[k] for e in ep_buf]).cpu().numpy() for k in range(3))
            tracker.add(sc, mx, ln)
            ep_buf = []
    final, res = evaluate_policy(agent.policy(), cfg["final_games"], seed=999_999)
    agent.save(log.dir / "model.pt")
    np.savez_compressed(log.dir / "final_games.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    log.final({"env_steps": steps, "iters": iters, "wall": log.wall(), **final})
    return final
