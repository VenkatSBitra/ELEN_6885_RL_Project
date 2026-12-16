"""PPO with invalid-action masking, value rescaling and (lambda-weighted) Chance-Exact Targets.

GAE writes the advantage as A_t = sum_k (gamma*lambda)^k delta_{t+k}. The sampled successor value
V(s_{t+1}) appears with +gamma in delta_t and with -gamma*lambda in delta_{t+1}, so its spawn noise
is already cancelled except for a residual weight gamma*(1-lambda). Substituting the chance
expectation for V(s_{t+1}) in delta_t alone would *break* that cancellation and raise variance.
The correct Rao-Blackwellisation only touches the bootstrapped (1-lambda) part of the
lambda-return:

    delta'_t = r_t + gamma * [ (1-lambda) * E_{c~spawn(as_t)} V(c) + lambda * V(s_{t+1}) ] - V(s_t)

which is unbiased (a zero-mean control variate given as_t) and reduces to the CET TD error at
lambda = 0 and to plain GAE at lambda = 1. Its variance benefit therefore scales with (1-lambda)^2.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import targets as T
from ..encode import h, h_inv, one_hot
from ..env import bitboard as bb
from ..env.vec_env import VecEnv
from .common import EpisodeTracker, RunLogger, evaluate_policy, seed_everything
from .nets import ActorCritic, masked_logits, pick_device, torso_kwargs, warmup_scheduler

DEFAULTS = dict(
    algo="ppo",
    gamma=0.99,
    lam=0.95,
    lr=2.5e-4,
    n_envs=256,
    rollout=128,
    epochs=4,
    minibatches=8,
    clip=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    reward="raw",  # raw merge score | log: log2(1 + r) per move, as the DQN reward ablation (training signal only)
    grad_clip=0.5,
    filters=64,
    hidden=256,
    arch="cnn",  # cnn | mlp | transformer   (see nets.py; defaults reproduce the original learner)
    tf_dim=128,
    tf_layers=2,
    tf_heads=4,
    lr_warmup=0,  # >0: linear learning-rate warm-up over this many optimizer (minibatch) steps
    cet="none",
    env_steps=5_000_000,
    eval_every=500_000,
    wall_hours=None,  # stop (final eval + save) once this much wall time has elapsed; env_steps is then an upper bound
    eval_games=200,
    final_games=1000,
    device="auto",
    seed=0,
)


class PPOAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dev = pick_device(cfg["device"])
        self.net = ActorCritic(cfg["filters"], cfg["hidden"], cfg.get("arch", "cnn"), **torso_kwargs(cfg)).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=1e-5)
        self.sched = warmup_scheduler(self.opt, int(cfg.get("lr_warmup", 0)))
        self.mode, self.K = T.parse_mode(cfg["cet"])

    @torch.no_grad()
    def v_raw(self, boards):
        if len(boards) == 0:
            return torch.zeros(0, device=self.dev)
        out = []
        for i in range(0, len(boards), 65536):
            _, v = self.net(one_hot(boards[i : i + 65536], self.dev))
            out.append(h_inv(v))
        return torch.cat(out)

    @torch.no_grad()
    def g_fn(self, boards):
        """V(s) with V(terminal) = 0."""
        if len(boards) == 0:
            return torch.zeros(0, device=self.dev)
        term = torch.from_numpy(~bb.legal_mask_batch(boards).any(1)).to(self.dev)
        v = self.v_raw(boards)
        return torch.where(term, torch.zeros_like(v), v)

    @torch.no_grad()
    def act(self, boards, legal, rng):
        logits, v = self.net(one_hot(boards, self.dev))
        L = torch.from_numpy(legal).to(self.dev)
        dist = torch.distributions.Categorical(logits=masked_logits(logits, L))
        a = dist.sample()
        return a.cpu().numpy(), dist.log_prob(a).cpu().numpy(), h_inv(v).cpu().numpy()

    def policy(self):
        @torch.no_grad()
        def act(boards, legal):
            logits, _ = self.net(one_hot(boards, self.dev))
            L = torch.from_numpy(legal).to(self.dev)
            return masked_logits(logits, L).argmax(1).cpu().numpy()

        return act

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "cfg": self.cfg}, path)


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log = RunLogger(out_dir, cfg)
    agent = PPOAgent(cfg)
    env = VecEnv(cfg["n_envs"], seed=cfg["seed"])
    tracker = EpisodeTracker()
    N, Tn = cfg["n_envs"], cfg["rollout"]
    gamma, lam = cfg["gamma"], cfg["lam"]
    steps, iters = 0, 0
    next_eval = cfg["eval_every"]
    total = int(cfg["env_steps"])
    stats_acc = []
    t_start = time.perf_counter()
    wall_limit = None if cfg.get("wall_hours") is None else 3600.0 * float(cfg["wall_hours"])
    while steps < total:
        if wall_limit is not None and time.perf_counter() - t_start > wall_limit:
            print(f"[{cfg.get('name', 'ppo')}] wall-clock limit reached at {steps} env steps", flush=True)
            break
        S = np.zeros((Tn, N), np.uint64)
        Lg = np.zeros((Tn, N, 4), bool)
        A = np.zeros((Tn, N), np.int64)
        LP = np.zeros((Tn, N), np.float32)
        V = np.zeros((Tn, N), np.float32)
        Rw = np.zeros((Tn, N), np.float32)
        AF = np.zeros((Tn, N), np.uint64)
        NX = np.zeros((Tn, N), np.uint64)
        D = np.zeros((Tn, N), bool)
        for t in range(Tn):
            boards, legal = env.obs()
            a, lp, v = agent.act(boards, legal, rng)
            out = env.step(a)
            tracker.add(out["ep_score"], out["ep_maxexp"], out["ep_len"])
            S[t], Lg[t], A[t], LP[t], V[t] = boards, legal, a, lp, v
            rew = out["rewards"] if cfg["reward"] == "raw" else np.log2(1.0 + out["rewards"]).astype(np.float32)
            Rw[t], AF[t], NX[t], D[t] = rew, out["afters"], out["nexts"], out["dones"]
        steps += N * Tn
        iters += 1
        # ---- successor values: sampled V(s_{t+1}) (0 if terminal) and, for CET, E_c V(c)
        v_next = agent.g_fn(NX.reshape(-1)).cpu().numpy().reshape(Tn, N)
        if agent.mode == "sampled":
            boot = v_next
        else:
            ev = T.bootstrap_g(agent.g_fn, AF.reshape(-1), NX.reshape(-1), agent.mode, agent.K)
            ev = ev.cpu().numpy().reshape(Tn, N)
            boot = (1.0 - lam) * ev + lam * v_next
        delta = Rw + gamma * boot - V
        adv = np.zeros_like(delta)
        last = np.zeros(N, np.float32)
        for t in range(Tn - 1, -1, -1):
            last = delta[t] + gamma * lam * (1.0 - D[t]) * last
            adv[t] = last
        ret = adv + V
        # ---- PPO update
        b_s, b_l, b_a = S.reshape(-1), Lg.reshape(-1, 4), A.reshape(-1)
        b_lp, b_adv, b_ret = LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        n = len(b_s)
        mb = n // cfg["minibatches"]
        ent_l, pg_l, vf_l, kl_l = [], [], [], []
        for _ in range(cfg["epochs"]):
            perm = rng.permutation(n)
            for i in range(cfg["minibatches"]):
                idx = perm[i * mb : (i + 1) * mb]
                x = one_hot(b_s[idx], agent.dev)
                L = torch.from_numpy(b_l[idx]).to(agent.dev)
                logits, vh = agent.net(x)
                dist = torch.distributions.Categorical(logits=masked_logits(logits, L))
                at = torch.from_numpy(b_a[idx]).to(agent.dev)
                lp = dist.log_prob(at)
                ratio = torch.exp(lp - torch.from_numpy(b_lp[idx]).to(agent.dev))
                ad = torch.from_numpy(b_adv[idx]).to(agent.dev)
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = -torch.min(ratio * ad, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad).mean()
                vf = F.smooth_l1_loss(vh, h(torch.from_numpy(b_ret[idx]).to(agent.dev)))
                ent = dist.entropy().mean()
                loss = pg + cfg["vf_coef"] * vf - cfg["ent_coef"] * ent
                agent.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.net.parameters(), cfg["grad_clip"])
                agent.opt.step()
                if agent.sched is not None:
                    agent.sched.step()
                ent_l.append(ent.item())
                pg_l.append(pg.item())
                vf_l.append(vf.item())
                kl_l.append(((ratio - 1) - torch.log(ratio)).mean().item())
        stats_acc.append(
            dict(
                entropy=np.mean(ent_l),
                pg_loss=np.mean(pg_l),
                vf_loss=np.mean(vf_l),
                approx_kl=np.mean(kl_l),
                adv_var=float(adv.var()),
                delta_sq=float((delta**2).mean()),
            )
        )
        if steps >= next_eval or steps >= total:
            next_eval += cfg["eval_every"]
            t_ev = time.perf_counter()  # periodic evaluation does not count as training time
            ev_s, _ = evaluate_policy(agent.policy(), cfg["eval_games"], seed=10_000 + steps)
            row = {"env_steps": steps, "iters": iters, **tracker.flush(), **ev_s}
            row.update({k: float(np.mean([d[k] for d in stats_acc])) for k in stats_acc[0]})
            stats_acc = []
            # spawn variance of V over a sample of afterstates (diagnostic B1)
            sel = rng.integers(0, Tn * N, 1024)
            _, var = T.spawn_variance(agent.g_fn, AF.reshape(-1)[sel])
            row["diag_spawn_var"] = float(var.mean().item())
            row["diag_boot_noise"] = float(((gamma * (1 - lam)) ** 2) * var.mean().item())
            row["train_time"] = t_ev - t_start  # training seconds so far, evaluations excluded
            log.log(row)
            t_start += time.perf_counter() - t_ev
            print(
                f"[{cfg.get('name', 'ppo')} {cfg['cet']} s{cfg['seed']}] steps {steps:>9d} it {iters:>4d} "
                f"train {row.get('train_score', 0):8.0f} eval {ev_s['eval_mean']:8.0f} "
                f"2048 {100*ev_s['eval_reach_2048']:5.1f}% ent {row['entropy']:.3f} kl {row['approx_kl']:.4f} "
                f"vf {row['vf_loss']:.3f} ({log.wall()/60:.1f} min)",
                flush=True,
            )
    final, res = evaluate_policy(agent.policy(), cfg["final_games"], seed=999_999)
    agent.save(log.dir / "model.pt")
    np.savez_compressed(log.dir / "final_games.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    log.final({"env_steps": steps, "iters": iters, "wall": log.wall(), **final})
    return final
