"""DQN family (DQN / Double / Dueling / n-step) with action masking, value rescaling and
optional Chance-Exact Targets.

Target for a stored n-step transition (s_t, a_t, R^(n), as_last, s_next):
    y = R^(n) + gamma^n * G,   G = g(s_next)                (sampled)
                               G = E_{c ~ spawn(as_last)} g(c)   (CET)
g already returns 0 for terminal boards, so no done-mask is applied (crucially, CET must not be
zeroed when the *realised* successor was terminal: most other spawn outcomes are not).
Q is learned in h-space: loss = Huber(Q_h(s,a), h(y)).
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from .. import targets as T
from ..encode import h, h_inv, one_hot
from ..env import bitboard as bb
from ..env import symmetry as sym
from ..env.vec_env import VecEnv
from ..diagnostics import value_bias_probe
from .common import EpisodeTracker, RunLogger, evaluate_policy, linear_schedule, seed_everything
from .nets import QNet, pick_device, torso_kwargs, warmup_scheduler

DEFAULTS = dict(
    algo="dqn",
    double=False,
    dueling=False,
    n_step=1,
    gamma=0.99,
    reward="raw",  # raw merge score | log: log2(1 + r)  (ablation B4)
    shaping=0.0,  # >0: potential-based shaping scale (Ng et al. 1999); 0 disables
    bias_probe_games=20,  # value-bias probe (B2) at every eval checkpoint  # raw merge score | log: log2(1 + r)  (ablation B4)
    lr=1e-4,
    batch=512,
    buffer=1_000_000,
    n_envs=64,
    transitions_per_update=64,
    target_update=2000,
    tau=0.0,  # >0: Polyak target averaging every update (overrides target_update)
    eps_start=1.0,
    eps_end=0.01,
    eps_frac=0.1,
    learning_starts=20_000,
    filters=64,
    hidden=256,
    arch="cnn",  # cnn | mlp | transformer   (see nets.py; defaults reproduce the original learner)
    tf_dim=128,
    tf_layers=2,
    tf_heads=4,
    lr_warmup=0,  # >0: linear learning-rate warm-up over this many updates
    augment=True,
    cet="none",
    env_steps=5_000_000,
    eval_every=500_000,
    wall_hours=None,  # stop (final eval + save) once this much wall time has elapsed; env_steps is then an upper bound
    clock_schedule=False,  # True (needs wall_hours): budget-relative schedules follow the clock, progress = elapsed / wall time
    eval_games=200,
    final_games=1000,
    grad_clip=10.0,
    device="auto",
    seed=0,
)


@njit(cache=True)
def _potential(boards):
    """Phi(s) = 10 * #empty + 20 * [max tile in a corner] * log2(max tile)."""
    out = np.zeros(boards.shape[0])
    for n in range(boards.shape[0]):
        b = boards[n]
        empty = 0
        m = 0
        for i in range(16):
            e = np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF))
            if e == 0:
                empty += 1
            if e > m:
                m = e
        corner = 0.0
        for i in (0, 3, 12, 15):
            if np.int64((b >> np.uint64(4 * i)) & np.uint64(0xF)) == m:
                corner = 1.0
        out[n] = 10.0 * empty + 20.0 * corner * m
    return out


def potential(boards):
    return _potential(np.ascontiguousarray(boards, dtype=np.uint64))


class Replay:
    def __init__(self, cap: int):
        self.cap = cap
        self.s = np.zeros(cap, np.uint64)
        self.a = np.zeros(cap, np.int64)
        self.R = np.zeros(cap, np.float32)
        self.after = np.zeros(cap, np.uint64)
        self.next = np.zeros(cap, np.uint64)
        self.gn = np.zeros(cap, np.float32)
        self.i = 0
        self.size = 0

    def add(self, s, a, R, after, nxt, gn):
        n = len(s)
        idx = (self.i + np.arange(n)) % self.cap
        self.s[idx], self.a[idx], self.R[idx] = s, a, R
        self.after[idx], self.next[idx], self.gn[idx] = after, nxt, gn
        self.i = (self.i + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def __len__(self):
        return self.size

    def sample(self, B: int, rng):
        idx = rng.integers(0, len(self), B)
        return self.s[idx], self.a[idx], self.R[idx], self.after[idx], self.next[idx], self.gn[idx]


class NStep:
    """Per-environment n-step accumulation; emits (s, a, R, as_last, s_next, gamma^k)."""

    def __init__(self, n_envs: int, n: int, gamma: float):
        self.n, self.gamma = n, gamma
        self.q = [[] for _ in range(n_envs)]

    def push(self, s, a, r, after, nxt, done):
        out = []
        for i in range(len(s)):
            q = self.q[i]
            q.append((s[i], a[i], r[i], after[i], nxt[i]))
            if len(q) == self.n or done[i]:
                while q:
                    R, g = 0.0, 1.0
                    for (_, _, rk, _, _) in q:
                        R += g * rk
                        g *= self.gamma
                    s0, a0 = q[0][0], q[0][1]
                    out.append((s0, a0, R, q[-1][3], q[-1][4], g))
                    q.pop(0)
                    if not done[i]:
                        break
        if not out:
            return None
        s0, a0, R, af, nx, g = zip(*out)
        return (
            np.array(s0, np.uint64),
            np.array(a0, np.int64),
            np.array(R, np.float32),
            np.array(af, np.uint64),
            np.array(nx, np.uint64),
            np.array(g, np.float32),
        )


class DQNAgent:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dev = pick_device(cfg["device"])
        self.q = QNet(cfg["filters"], cfg["hidden"], cfg["dueling"], cfg.get("arch", "cnn"), **torso_kwargs(cfg)).to(self.dev)
        self.q_t = copy.deepcopy(self.q).eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])
        self.sched = warmup_scheduler(self.opt, int(cfg.get("lr_warmup", 0)))
        self.mode, self.K = T.parse_mode(cfg["cet"])

    # ---------------------------------------------------------------- value functions
    @torch.no_grad()
    def q_raw(self, boards: np.ndarray, net=None) -> torch.Tensor:
        net = net or self.q
        return h_inv(net(one_hot(boards, self.dev)))

    @torch.no_grad()
    def g_fn(self, boards: np.ndarray) -> torch.Tensor:
        if len(boards) == 0:
            return torch.zeros(0, device=self.dev)
        legal = torch.from_numpy(bb.legal_mask_batch(boards)).to(self.dev)
        x = one_hot(boards, self.dev)
        qt = h_inv(self.q_t(x))
        if self.cfg["double"]:
            qo = self.q(x).masked_fill(~legal, -1e9)
            v = qt.gather(1, qo.argmax(1, keepdim=True)).squeeze(1)
        else:
            v = qt.masked_fill(~legal, -1e30).max(1).values
        return torch.where(legal.any(1), v, torch.zeros_like(v))

    def act(self, boards, legal, eps: float, rng) -> np.ndarray:
        q = self.q_raw(boards).cpu().numpy()
        q = np.where(legal, q, -np.inf)
        a = q.argmax(1)
        explore = rng.random(len(boards)) < eps
        if explore.any():
            u = rng.random((explore.sum(), 4)) * legal[explore]
            a[explore] = u.argmax(1)
        return a

    def policy(self):
        def act(boards, legal):
            q = self.q_raw(boards).cpu().numpy()
            return np.where(legal, q, -np.inf).argmax(1)

        return act

    def pred_policy(self, boards, legal):
        q = np.where(legal, self.q_raw(boards).cpu().numpy(), -np.inf)
        a = q.argmax(1)
        return a, q[np.arange(len(a)), a]

    # ---------------------------------------------------------------- learning
    def update(self, batch, rng) -> float:
        s, a, R, after, nxt, gn = batch
        G = T.bootstrap_g(self.g_fn, after, nxt, self.mode, self.K)
        y = torch.from_numpy(R).to(self.dev) + torch.from_numpy(gn).to(self.dev) * G
        if self.cfg["augment"]:
            t = rng.integers(0, 8, len(s))
            s = sym.transform_boards_per_item(s[:, None], t, sym.DEST)[:, 0]
            a = sym.ACT[t, a]
        qs = self.q(one_hot(s, self.dev)).gather(1, torch.from_numpy(a).to(self.dev)[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(qs, h(y))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg["grad_clip"])
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
        return float(loss.item())

    @torch.no_grad()
    def diagnostics(self, replay: Replay, rng, n: int = 1024) -> dict:
        """Spawn-noise share of the sampled TD error (B1) on replayed transitions."""
        s, a, R, after, nxt, gn = replay.sample(n, rng)
        G_s = self.g_fn(nxt)
        mean, var = T.spawn_variance(self.g_fn, after)
        gn_t = torch.from_numpy(gn).to(self.dev)
        q = self.q_raw(s).gather(1, torch.from_numpy(a).to(self.dev)[:, None]).squeeze(1)
        y_s = torch.from_numpy(R).to(self.dev) + gn_t * G_s
        td_sq = ((y_s - q) ** 2).mean().item()
        sv = (gn_t**2 * var).mean().item()
        return {"diag_td_sq": td_sq, "diag_spawn_var": sv, "diag_spawn_share": sv / max(td_sq, 1e-9)}

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "cfg": self.cfg}, path)


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log = RunLogger(out_dir, cfg)
    agent = DQNAgent(cfg)
    env = VecEnv(cfg["n_envs"], seed=cfg["seed"])
    replay = Replay(cfg["buffer"])
    nstep = NStep(cfg["n_envs"], cfg["n_step"], cfg["gamma"])
    eps_f = linear_schedule(cfg["eps_start"], cfg["eps_end"], cfg["eps_frac"])
    tracker = EpisodeTracker()
    steps, updates, pending, losses = 0, 0, 0.0, []
    next_eval = cfg["eval_every"]
    total = int(cfg["env_steps"])
    t_start = time.perf_counter()
    wall_limit = None if cfg.get("wall_hours") is None else 3600.0 * float(cfg["wall_hours"])
    while steps < total:
        if wall_limit is not None and time.perf_counter() - t_start > wall_limit:
            print(f"[{cfg.get('name', 'dqn')}] wall-clock limit reached at {steps} env steps", flush=True)
            break
        boards, legal = env.obs()
        prog = (time.perf_counter() - t_start) / wall_limit if cfg.get("clock_schedule") else steps / total
        eps = eps_f(prog)
        acts = agent.act(boards, legal, eps, rng)
        out = env.step(acts)
        tracker.add(out["ep_score"], out["ep_maxexp"], out["ep_len"])
        rew = out["rewards"] if cfg["reward"] == "raw" else np.log2(1.0 + out["rewards"]).astype(np.float32)
        if cfg["shaping"] > 0:  # r' = r + gamma*Phi(s') - Phi(s), Phi(terminal) = 0: policy-invariant
            phi_s = potential(boards)
            phi_n = np.where(out["dones"], 0.0, potential(out["nexts"]))
            rew = (rew + cfg["shaping"] * (cfg["gamma"] * phi_n - phi_s)).astype(np.float32)
        tr = nstep.push(boards, acts, rew, out["afters"], out["nexts"], out["dones"])
        if tr is not None:
            replay.add(*tr)
        steps += cfg["n_envs"]
        if len(replay) >= cfg["learning_starts"]:
            pending += cfg["n_envs"] / cfg["transitions_per_update"]
            while pending >= 1.0:
                losses.append(agent.update(replay.sample(cfg["batch"], rng), rng))
                updates += 1
                pending -= 1.0
                if cfg["tau"] > 0:
                    with torch.no_grad():
                        for pt, po in zip(agent.q_t.parameters(), agent.q.parameters()):
                            pt.lerp_(po, cfg["tau"])
                elif updates % cfg["target_update"] == 0:
                    agent.q_t.load_state_dict(agent.q.state_dict())
        if steps >= next_eval or steps >= total:
            next_eval += cfg["eval_every"]
            t_ev = time.perf_counter()  # periodic evaluation does not count as training time
            ev, _ = evaluate_policy(agent.policy(), cfg["eval_games"], seed=10_000 + steps)
            row = {"env_steps": steps, "updates": updates, "eps": eps, **tracker.flush(), **ev}
            row["loss"] = float(np.mean(losses)) if losses else math.nan
            losses = []
            if len(replay) >= cfg["batch"]:
                row.update(agent.diagnostics(replay, rng))
            if cfg["bias_probe_games"] > 0:
                vb = value_bias_probe(agent.pred_policy, cfg["bias_probe_games"], cfg["gamma"], seed=20_000 + steps)
                row["diag_value_bias_rel"] = vb["bias_rel"]
                row["diag_value_abs_err_rel"] = vb["abs_err_rel"]
            row["train_time"] = t_ev - t_start  # training seconds so far, evaluations excluded
            log.log(row)
            t_start += time.perf_counter() - t_ev
            print(
                f"[{cfg['name'] if 'name' in cfg else 'dqn'} s{cfg['seed']}] steps {steps:>9d} "
                f"upd {updates:>7d} eps {eps:.3f} train {row.get('train_score', 0):8.0f} "
                f"eval {ev['eval_mean']:8.0f} 2048 {100*ev['eval_reach_2048']:5.1f}% "
                f"loss {row['loss']:.4f} spawn-share {row.get('diag_spawn_share', math.nan):.3f} "
                f"vbias {row.get('diag_value_bias_rel', math.nan):+.2f} ({log.wall()/60:.1f} min)",
                flush=True,
            )
    final, res = evaluate_policy(agent.policy(), cfg["final_games"], seed=999_999)
    agent.save(log.dir / "model.pt")
    np.savez_compressed(log.dir / "final_games.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    log.final({"env_steps": steps, "updates": updates, "wall": log.wall(), **final})
    return final
