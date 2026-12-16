"""Deep afterstate value learning (CNN V(afterstate), TD with gamma = 1).

Two target modes:
  * replay TD (lam = None): 1-step / n-step targets recomputed at every replay sample.
  * episodic lambda-returns (lam in [0, 1]): when an episode ends, targets are computed
    backwards over the whole trajectory (the forward view of TD(lambda)),
        G_t = (1 - lam) * b_t + lam * (r_{t+1} + G_{t+1}),   G_{T-1} = (1 - lam) * b_{T-1},
    with bootstrap b_t = g(s_{t+1}) (sampled) or E_{c ~ spawn(as_t)} g(c) (CET). This removes
    the one-step-per-target-sync propagation bottleneck of replay TD under gamma = 1, which is
    what lets n-tuple TD (backward episode updates) learn so much faster. CET only touches the
    (1 - lam)-weighted bootstrap, mirroring Prop. 3 for GAE.

The deep analogue of n-tuple afterstate TD (Szubert & Jaskowski 2014; Matsuzaki's DCNN):
    play:    a* = argmax_a legal [ R(s,a) + V(M(s,a)) ]
    target:  V(as_t) <- g(s_{t+1})                       (sampled)
             V(as_t) <- sum_c p_c g(c), c in C(as_t)      (CET)
    g(s) = max_a legal [ R(s,a) + V_target(M(s,a)) ],  g(terminal) = 0.
V is learned in h-space; expectations are taken in raw space before applying h.

Age-baseline decomposition (``age_baseline: true``)
---------------------------------------------------
A move never changes the tile sum S of the board ("age"; it grows only by the spawn), so all
sibling afterstates compared in one decision share S and any function of S is irrelevant to the
greedy decision. The value is split as

    V(as) = B(S(as)) + f_theta(as),

where B is a non-parametric 1-D baseline over age bins (S // age_bin), kept as a running mean of
the training targets per bin with an EMA floor (``age_beta``) so that it tracks the improving
policy; it is *not* learned by gradient. Each update call (the episodes finished at one env step,
or one replay batch) counts as a single observation per bin, because samples of one episode share
its outcome; counting them individually lets single high-variance returns jerk B around. The network is trained only on the residual
target - B(S), in the same sign-aware h-space as before (h is odd, so negative residuals are
fine; the residual is much smaller than V, so it sits in the less compressed range of h).
Greedy play, bootstrap targets (g_fn) and all diagnostics use the full V = B + f. B is updated
before the corresponding samples enter the replay buffer, so every trained bin has been seen.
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
from ..encode import all_symmetries, encode, h, h_inv, n_channels
from ..env import bitboard as bb
from ..env import symmetry as sym
from ..env.vec_env import VecEnv
from ..diagnostics import value_bias_probe
from .common import EpisodeTracker, RunLogger, evaluate_policy, linear_schedule, seed_everything
from .nets import VNet, pick_device, warmup_scheduler

DEFAULTS = dict(
    algo="afterstate",
    double=False,  # select the bootstrap move with the online net, evaluate with the target net
    bias_probe_games=20,  # value-bias probe (B2) at every eval checkpoint
    lam=None,  # None: replay TD; float: episodic lambda-returns computed at episode end
    lam_end=None,  # optional: anneal lambda linearly from `lam` to `lam_end` ...
    lam_anneal=(0.3, 0.6),  # ... between these fractions of the step budget
    n_step=1,  # V(as_t) <- r_{t+1} + ... + r_{t+n-1} + g(s_{t+n})   (CET marginalises the last spawn)
    lr=1e-4,
    lr_warmup=0,  # >0: linear learning-rate warm-up over this many updates
    vtransform="h",  # value-target transform: h (Pohlen et al. rescaling) | linear (y / vscale; Matsuzaki 2021)
    vscale=10000.0,  # scale of the linear transform
    vloss="huber",  # huber | mse (in transformed space)
    batch=512,
    buffer=500_000,
    n_envs=64,
    transitions_per_update=64,
    target_update=2000,
    tau=0.0,  # >0: Polyak target averaging every update (overrides target_update)
    eps_start=0.0,
    eps_end=0.0,
    eps_frac=0.1,
    learning_starts=20_000,
    filters=64,
    hidden=256,
    # state representation study (defaults reproduce the original learner)
    encoding="onehot",  # onehot | log2 | binary | rank | onehot_aux   (see encode.py)
    arch="cnn",  # cnn | mlp | transformer                          (see nets.py)
    symmetrize=False,  # D4-invariant value: V(b) = mean over the 8 symmetric images of b
    tf_dim=128,
    tf_layers=2,
    tf_heads=4,
    mlp_width=1024,
    augment=True,
    age_baseline=False,  # V = B(tile sum) + f_theta (see module docstring)
    age_bin=64,  # width of the age bins (tile-sum units)
    age_bins=2048,  # number of bins (ages beyond the last bin share it)
    age_beta=0.002,  # EMA floor of the per-bin running mean (one observation per update call)
    age_smooth=0.0,  # Gaussian smoothing of B over age bins (kernel sd in bins); 0 = raw bin means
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


class AfterReplay:
    """Stores (as_t, R, as_last, s_next): R = r_{t+1}+...+r_{t+n-1}, as_last = as_{t+n-1}."""

    def __init__(self, cap):
        self.cap = cap
        self.after = np.zeros(cap, np.uint64)
        self.R = np.zeros(cap, np.float32)
        self.last = np.zeros(cap, np.uint64)
        self.next = np.zeros(cap, np.uint64)
        self.i = 0
        self.size = 0

    def add(self, after, R, last, nxt):
        n = len(after)
        idx = (self.i + np.arange(n)) % self.cap
        self.after[idx], self.R[idx], self.last[idx], self.next[idx] = after, R, last, nxt
        self.i = (self.i + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def __len__(self):
        return self.size

    def sample(self, B, rng):
        idx = rng.integers(0, self.size, B)
        return self.after[idx], self.R[idx], self.last[idx], self.next[idx]


class AfterNStep:
    """Per-env n-step accumulation for afterstate targets.

    Item created at step t (afterstate as_t) collects rewards r_{t+1..t+n-1} and is emitted at
    step t+n-1 with as_last = as_{t+n-1}, s_next = s_{t+n}; on episode end all pending items are
    emitted with the final afterstate and the terminal successor.
    """

    def __init__(self, n_envs, n):
        self.n = n
        self.q = [[] for _ in range(n_envs)]  # each item: [as_t, R, k_rewards_collected]

    def push(self, afters, rewards, nexts, dones):
        out_a, out_R, out_l, out_n = [], [], [], []
        for i in range(len(afters)):
            q = self.q[i]
            for item in q:  # reward of this step belongs to all earlier pending items
                item[1] += float(rewards[i])
                item[2] += 1
            q.append([afters[i], 0.0, 0])
            keep = []
            for item in q:
                if item[2] >= self.n - 1 or dones[i]:
                    out_a.append(item[0]); out_R.append(item[1]); out_l.append(afters[i]); out_n.append(nexts[i])
                else:
                    keep.append(item)
            self.q[i] = keep
        if not out_a:
            return None
        return (np.array(out_a, np.uint64), np.array(out_R, np.float32),
                np.array(out_l, np.uint64), np.array(out_n, np.uint64))


@njit(cache=True)
def tile_sums(boards):
    """Tile sum S (the board's "age") of every uint64 board."""
    out = np.zeros(boards.shape[0], dtype=np.int64)
    for k in range(boards.shape[0]):
        b = boards[k]
        s = 0
        for i in range(16):
            e = (b >> np.uint64(4 * i)) & np.uint64(0xF)
            if e > 0:
                s += np.int64(1) << np.int64(e)
        out[k] = s
    return out


class AgeBaseline:
    """B(S): running mean of targets per age bin, with an EMA floor (non-parametric, no gradient)."""

    def __init__(self, bin_width: int, n_bins: int, beta: float, device, smooth: float = 0.0):
        self.bin_width, self.n_bins, self.beta = int(bin_width), int(n_bins), float(beta)
        self.smooth = float(smooth)  # Gaussian kernel width (in bins) over visited bins; 0 = off
        self.mean = np.zeros(self.n_bins, np.float64)
        self.count = np.zeros(self.n_bins, np.float64)
        self.dev = device
        self.table = torch.zeros(self.n_bins, device=device)

    def _refresh(self) -> None:
        tab = self.mean
        if self.smooth > 0:  # visit-weighted kernel smoothing: B must not carry bin-to-bin noise
            r = int(np.ceil(3 * self.smooth))
            k = np.exp(-0.5 * (np.arange(-r, r + 1) / self.smooth) ** 2)
            wv = (self.count > 0).astype(np.float64)
            num = np.convolve(self.mean * wv, k, mode="same")
            den = np.convolve(wv, k, mode="same")
            tab = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
        self.table = torch.from_numpy(tab.astype(np.float32)).to(self.dev)

    def bins(self, boards) -> np.ndarray:
        S = tile_sums(np.ascontiguousarray(boards, dtype=np.uint64))
        return np.minimum(S // self.bin_width, self.n_bins - 1)

    def update(self, boards, targets) -> None:
        k = self.bins(boards)
        t = np.asarray(targets, np.float64)
        c = np.bincount(k, minlength=self.n_bins).astype(np.float64)
        tot = np.bincount(k, weights=t, minlength=self.n_bins)
        hit = c > 0
        m = tot[hit] / c[hit]
        # samples of one call (finished episodes / one replay batch) are strongly correlated (same
        # episode outcome), so each call counts as ONE observation per bin: running mean over calls,
        # then an EMA with floor beta.
        self.count[hit] += 1.0
        rate = np.maximum(1.0 / self.count[hit], self.beta)
        self.mean[hit] += rate * (m - self.mean[hit])
        self._refresh()

    def lookup(self, boards) -> torch.Tensor:
        return self.table[torch.from_numpy(self.bins(boards)).to(self.dev)]

    def state(self) -> dict:
        return {"mean": self.mean.copy(), "count": self.count.copy()}

    def load(self, st: dict) -> None:
        self.mean[:] = st["mean"]
        self.count[:] = st["count"]
        self._refresh()


@njit(cache=True)
def _lambda_returns(b, r, lam):
    T = b.shape[0]
    G = np.zeros(T)
    G[T - 1] = (1.0 - lam) * b[T - 1]
    for t in range(T - 2, -1, -1):
        G[t] = (1.0 - lam) * b[t] + lam * (r[t + 1] + G[t + 1])
    return G


class EpisodeCollector:
    """Collect whole trajectories per env; return finished episodes as (afters, rewards, nexts)."""

    def __init__(self, n_envs):
        self.af = [[] for _ in range(n_envs)]
        self.r = [[] for _ in range(n_envs)]
        self.nx = [[] for _ in range(n_envs)]

    def push(self, afters, rewards, nexts, dones):
        done_eps = []
        for i in range(len(afters)):
            self.af[i].append(afters[i])
            self.r[i].append(rewards[i])
            self.nx[i].append(nexts[i])
            if dones[i]:
                done_eps.append((np.array(self.af[i], np.uint64), np.array(self.r[i], np.float64),
                                 np.array(self.nx[i], np.uint64)))
                self.af[i], self.r[i], self.nx[i] = [], [], []
        return done_eps


class LambdaReplay:
    def __init__(self, cap):
        self.cap = cap
        self.after = np.zeros(cap, np.uint64)
        self.G = np.zeros(cap, np.float32)
        self.next = np.zeros(cap, np.uint64)
        self.i = 0
        self.size = 0

    def add(self, after, G, nxt):
        n = len(after)
        idx = (self.i + np.arange(n)) % self.cap
        self.after[idx], self.G[idx], self.next[idx] = after, G, nxt
        self.i = (self.i + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def __len__(self):
        return self.size

    def sample(self, B, rng):
        idx = rng.integers(0, self.size, B)
        return self.after[idx], self.G[idx], self.next[idx]


def make_vnet(cfg) -> VNet:
    return VNet(cfg["filters"], cfg["hidden"], n_channels(cfg.get("encoding", "onehot")), cfg.get("arch", "cnn"),
                tf_dim=cfg.get("tf_dim", 128), tf_layers=cfg.get("tf_layers", 2), tf_heads=cfg.get("tf_heads", 4),
                mlp_width=cfg.get("mlp_width", 1024))


class AfterstateAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dev = pick_device(cfg["device"])
        self.v = make_vnet(cfg).to(self.dev)
        self.v_t = copy.deepcopy(self.v).eval()
        self.opt = torch.optim.Adam(self.v.parameters(), lr=cfg["lr"])
        self.sched = warmup_scheduler(self.opt, int(cfg.get("lr_warmup", 0)))
        self.mode, self.K = T.parse_mode(cfg["cet"])
        self.ab = (AgeBaseline(cfg["age_bin"], cfg["age_bins"], cfg["age_beta"], self.dev, cfg.get("age_smooth", 0.0))
                   if cfg.get("age_baseline", False) else None)

    def enc(self, y):
        """Raw value -> network target space."""
        return h(y) if self.cfg.get("vtransform", "h") == "h" else y / self.cfg.get("vscale", 1e4)

    def dec(self, p):
        """Network output -> raw value."""
        return h_inv(p) if self.cfg.get("vtransform", "h") == "h" else p * self.cfg.get("vscale", 1e4)

    def vloss(self, pred, y):
        t = self.enc(y)
        return F.mse_loss(pred, t) if self.cfg.get("vloss", "huber") == "mse" else F.smooth_l1_loss(pred, t)

    def forward(self, net, boards) -> torch.Tensor:
        """Prediction in h-space for uint64 boards under the configured encoding."""
        x = encode(boards, self.dev, self.cfg["encoding"])
        if self.cfg["symmetrize"]:
            return net(all_symmetries(x)).view(8, -1).mean(0)
        return net(x)

    @torch.no_grad()
    def v_raw(self, boards, net=None, chunk=16384) -> torch.Tensor:
        net = net or self.v
        if len(boards) == 0:
            return torch.zeros(0, device=self.dev)
        if self.cfg["symmetrize"]:
            chunk //= 8
        if len(boards) <= chunk:
            v = self.dec(self.forward(net, boards))
        else:
            v = torch.cat([self.dec(self.forward(net, boards[i:i + chunk])) for i in range(0, len(boards), chunk)])
        if self.ab is not None:  # V = B(age) + f
            v = v + self.ab.lookup(boards)
        return v

    @torch.no_grad()
    def move_values(self, boards, net=None):
        """R(s,a) + V(M(s,a)) for every action; -inf for illegal. Returns (vals[N,4] tensor, legal)."""
        A, R, L = bb.all_moves_batch(np.ascontiguousarray(boards, dtype=np.uint64))
        vals = torch.full((len(boards), 4), -1e30, device=self.dev)
        Lt = torch.from_numpy(L).to(self.dev)
        if L.any():
            vals[Lt] = torch.from_numpy(R[L]).to(self.dev) + self.v_raw(A[L], net)
        return vals, Lt

    @torch.no_grad()
    def g_fn(self, boards):
        if len(boards) == 0:
            return torch.zeros(0, device=self.dev)
        vals, L = self.move_values(boards, self.v_t)
        if self.cfg["double"]:
            sel, _ = self.move_values(boards, self.v)
            g = vals.gather(1, sel.argmax(1, keepdim=True)).squeeze(1)
        else:
            g = vals.max(1).values
        return torch.where(L.any(1), g, torch.zeros_like(g))

    def pred_policy(self, boards, legal):
        vals, _ = self.move_values(boards)
        vals = vals.cpu().numpy()
        a = vals.argmax(1)
        return a, vals[np.arange(len(a)), a]

    def act(self, boards, legal, eps, rng):
        vals, _ = self.move_values(boards)
        a = vals.argmax(1).cpu().numpy()
        if eps > 0:
            explore = rng.random(len(boards)) < eps
            if explore.any():
                u = rng.random((explore.sum(), 4)) * legal[explore]
                a[explore] = u.argmax(1)
        return a

    def policy(self):
        def act(boards, legal):
            vals, _ = self.move_values(boards)
            return vals.argmax(1).cpu().numpy()

        return act

    @torch.no_grad()
    def episode_targets(self, episodes, lam):
        """lambda-returns for a list of finished episodes (one batched bootstrap evaluation)."""
        af = np.concatenate([e[0] for e in episodes])
        nx = np.concatenate([e[2] for e in episodes])
        if lam >= 1.0:  # Monte Carlo returns: the bootstrap carries zero weight
            out = [_lambda_returns(np.zeros(len(a)), r, 1.0) for a, r, n in episodes]
            return af, np.concatenate(out).astype(np.float32), nx
        b_all = []
        for i in range(0, len(af), 8192):
            b_all.append(T.bootstrap_g(self.g_fn, af[i:i + 8192], nx[i:i + 8192], self.mode, self.K).float().cpu().numpy())
        b_all = np.concatenate(b_all).astype(np.float64)
        out, k = [], 0
        for a, r, n in episodes:
            Tn = len(a)
            out.append(_lambda_returns(b_all[k:k + Tn], r, lam))
            k += Tn
        return af, np.concatenate(out).astype(np.float32), nx

    def update_lambda(self, batch, rng):
        after, G, _ = batch
        if self.cfg["augment"]:
            t = rng.integers(0, 8, len(after))
            after = sym.transform_boards_per_item(after[:, None], t, sym.DEST)[:, 0]
        pred = self.forward(self.v, after)
        y = torch.from_numpy(G).to(self.dev)
        if self.ab is not None:  # train f on the residual (the age is symmetry-invariant)
            y = y - self.ab.lookup(after)
        loss = self.vloss(pred, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.v.parameters(), self.cfg["grad_clip"])
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
        return float(loss.item())

    def update(self, batch, rng):
        after, R, last, nxt = batch
        y = torch.from_numpy(R).to(self.dev) + T.bootstrap_g(self.g_fn, last, nxt, self.mode, self.K)
        if self.ab is not None:  # replay TD: baseline tracks the bootstrapped targets
            self.ab.update(after, y.double().cpu().numpy())
            y = y - self.ab.lookup(after)
        if self.cfg["augment"]:
            t = rng.integers(0, 8, len(after))
            after = sym.transform_boards_per_item(after[:, None], t, sym.DEST)[:, 0]
        pred = self.forward(self.v, after)
        loss = self.vloss(pred, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.v.parameters(), self.cfg["grad_clip"])
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
        return float(loss.item())

    @torch.no_grad()
    def diagnostics(self, replay, rng, n=1024):
        smp = replay.sample(n, rng)
        if len(smp) == 3:  # lambda replay: (after, G, next) -> 1-step quantities
            after, nxt = smp[0], smp[2]
            R, last = np.zeros(len(after), np.float32), after
        else:
            after, R, last, nxt = smp
        G_s = torch.from_numpy(R).to(self.dev) + self.g_fn(nxt)
        mean, var = T.spawn_variance(self.g_fn, last)
        v = self.v_raw(after)
        td_sq = ((G_s - v) ** 2).mean().item()
        sv = var.mean().item()
        return {"diag_td_sq": td_sq, "diag_spawn_var": sv, "diag_spawn_share": sv / max(td_sq, 1e-9)}

    def save(self, path):
        d = {"v": self.v.state_dict(), "cfg": self.cfg}
        if self.ab is not None:
            d["age_baseline"] = self.ab.state()
        torch.save(d, path)

    def load_state(self, sd: dict) -> None:
        self.v.load_state_dict(sd["v"])
        self.v_t.load_state_dict(sd["v"])
        if self.ab is not None and "age_baseline" in sd:
            self.ab.load(sd["age_baseline"])


def train(cfg: dict, out_dir: str):
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log = RunLogger(out_dir, cfg)
    agent = AfterstateAgent(cfg)
    env = VecEnv(cfg["n_envs"], seed=cfg["seed"])
    lam_mode = cfg["lam"] is not None

    def current_lam(frac):
        lam0 = float(cfg["lam"]) if lam_mode else 0.0
        if cfg["lam_end"] is None:
            return lam0
        a, b = cfg["lam_anneal"]
        w = min(max((frac - a) / max(b - a, 1e-9), 0.0), 1.0)
        return lam0 + w * (float(cfg["lam_end"]) - lam0)
    replay = LambdaReplay(cfg["buffer"]) if lam_mode else AfterReplay(cfg["buffer"])
    nstep = AfterNStep(cfg["n_envs"], cfg["n_step"])
    collector = EpisodeCollector(cfg["n_envs"])
    eps_f = linear_schedule(cfg["eps_start"], cfg["eps_end"], cfg["eps_frac"])
    tracker = EpisodeTracker()
    steps, updates, pending, losses = 0, 0, 0.0, []
    next_eval = cfg["eval_every"]
    total = int(cfg["env_steps"])
    t_start = time.perf_counter()
    wall_limit = None if cfg.get("wall_hours") is None else 3600.0 * float(cfg["wall_hours"])
    while steps < total:
        if wall_limit is not None and time.perf_counter() - t_start > wall_limit:
            print(f"[{cfg.get('name', 'afterstate')}] wall-clock limit reached at {steps} env steps", flush=True)
            break
        boards, legal = env.obs()
        prog = (time.perf_counter() - t_start) / wall_limit if cfg.get("clock_schedule") else steps / total
        eps = eps_f(prog)
        acts = agent.act(boards, legal, eps, rng)
        out = env.step(acts)
        tracker.add(out["ep_score"], out["ep_maxexp"], out["ep_len"])
        if lam_mode:
            eps_done = collector.push(out["afters"], out["rewards"], out["nexts"], out["dones"])
            if eps_done:
                af_, G_, nx_ = agent.episode_targets(eps_done, current_lam(prog))
                if agent.ab is not None:
                    agent.ab.update(af_, G_)
                replay.add(af_, G_, nx_)
        else:
            tr = nstep.push(out["afters"], out["rewards"], out["nexts"], out["dones"])
            if tr is not None:
                replay.add(*tr)
        steps += cfg["n_envs"]
        if len(replay) >= cfg["learning_starts"]:
            pending += cfg["n_envs"] / cfg["transitions_per_update"]
            while pending >= 1.0:
                batch = replay.sample(cfg["batch"], rng)
                losses.append(agent.update_lambda(batch, rng) if lam_mode else agent.update(batch, rng))
                updates += 1
                pending -= 1.0
                if cfg["tau"] > 0:
                    with torch.no_grad():
                        for pt, po in zip(agent.v_t.parameters(), agent.v.parameters()):
                            pt.lerp_(po, cfg["tau"])
                elif updates % cfg["target_update"] == 0:
                    agent.v_t.load_state_dict(agent.v.state_dict())
        if steps >= next_eval or steps >= total:
            next_eval += cfg["eval_every"]
            t_ev = time.perf_counter()  # periodic evaluation does not count as training time
            ev, _ = evaluate_policy(agent.policy(), cfg["eval_games"], seed=10_000 + steps)
            row = {"env_steps": steps, "updates": updates, "eps": eps, **tracker.flush(), **ev}
            if lam_mode:
                row["lam"] = current_lam(prog)
            row["loss"] = float(np.mean(losses)) if losses else math.nan
            losses = []
            if len(replay) >= cfg["batch"]:
                row.update(agent.diagnostics(replay, rng))
            if cfg["bias_probe_games"] > 0:
                vb = value_bias_probe(agent.pred_policy, cfg["bias_probe_games"], 1.0, seed=20_000 + steps)
                row["diag_value_bias_rel"] = vb["bias_rel"]
                row["diag_value_abs_err_rel"] = vb["abs_err_rel"]
            row["train_time"] = t_ev - t_start  # training seconds so far, evaluations excluded
            log.log(row)
            t_start += time.perf_counter() - t_ev
            print(
                f"[{cfg.get('name', 'afterstate')} {cfg['cet']} s{cfg['seed']}] steps {steps:>9d} upd {updates:>7d} "
                f"train {row.get('train_score', 0):8.0f} eval {ev['eval_mean']:8.0f} "
                f"2048 {100*ev['eval_reach_2048']:5.1f}% 4096 {100*ev['eval_reach_4096']:5.1f}% "
                f"loss {row['loss']:.4f} spawn-share {row.get('diag_spawn_share', math.nan):.3f} "
                f"vbias {row.get('diag_value_bias_rel', math.nan):+.2f} ({log.wall()/60:.1f} min)",
                flush=True,
            )
    final, res = evaluate_policy(agent.policy(), cfg["final_games"], seed=999_999)
    agent.save(log.dir / "model.pt")
    np.savez_compressed(log.dir / "final_games.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    n_params = sum(q.numel() for q in agent.v.parameters())
    log.final({"env_steps": steps, "updates": updates, "wall": log.wall(), "n_params": n_params,
               "encoding": cfg["encoding"], "arch": cfg["arch"], "symmetrize": bool(cfg["symmetrize"]), **final})
    return final
