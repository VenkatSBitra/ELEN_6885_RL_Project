"""Load trained agents from run directories and expose uniform interfaces:

    policy(boards, legal) -> actions             greedy 1-ply policy
    g_fn(boards) -> torch raw values             the learner's bootstrap function (for search)
    pred_policy(boards, legal) -> (a, value)     for the value-bias probe
    gamma                                        discount used by the learner
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from .agents import afterstate_net, dqn, ppo
from .agents.ntuple import NTupleNet, value as nt_value, g_value as nt_g
from .env import bitboard as bb


class Loaded:
    def __init__(self, kind, obj, gamma, policy, g_fn, pred_policy):
        self.kind, self.obj, self.gamma = kind, obj, gamma
        self.policy, self.g_fn, self.pred_policy = policy, g_fn, pred_policy


def load_run(run_dir: str | Path, device: str = "auto") -> Loaded:
    d = Path(run_dir)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    algo = cfg["algo"]
    if algo == "ntuple":
        net = NTupleNet.load(d / "weights.npz")

        def g_fn(boards):
            return torch.tensor([nt_g(net.w, net.iso, b) for b in boards], dtype=torch.float64)

        def pred_policy(boards, legal):
            a = net.policy()(boards, legal)
            A, R, _ = bb.all_moves_batch(boards)
            v = np.array([R[i, a[i]] + nt_value(net.w, net.iso, A[i, a[i]]) for i in range(len(boards))])
            return a, v

        return Loaded("ntuple", net, 1.0, net.policy(), g_fn, pred_policy)

    cfg = {**cfg, "device": device}
    if algo == "dqn":
        ag = dqn.DQNAgent({**dqn.DEFAULTS, **cfg})
        sd = torch.load(d / "model.pt", map_location=ag.dev)
        ag.q.load_state_dict(sd["q"])
        ag.q_t.load_state_dict(sd["q"])

        def pred_policy(boards, legal):
            q = ag.q_raw(boards).cpu().numpy()
            q = np.where(legal, q, -np.inf)
            a = q.argmax(1)
            return a, q[np.arange(len(a)), a]

        return Loaded("dqn", ag, cfg["gamma"], ag.policy(), ag.g_fn, pred_policy)
    if algo == "afterstate":
        ag = afterstate_net.AfterstateAgent({**afterstate_net.DEFAULTS, **cfg})
        sd = torch.load(d / "model.pt", map_location=ag.dev, weights_only=False)
        ag.load_state(sd)

        def pred_policy(boards, legal):
            vals, _ = ag.move_values(boards)
            vals = vals.cpu().numpy()
            a = vals.argmax(1)
            return a, vals[np.arange(len(a)), a]

        return Loaded("afterstate", ag, 1.0, ag.policy(), ag.g_fn, pred_policy)
    if algo in ("ppo", "ppo_gpu"):  # ppo_gpu saves the same network and config format
        ag = ppo.PPOAgent({**ppo.DEFAULTS, **cfg})
        sd = torch.load(d / "model.pt", map_location=ag.dev)
        ag.net.load_state_dict(sd["net"])

        def pred_policy(boards, legal):
            a = ag.policy()(boards, legal)
            return a, ag.v_raw(boards).cpu().numpy()

        return Loaded("ppo", ag, cfg["gamma"], ag.policy(), ag.g_fn, pred_policy)
    raise ValueError(algo)
