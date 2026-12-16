"""Network body choice (CNN / transformer) for DQN, DDQN+ and PPO, and the learning-rate warm-up."""

import json

import numpy as np
import pytest
import torch
import yaml

from g2048.agents import dqn, ppo
from g2048.agents.nets import ActorCritic, QNet, Torso, TransformerTorso, warmup_scheduler
from g2048.encode import one_hot
from g2048.loaders import load_run

TINY_TF = dict(tf_dim=16, tf_layers=1, tf_heads=2)


def _boards(n=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2**63, n, dtype=np.uint64) & np.uint64(0x7777777777777777)


def test_default_body_is_the_original_cnn():
    """Old configs have no ``arch`` key: the default must build the same CNN (same state_dict keys)."""
    q, ac = QNet(8, 16, dueling=True), ActorCritic(8, 16)
    assert isinstance(q.torso, Torso) and isinstance(ac.torso, Torso)
    assert any(k.startswith("torso.c1a") for k in q.state_dict())


@pytest.mark.parametrize("dueling", [False, True])
def test_transformer_qnet_and_actor_critic_shapes(dueling):
    x = one_hot(_boards(), torch.device("cpu"))
    q = QNet(8, 16, dueling, "transformer", **TINY_TF)
    assert isinstance(q.torso, TransformerTorso)
    assert q(x).shape == (32, 4)
    ac = ActorCritic(8, 16, "transformer", **TINY_TF)
    logits, v = ac(x)
    assert logits.shape == (32, 4) and v.shape == (32,)


def test_warmup_is_linear_then_constant():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1e-3)
    assert warmup_scheduler(opt, 0) is None
    sched = warmup_scheduler(opt, 4)
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert np.allclose(lrs, [2.5e-4, 5e-4, 7.5e-4, 1e-3, 1e-3, 1e-3])


SMOKE = dict(env_steps=2048, eval_every=10**9, eval_games=4, final_games=4, device="cpu", seed=0,
             filters=8, hidden=16, arch="transformer", lr_warmup=10, **TINY_TF)


@pytest.mark.parametrize("algo", ["dqn", "ddqn_plus", "ppo"])
def test_transformer_training_smoke_and_reload(algo, tmp_path):
    """A tiny training run with the transformer body finishes, and load_run rebuilds the same network."""
    if algo == "ppo":
        cfg = {**ppo.DEFAULTS, **SMOKE, "n_envs": 16, "rollout": 16, "minibatches": 2, "epochs": 1}
        ppo.train(cfg, str(tmp_path))
    else:
        extra = dict(double=True, dueling=True, n_step=3) if algo == "ddqn_plus" else {}
        cfg = {**dqn.DEFAULTS, **SMOKE, "n_envs": 16, "batch": 32, "learning_starts": 256,
               "bias_probe_games": 0, "target_update": 20, **extra}
        dqn.train(cfg, str(tmp_path))
    assert json.loads((tmp_path / "final.json").read_text())["env_steps"] >= 2048
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["arch"] == "transformer"
    run = load_run(tmp_path, device="cpu")
    net = run.obj.q if algo != "ppo" else run.obj.net
    assert isinstance(net.torso, TransformerTorso)
    b = _boards(8, seed=1)
    legal = np.ones((8, 4), bool)
    a1 = run.policy(b, legal)
    a2 = run.policy(b, legal)
    assert np.array_equal(a1, a2)


@pytest.mark.parametrize("algo", ["dqn", "ppo"])
def test_wall_hours_stops_cleanly(algo, tmp_path):
    """A zero time cap ends the run at once, still with a final evaluation and a saved network."""
    base = ppo.DEFAULTS if algo == "ppo" else dqn.DEFAULTS
    cfg = {**base, **SMOKE, "arch": "cnn", "n_envs": 16, "wall_hours": 0.0, "bias_probe_games": 0}
    (ppo.train if algo == "ppo" else dqn.train)(cfg, str(tmp_path))
    assert json.loads((tmp_path / "final.json").read_text())["env_steps"] == 0
    assert (tmp_path / "model.pt").exists()
