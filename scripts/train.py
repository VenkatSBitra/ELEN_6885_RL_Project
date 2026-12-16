"""Train one agent from a YAML config.

Example:
    uv run python scripts/train.py --config configs/dqn.yaml --cet exact --seed 0
    uv run python scripts/train.py --config configs/dqn.yaml --set env_steps=300000 eval_every=100000
Outputs go to results/runs/<name>/<cet>/seed<seed>/ unless --out is given.
A ``p4`` config key (probability that a spawned tile is a 4; standard 0.1) selects the game
variant; it must be set before g2048 is imported (see g2048/__init__.py).
"""

import argparse
import importlib
import os
from pathlib import Path

import yaml

ALGOS = {
    "dqn": "g2048.agents.dqn",
    "afterstate": "g2048.agents.afterstate_net",
    "ppo": "g2048.agents.ppo",
    "ppo_gpu": "g2048.agents.ppo_gpu",  # same PPO, games and training loop on the GPU (env/torch_env.py)
    "ntuple": "g2048.agents.ntuple_train",
    # second game: Threes (mechanics-only research environment; see src/g2048/merge3)
    "merge3_ntuple": "g2048.merge3.train",       # Threes-style 1+2 merge sliding game, n-tuple afterstate TD
}


def parse_value(v: str):
    try:
        out = yaml.safe_load(v)
    except Exception:
        out = v
    if isinstance(out, str):  # YAML 1.1 reads "3e-05" as a string
        try:
            return float(out)
        except ValueError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cet", default=None, help="none | exact | k<K>")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.cet is not None:
        cfg["cet"] = args.cet
    if args.seed is not None:
        cfg["seed"] = args.seed
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = parse_value(v)
    cfg.setdefault("cet", "none")
    cfg.setdefault("seed", 0)
    name = cfg.get("name", Path(args.config).stem)
    cfg["name"] = name
    out = args.out or f"results/runs/{name}/{cfg['cet']}/seed{cfg['seed']}"
    if "p4" in cfg:
        os.environ["G2048_P4"] = str(float(cfg["p4"]))
    if "spawn" in cfg:
        os.environ["G2048_SPAWN"] = str(cfg["spawn"])
    from g2048.env import bitboard as bb

    assert abs(bb.P_FOUR - float(cfg.get("p4", 0.1))) < 1e-12, (bb.P_FOUR, cfg.get("p4"))
    cfg["p4"] = bb.P_FOUR
    assert bb.SPAWN_MODE == cfg.get("spawn", "random"), (bb.SPAWN_MODE, cfg.get("spawn"))
    cfg["spawn"] = bb.SPAWN_MODE
    mod = importlib.import_module(ALGOS[cfg["algo"]])
    mod.train(cfg, out)


if __name__ == "__main__":
    main()
