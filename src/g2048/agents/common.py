"""Shared training utilities: run logging, episode tracking, schedules, seeding."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..env import bitboard as bb
from ..eval import play_games, summarize


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    bb.seed_numba(seed)


class RunLogger:
    """Writes config.yaml, progress.jsonl (one row per log call) and final.json."""

    def __init__(self, out_dir: str | Path, config: dict, append: bool = False, wall_offset: float = 0.0):
        """append=True continues an existing progress.jsonl (a resumed run); wall_offset is the training
        time already spent before the resume, so the logged wall clock keeps counting from there."""
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self._f = open(self.dir / "progress.jsonl", "a" if append else "w")
        self.t0 = time.perf_counter() - float(wall_offset)

    def wall(self) -> float:
        return time.perf_counter() - self.t0

    def log(self, row: dict):
        row = {"wall": round(self.wall(), 2), **row}
        self._f.write(json.dumps(_jsonable(row)) + "\n")
        self._f.flush()

    def final(self, summary: dict):
        (self.dir / "final.json").write_text(json.dumps(_jsonable(summary), indent=2))
        self._f.close()


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        elif isinstance(v, dict):
            v = _jsonable(v)
        out[k] = v
    return out


class EpisodeTracker:
    def __init__(self):
        self.scores, self.maxexp, self.lengths = [], [], []
        self.total = 0

    def add(self, scores, maxexp, lengths):
        self.scores.extend(np.asarray(scores).tolist())
        self.maxexp.extend(np.asarray(maxexp).tolist())
        self.lengths.extend(np.asarray(lengths).tolist())
        self.total += len(scores)

    def flush(self) -> dict:
        if not self.scores:
            return {"episodes": self.total}
        s = np.array(self.scores)
        e = np.array(self.maxexp)
        out = {
            "episodes": self.total,
            "train_score": float(s.mean()),
            "train_score_max": float(s.max()),
            "train_reach_2048": float((e >= 11).mean()),
            "train_len": float(np.mean(self.lengths)),
            "train_n": len(s),
        }
        self.scores, self.maxexp, self.lengths = [], [], []
        return out


def linear_schedule(start: float, end: float, frac_end: float):
    def f(progress: float) -> float:
        if progress >= frac_end:
            return end
        return start + (end - start) * progress / max(frac_end, 1e-12)

    return f


def evaluate_policy(policy, n_games: int, seed: int, batch: int = 1000) -> dict:
    res = play_games(policy, n_games, seed=seed, batch=batch)
    s = summarize(res)
    return {f"eval_{k}": v for k, v in s.items()}, res
