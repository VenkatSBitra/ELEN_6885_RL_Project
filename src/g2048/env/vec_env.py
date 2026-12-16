"""Batched 2048 environment over N independent games (numba core, numpy API)."""

from __future__ import annotations

import numpy as np
from numba import njit

from . import bitboard as bb


@njit(cache=True)
def _reset_all(boards):
    for i in range(boards.shape[0]):
        boards[i] = bb.initial_board()


@njit(cache=True)
def _step(boards, actions, scores, lengths, auto_reset):
    """Advance every game by one move. Mutates boards/scores/lengths in place.

    Returns afters, rewards, nexts (true successor, possibly terminal), dones,
    finished-episode score / max exponent / length (valid where dones).
    """
    N = boards.shape[0]
    afters = np.zeros(N, dtype=np.uint64)
    rewards = np.zeros(N, dtype=np.float32)
    nexts = np.zeros(N, dtype=np.uint64)
    dones = np.zeros(N, dtype=np.bool_)
    illegal = np.zeros(N, dtype=np.bool_)
    ep_score = np.zeros(N, dtype=np.float64)
    ep_maxexp = np.zeros(N, dtype=np.int64)
    ep_len = np.zeros(N, dtype=np.int64)
    for i in range(N):
        b = boards[i]
        after, r = bb.move(b, actions[i])
        if after == b:
            illegal[i] = True
        afters[i] = after
        rewards[i] = r
        nxt = bb.spawn(after) if after != b else b
        nexts[i] = nxt
        scores[i] += r
        lengths[i] += 1
        d = bb.is_terminal(nxt)
        dones[i] = d
        if d:
            ep_score[i] = scores[i]
            ep_maxexp[i] = bb.max_exponent(nxt)
            ep_len[i] = lengths[i]
            if auto_reset:
                boards[i] = bb.initial_board()
                scores[i] = 0.0
                lengths[i] = 0
            else:
                boards[i] = nxt
        else:
            boards[i] = nxt
    return afters, rewards, nexts, dones, illegal, ep_score, ep_maxexp, ep_len


class VecEnv:
    """N parallel 2048 games with automatic reset.

    ``step(actions)`` returns a dict with keys
      afters, rewards, nexts, dones, obs (boards after auto-reset), legal (mask for obs),
      and finished-episode stats ``ep_score``, ``ep_maxexp``, ``ep_len`` (only where ``dones``).
    """

    def __init__(self, n: int, seed: int, auto_reset: bool = True):
        self.n = n
        self.auto_reset = auto_reset
        bb.seed_numba(int(seed))
        self.boards = np.zeros(n, dtype=np.uint64)
        _reset_all(self.boards)
        self.scores = np.zeros(n, dtype=np.float64)
        self.lengths = np.zeros(n, dtype=np.int64)
        self.legal = bb.legal_mask_batch(self.boards)

    def obs(self):
        return self.boards.copy(), self.legal.copy()

    def step(self, actions: np.ndarray) -> dict:
        actions = np.asarray(actions, dtype=np.int64)
        afters, rewards, nexts, dones, illegal, ep_score, ep_maxexp, ep_len = _step(
            self.boards, actions, self.scores, self.lengths, self.auto_reset
        )
        if illegal.any():
            raise ValueError(f"illegal action taken in {int(illegal.sum())} games")
        self.legal = bb.legal_mask_batch(self.boards)
        return dict(
            afters=afters,
            rewards=rewards,
            nexts=nexts,
            dones=dones,
            obs=self.boards.copy(),
            legal=self.legal.copy(),
            ep_score=ep_score[dones],
            ep_maxexp=ep_maxexp[dones],
            ep_len=ep_len[dones],
        )
