"""2048 on the GPU: a batch of games held as one tensor, so deep RL can play thousands of games at once
without copying boards between the CPU and the GPU at every move.

Same rules as ``env/bitboard.py`` (the CPU engine used everywhere else):
  * moves and rewards come from the CPU engine's own row tables (ROW_LEFT / ROW_RIGHT, REW_LEFT / REW_RIGHT),
  * a new tile is a 2 (p = 1 - P_FOUR) or a 4 (p = P_FOUR) on a uniformly random empty cell,
  * tiles are capped at exponent 15 (two 32768 tiles do not merge), a game ends when no move changes the board.
tests/test_torch_env.py checks moves, rewards and legal moves against the CPU engine on many boards, and the
spawn and random-play statistics.

Board: int8 tensor (N, 16). Cell i = 4 r + c holds the tile exponent (0 = empty), as nibble i of a bitboard.
Actions: 0 = up, 1 = right, 2 = down, 3 = left (as in the CPU engine).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import bitboard as bb

N_CH = 16


def _decode_rows(table: np.ndarray) -> np.ndarray:
    """Packed rows (uint64, cell c at nibble c) -> exponents (65536, 4) int8."""
    t = table.astype(np.int64)
    return np.stack([(t >> (4 * c)) & 0xF for c in range(4)], axis=1).astype(np.int8)


def to_uint64(boards: torch.Tensor) -> np.ndarray:
    """(N, 16) exponent tensor -> CPU-engine bitboards (uint64)."""
    e = boards.detach().to("cpu").numpy().astype(np.uint64)
    return np.bitwise_or.reduce(e << (np.uint64(4) * np.arange(16, dtype=np.uint64)), axis=1)


def from_uint64(boards: np.ndarray, device) -> torch.Tensor:
    """CPU-engine bitboards (uint64) -> (N, 16) int8 exponent tensor on device."""
    b = np.asarray(boards, dtype=np.uint64)
    e = (b[:, None] >> (np.uint64(4) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(15)
    return torch.from_numpy(e.astype(np.int8)).to(device)


def one_hot(boards: torch.Tensor) -> torch.Tensor:
    """(N, 16) exponents -> (N, 16, 4, 4) float planes, identical to g2048.encode.one_hot."""
    x = F.one_hot(boards.long(), N_CH).to(torch.float32)  # (N, 16 cells, 16 channels)
    return x.permute(0, 2, 1).reshape(-1, N_CH, 4, 4)


class TorchEnv:
    """N games of 2048 on one device, with automatic reset of finished games."""

    def __init__(self, n: int, device, seed: int = 0, p_four: float | None = None):
        self.n, self.dev = int(n), torch.device(device)
        self.p_four = bb.P_FOUR if p_four is None else float(p_four)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.row_left = torch.from_numpy(_decode_rows(bb.ROW_LEFT)).to(self.dev)
        self.row_right = torch.from_numpy(_decode_rows(bb.ROW_RIGHT)).to(self.dev)
        self.rew_left = torch.from_numpy(bb.REW_LEFT.astype(np.float32)).to(self.dev)
        self.rew_right = torch.from_numpy(bb.REW_RIGHT.astype(np.float32)).to(self.dev)
        self.pow16 = torch.tensor([1, 16, 256, 4096], device=self.dev, dtype=torch.int64)
        self.ar = torch.arange(self.n, device=self.dev)
        self.boards = self.initial(self.n)
        self.scores = torch.zeros(self.n, device=self.dev, dtype=torch.int64)
        self.lengths = torch.zeros(self.n, device=self.dev, dtype=torch.int64)
        self.afters, self.rewards, self.legal = self.all_moves(self.boards)

    # ------------------------------------------------------------------ rules
    def all_moves(self, boards: torch.Tensor):
        """afterstates (N, 4, 16) int8, rewards (N, 4) float32 and legal (N, 4) bool for every action."""
        g = boards.long().view(-1, 4, 4)
        rows = (g * self.pow16).sum(-1)  # (N, 4): row r, cell c at nibble c
        cols = (g.transpose(1, 2) * self.pow16).sum(-1)  # (N, 4): column c, cell r at nibble r
        up = self.row_left[cols].transpose(1, 2)
        right = self.row_right[rows]
        down = self.row_right[cols].transpose(1, 2)
        left = self.row_left[rows]
        afters = torch.stack([up, right, down, left], 1).reshape(-1, 4, 16)
        rewards = torch.stack([self.rew_left[cols].sum(1), self.rew_right[rows].sum(1),
                               self.rew_right[cols].sum(1), self.rew_left[rows].sum(1)], 1)
        legal = (afters != boards[:, None, :]).any(-1)
        return afters, rewards, legal

    def terminal(self, boards: torch.Tensor) -> torch.Tensor:
        """No empty cell and no neighboring pair that can merge (exponent 15 does not merge)."""
        g = boards.view(-1, 4, 4)
        empty = (g == 0).flatten(1).any(1)
        h = (g[:, :, :-1] == g[:, :, 1:]) & (g[:, :, :-1] != 15)
        v = (g[:, :-1, :] == g[:, 1:, :]) & (g[:, :-1, :] != 15)
        return ~(empty | h.flatten(1).any(1) | v.flatten(1).any(1))

    def spawn(self, boards: torch.Tensor) -> torch.Tensor:
        """Put a 2 or a 4 on a uniformly random empty cell (boards passed here always have one)."""
        u = torch.rand(boards.shape, device=self.dev, generator=self.gen)
        u = torch.where(boards == 0, u, torch.full_like(u, -1.0))
        cell = u.argmax(1)
        four = torch.rand(boards.shape[0], device=self.dev, generator=self.gen) < self.p_four
        out = boards.clone()
        out[torch.arange(boards.shape[0], device=self.dev), cell] = (1 + four.to(torch.int8))
        return out

    def initial(self, n: int) -> torch.Tensor:
        return self.spawn(self.spawn(torch.zeros((n, 16), device=self.dev, dtype=torch.int8)))

    # ------------------------------------------------------------------ stepping
    def step(self, actions: torch.Tensor) -> dict:
        """Play one move in every game (actions must be legal). Finished games restart at once.

        Returns the afterstate, reward, true successor (before any reset), done flag and, for finished
        games, score / max exponent / length (masked by done)."""
        after = self.afters[self.ar, actions]
        reward = self.rewards[self.ar, actions]
        nxt = self.spawn(after)
        self.scores += reward.to(torch.int64)
        self.lengths += 1
        done = self.terminal(nxt)
        out = dict(after=after, reward=reward, next=nxt, done=done,
                   ep_score=self.scores.clone(), ep_maxexp=nxt.max(1).values, ep_len=self.lengths.clone())
        fresh = self.initial(self.n)
        self.boards = torch.where(done[:, None], fresh, nxt)
        self.scores = torch.where(done, torch.zeros_like(self.scores), self.scores)
        self.lengths = torch.where(done, torch.zeros_like(self.lengths), self.lengths)
        self.afters, self.rewards, self.legal = self.all_moves(self.boards)
        return out
