"""Board encodings for neural networks and value rescaling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .env import bitboard as bb
from .env import symmetry as sym

N_CH = 16  # one-hot over exponents 0..15 (empty, 2, ..., 32768), as in Guei (2022) Fig. 21


def exponents(boards: np.ndarray) -> np.ndarray:
    return bb.exponents_batch(np.ascontiguousarray(boards, dtype=np.uint64))


def one_hot(boards: np.ndarray, device: torch.device) -> torch.Tensor:
    """boards[N] (uint64) -> float tensor (N, 16, 4, 4) on device."""
    e = torch.from_numpy(exponents(boards).astype(np.int64)).to(device)
    x = F.one_hot(e, N_CH).to(torch.float32)  # (N, 16 cells, 16 ch)
    return x.permute(0, 2, 1).reshape(-1, N_CH, 4, 4)


# ---------------------------------------------------------------- alternative encodings
# Every encoding is a stack of per-cell planes (N, C, 4, 4) that is D4-equivariant: encoding a
# transformed board equals transforming the planes of the encoded board (tests/test_encode.py),
# so board-level augmentation and plane-level symmetrisation are interchangeable.
#
#   onehot : 16 planes, plane k = [exponent == k]  (k = 0 is the empty mask)       (baseline)
#   log2   : 1 plane, exponent / 15                                   (ordinal scalar)
#   binary : 4 planes, the bits of the exponent                        (compact code)
#   rank   : 15 planes, plane d = [non-empty and max_exp - exponent == d], an empty plane, and a
#            broadcast plane max_exp / 15. Tile patterns are expressed relative to the largest
#            tile, so a 4096-board shares features with the 2048-board it grew from (late-game
#            states are rare); the broadcast plane keeps the absolute scale for the value.
#   onehot_aux : onehot + 3 engineered planes: cell has an equal orthogonal neighbour
#            (mergeable), cell holds the max tile, and broadcast #empty / 16.
#   onehot_merge / onehot_ismax / onehot_nempty : onehot + only one of those planes (ablation).
_AUX = {"onehot_aux": ("merge", "ismax", "nempty"), "onehot_merge": ("merge",),
        "onehot_ismax": ("ismax",), "onehot_nempty": ("nempty",)}
ENCODINGS = {"onehot": 16, "log2": 1, "binary": 4, "rank": 17,
             **{k: 16 + len(v) for k, v in _AUX.items()}}


def n_channels(encoding: str) -> int:
    return ENCODINGS[encoding]


def _exps_t(boards: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(exponents(boards).astype(np.int64)).to(device)  # (N, 16)


def _mergeable(e: torch.Tensor) -> torch.Tensor:
    """e (N, 16) exponents -> (N, 16) float: cell has an equal, non-empty orthogonal neighbour."""
    g = e.view(-1, 4, 4)
    m = torch.zeros_like(g, dtype=torch.bool)
    h = (g[:, :, :-1] == g[:, :, 1:]) & (g[:, :, :-1] > 0)
    v = (g[:, :-1, :] == g[:, 1:, :]) & (g[:, :-1, :] > 0)
    m[:, :, :-1] |= h
    m[:, :, 1:] |= h
    m[:, :-1, :] |= v
    m[:, 1:, :] |= v
    return m.view(-1, 16).to(torch.float32)


def encode(boards: np.ndarray, device: torch.device, encoding: str = "onehot") -> torch.Tensor:
    """boards[N] (uint64) -> float tensor (N, C, 4, 4) for the chosen encoding."""
    if encoding == "onehot":
        return one_hot(boards, device)
    e = _exps_t(boards, device)  # (N, 16)
    N = e.shape[0]
    if encoding == "log2":
        return (e.to(torch.float32) / 15.0).view(N, 1, 4, 4)
    if encoding == "binary":
        bits = torch.stack([((e >> k) & 1) for k in range(4)], 1).to(torch.float32)  # (N, 4, 16)
        return bits.view(N, 4, 4, 4)
    if encoding == "rank":
        mx = e.max(1, keepdim=True).values  # (N, 1)
        empty = e == 0
        d = (mx - e).clamp(0, 14)
        rel = F.one_hot(d, 15).to(torch.float32) * (~empty).unsqueeze(-1)  # (N, 16, 15)
        planes = torch.cat([rel, empty.unsqueeze(-1).to(torch.float32),
                            (mx.to(torch.float32) / 15.0).expand(N, 16).unsqueeze(-1)], 2)  # (N, 16, 17)
        return planes.permute(0, 2, 1).reshape(N, 17, 4, 4)
    if encoding in _AUX:
        oh = F.one_hot(e, N_CH).to(torch.float32)  # (N, 16, 16)
        planes = []
        for kind in _AUX[encoding]:
            if kind == "merge":
                planes.append(_mergeable(e))
            elif kind == "ismax":
                planes.append((e == e.max(1, keepdim=True).values).to(torch.float32))
            else:
                planes.append((e == 0).to(torch.float32).sum(1, keepdim=True).expand(N, 16) / 16.0)
        x = torch.cat([oh, torch.stack(planes, 2)], 2)
        return x.permute(0, 2, 1).reshape(N, x.shape[2], 4, 4)
    raise ValueError(f"unknown encoding {encoding!r}")


def all_symmetries(x: torch.Tensor) -> torch.Tensor:
    """(N, C, 4, 4) -> (8N, C, 4, 4): every D4 image of every encoded board, symmetry-major."""
    N = x.shape[0]
    syms = torch.arange(8, device=x.device).repeat_interleave(N)
    return augment(x.repeat(8, 1, 1, 1), syms)


_SRC_T = {}


def augment(x: torch.Tensor, syms: torch.Tensor) -> torch.Tensor:
    """Apply per-sample board symmetry to encoded boards x (N, C, 4, 4)."""
    dev = x.device
    if dev not in _SRC_T:
        _SRC_T[dev] = torch.from_numpy(sym.SRC).to(dev)
    src = _SRC_T[dev][syms]  # (N, 16)
    flat = x.reshape(x.shape[0], x.shape[1], 16)
    idx = src[:, None, :].expand(-1, x.shape[1], -1)
    return torch.gather(flat, 2, idx).reshape_as(x)


# ---------------------------------------------------------------- value rescaling
# h(x) = sign(x)(sqrt(|x|+1) - 1) + eps x   (Pohlen et al., 2018); invertible.
H_EPS = 1e-3


def h(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1.0) - 1.0) + H_EPS * x


def h_inv(y: torch.Tensor) -> torch.Tensor:
    eps = H_EPS
    return torch.sign(y) * (
        ((torch.sqrt(1.0 + 4.0 * eps * (torch.abs(y) + 1.0 + eps)) - 1.0) / (2.0 * eps)) ** 2 - 1.0
    )
