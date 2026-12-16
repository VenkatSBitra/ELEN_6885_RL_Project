"""Shared neural network architectures for the deep learners.

Torso: the widely used 2048 CNN with parallel 1x2 / 2x1 convolutions applied twice (so the
receptive field covers row/column neighbours, where merges happen), concatenating all feature
maps, followed by a 256-unit MLP layer. Input: one-hot (N, 16, 4, 4).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encode import N_CH


class Torso(nn.Module):
    def __init__(self, filters: int = 128, hidden: int = 256, in_ch: int = N_CH):
        super().__init__()
        f = filters
        self.c1a = nn.Conv2d(in_ch, f, (1, 2))
        self.c1b = nn.Conv2d(in_ch, f, (2, 1))
        self.c2aa = nn.Conv2d(f, f, (1, 2))
        self.c2ab = nn.Conv2d(f, f, (2, 1))
        self.c2ba = nn.Conv2d(f, f, (1, 2))
        self.c2bb = nn.Conv2d(f, f, (2, 1))
        self.out_dim = hidden
        self.fc = nn.Linear(58 * f, hidden)

    def forward(self, x):
        a = F.relu(self.c1a(x))
        b = F.relu(self.c1b(x))
        feats = [
            a.flatten(1),
            b.flatten(1),
            F.relu(self.c2aa(a)).flatten(1),
            F.relu(self.c2ab(a)).flatten(1),
            F.relu(self.c2ba(b)).flatten(1),
            F.relu(self.c2bb(b)).flatten(1),
        ]
        return F.relu(self.fc(torch.cat(feats, 1)))


class MLPTorso(nn.Module):
    """Plain MLP on the flattened encoding (no spatial prior)."""

    def __init__(self, hidden: int = 256, in_ch: int = N_CH, width: int = 1024):
        super().__init__()
        self.out_dim = hidden
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * in_ch, width), nn.ReLU(),
            nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, hidden), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class TransformerTorso(nn.Module):
    """Transformer over the 16 cell tokens with learned (row, column) position embeddings.

    Attention can relate any two cells in one layer (e.g. the max tile and its chain), unlike the
    local 1x2 / 2x1 convolutions; positions are kept by flattening the token outputs.
    """

    def __init__(self, hidden: int = 256, in_ch: int = N_CH, d: int = 128, layers: int = 2, heads: int = 4):
        super().__init__()
        self.out_dim = hidden
        self.inp = nn.Linear(in_ch, d)
        self.row = nn.Parameter(torch.randn(4, 1, d) * 0.02)
        self.col = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(16 * d, hidden)

    def forward(self, x):
        N, C = x.shape[:2]
        tok = self.inp(x.reshape(N, C, 16).transpose(1, 2))  # (N, 16, d)
        tok = tok + (self.row + self.col).reshape(1, 16, -1)
        z = self.norm(self.enc(tok))
        return F.relu(self.fc(z.flatten(1)))


def make_torso(arch: str = "cnn", filters: int = 128, hidden: int = 256, in_ch: int = N_CH, **kw):
    if arch == "cnn":
        return Torso(filters, hidden, in_ch)
    if arch == "mlp":
        return MLPTorso(hidden, in_ch, kw.get("mlp_width", 1024))
    if arch == "transformer":
        return TransformerTorso(hidden, in_ch, kw.get("tf_dim", 128), kw.get("tf_layers", 2), kw.get("tf_heads", 4))
    raise ValueError(f"unknown arch {arch!r}")


def torso_kwargs(cfg: dict) -> dict:
    """The body settings stored in a learner config (``arch`` itself is passed separately)."""
    return dict(tf_dim=cfg.get("tf_dim", 128), tf_layers=cfg.get("tf_layers", 2), tf_heads=cfg.get("tf_heads", 4),
                mlp_width=cfg.get("mlp_width", 1024))


def warmup_scheduler(opt: torch.optim.Optimizer, steps: int):
    """Linear learning-rate warm-up over the first ``steps`` optimizer steps (None when steps <= 0).

    Call ``.step()`` after every ``opt.step()``. The rate starts at lr/steps and reaches lr after ``steps`` steps.
    """
    if steps <= 0:
        return None
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / steps))


class QNet(nn.Module):
    """Q(s, .) with optional dueling head. ``arch``: cnn (default) | mlp | transformer."""

    def __init__(self, filters=128, hidden=256, dueling=False, arch="cnn", **kw):
        super().__init__()
        self.torso = make_torso(arch, filters, hidden, **kw)
        self.dueling = dueling
        if dueling:
            self.v = nn.Linear(hidden, 1)
            self.a = nn.Linear(hidden, 4)
        else:
            self.q = nn.Linear(hidden, 4)

    def forward(self, x):
        z = self.torso(x)
        if self.dueling:
            a = self.a(z)
            return self.v(z) + a - a.mean(1, keepdim=True)
        return self.q(z)


class VNet(nn.Module):
    """Scalar value head (afterstate value or state value). ``arch``: cnn (default) | mlp | transformer."""

    def __init__(self, filters=128, hidden=256, in_ch=N_CH, arch="cnn", **kw):
        super().__init__()
        self.torso = make_torso(arch, filters, hidden, in_ch, **kw)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.v(self.torso(x)).squeeze(-1)


class ActorCritic(nn.Module):
    """Shared body with policy and value heads. ``arch``: cnn (default) | mlp | transformer."""

    def __init__(self, filters=128, hidden=256, arch="cnn", **kw):
        super().__init__()
        self.torso = make_torso(arch, filters, hidden, **kw)
        self.pi = nn.Linear(hidden, 4)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.torso(x)
        return self.pi(z), self.v(z).squeeze(-1)


def masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal, -1e9)


def pick_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(pref)
