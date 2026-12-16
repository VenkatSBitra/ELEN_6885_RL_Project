"""Encodings: shapes, D4-equivariance (augment(encode(b)) == encode(T b)), rank-relative planes,
and the D4-invariant (symmetrised) value."""

import numpy as np
import pytest
import torch

from g2048.encode import ENCODINGS, all_symmetries, augment, encode, one_hot
from g2048.env import bitboard as bb
from g2048.env import symmetry as sym

DEV = torch.device("cpu")


def _random_boards(n, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.integers(0, 13, size=(n, 16))
    e[rng.random((n, 16)) < 0.3] = 0
    b = np.zeros(n, dtype=np.uint64)
    for i in range(16):
        b |= e[:, i].astype(np.uint64) << np.uint64(4 * i)
    return b, e


@pytest.mark.parametrize("enc", list(ENCODINGS))
def test_shape(enc):
    b, _ = _random_boards(7)
    x = encode(b, DEV, enc)
    assert x.shape == (7, ENCODINGS[enc], 4, 4)
    assert x.dtype == torch.float32


def test_onehot_default_unchanged():
    b, _ = _random_boards(50)
    assert torch.equal(encode(b, DEV, "onehot"), one_hot(b, DEV))


@pytest.mark.parametrize("enc", list(ENCODINGS))
def test_equivariance(enc):
    b, _ = _random_boards(64, seed=1)
    x = encode(b, DEV, enc)
    for t in range(8):
        tb = sym.transform_boards(b, sym.DEST[t])
        lhs = augment(x, torch.full((len(b),), t, dtype=torch.long))
        assert torch.allclose(lhs, encode(tb, DEV, enc)), (enc, t)


def test_rank_planes():
    grid = [[0, 2, 4, 2048], [0, 0, 8, 1024], [0, 0, 0, 0], [0, 0, 0, 2]]
    b = np.array([bb.board_from_grid(grid)], dtype=np.uint64)
    x = encode(b, DEV, "rank")[0]  # (17, 4, 4); max exponent 11
    assert x[0, 0, 3] == 1  # 2048 -> d = 0
    assert x[1, 1, 3] == 1  # 1024 -> d = 1
    assert x[8, 1, 2] == 1  # 8 = 2^3 -> d = 8
    assert x[10, 0, 1] == 1 and x[10, 3, 3] == 1  # 2 -> d = 10
    assert x[:15, 0, 0].sum() == 0 and x[15, 0, 0] == 1  # empty cell: only the empty plane
    assert torch.allclose(x[16], torch.full((4, 4), 11 / 15))
    # shifting every tile up by one level leaves the relative planes unchanged
    up = [[0 if v == 0 else 2 * v for v in row] for row in grid]
    x2 = encode(np.array([bb.board_from_grid(up)], dtype=np.uint64), DEV, "rank")[0]
    assert torch.equal(x[:16], x2[:16]) and not torch.equal(x[16], x2[16])


def test_aux_planes():
    grid = [[2, 2, 0, 0], [4, 0, 0, 0], [4, 8, 0, 0], [0, 0, 0, 16]]
    b = np.array([bb.board_from_grid(grid)], dtype=np.uint64)
    x = encode(b, DEV, "onehot_aux")[0]
    merge, ismax, nempty = x[16], x[17], x[18]
    exp_merge = torch.zeros(4, 4)
    exp_merge[0, 0] = exp_merge[0, 1] = exp_merge[1, 0] = exp_merge[2, 0] = 1
    assert torch.equal(merge, exp_merge)
    assert ismax[3, 3] == 1 and ismax.sum() == 1
    assert torch.allclose(nempty, torch.full((4, 4), 10 / 16))


@pytest.mark.parametrize("arch", ["cnn", "mlp", "transformer"])
def test_symmetrised_value_is_invariant(arch):
    from g2048.agents.nets import VNet

    torch.manual_seed(0)
    net = VNet(8, 16, ENCODINGS["onehot"], arch, tf_dim=16, tf_layers=1, tf_heads=2, mlp_width=32).eval()
    b, _ = _random_boards(16, seed=2)
    x = encode(b, DEV, "onehot")
    v = net(all_symmetries(x)).view(8, -1).mean(0)
    for t in range(8):
        tb = sym.transform_boards(b, sym.DEST[t])
        vt = net(all_symmetries(encode(tb, DEV, "onehot"))).view(8, -1).mean(0)
        assert torch.allclose(v, vt, atol=1e-5)


def test_aux_ablation_planes_match_full_aux():
    b, _ = _random_boards(32, seed=3)
    full = encode(b, DEV, "onehot_aux")
    assert torch.equal(encode(b, DEV, "onehot_merge")[:, 16], full[:, 16])
    assert torch.equal(encode(b, DEV, "onehot_ismax")[:, 16], full[:, 17])
    assert torch.equal(encode(b, DEV, "onehot_nempty")[:, 16], full[:, 18])
    assert torch.equal(encode(b, DEV, "onehot_merge")[:, :16], one_hot(b, DEV))
