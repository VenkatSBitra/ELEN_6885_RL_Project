"""Scale-tied relative n-tuple tables and the deterministic-spawn (G2048_SPAWN=hash) variant."""

import subprocess
import sys

import numpy as np
import pytest

from g2048.agents import ntuple as NT
from g2048.env import bitboard as bb


def _shift(b):
    out = np.uint64(0)
    for i in range(16):
        e = (int(b) >> (4 * i)) & 0xF
        if e:
            out |= np.uint64(e + 1) << np.uint64(4 * i)
    return out


def _boards(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ex = rng.integers(0, 12, size=16) * (rng.random(16) < 0.7)
        b = np.uint64(0)
        for i, e in enumerate(ex):
            b |= np.uint64(int(e)) << np.uint64(4 * i)
        out.append(b)
    return out


def test_rel_board_shift_invariant():
    for b in _boards(500):
        if bb.max_exponent(b) == 0:
            continue
        assert np.uint64(NT.rel_board(b)) == np.uint64(NT.rel_board(_shift(b)))


@pytest.mark.parametrize("rel", ["plain", "scaled"])
def test_rel_update_is_nlms(rel):
    base = NT.NTupleNet(rel="none")
    net = NT.NTupleNet(rel=rel)
    for b in _boards(50, seed=1):
        if bb.max_exponent(b) == 0:
            continue
        NT.update(base.w, base.iso, b, 1.0)
        k_abs = NT.value(base.w, base.iso, b)
        NT.update(base.w, base.iso, b, -1.0)
        rb = np.uint64(NT.rel_board(b))
        NT.update(base.w, base.iso, rb, 1.0)
        k_rel = NT.value(base.w, base.iso, rb)
        NT.update(base.w, base.iso, rb, -1.0)
        f = NT.rel_scale(net.w, net.iso, b)
        c = 1.0 / (1.0 + f * f)
        NT.update(net.w, net.iso, b, 1.0)
        assert NT.value(net.w, net.iso, b) == pytest.approx(c * k_abs + f * f * c * k_rel, rel=1e-4, abs=1e-5)
        NT.update(net.w, net.iso, b, -1.0)


@pytest.mark.parametrize("rel,tc", [("plain", False), ("scaled", False), ("plain", True)])
def test_rel_training_and_roundtrip(tmp_path, rel, tc):
    bb.seed_numba(3)
    net = NT.NTupleNet(rel=rel, tc=tc)
    out = net.train(200, 0.2 if not tc else 1.0, 0)
    assert np.isfinite(net.w).all() and np.abs(net.w[4:8]).sum() > 0  # relative tables learn
    net.save(tmp_path / "w.npz")
    net2 = NT.NTupleNet.load(tmp_path / "w.npz")
    assert net2.rel == rel
    b = bb.initial_board()
    assert NT.value(net.w, net.iso, b) == NT.value(net2.w, net2.iso, b)


def test_rel_none_unchanged():
    net = NT.NTupleNet()
    assert net.w.shape[0] == 4


DET = r"""
import numpy as np
from g2048.env import bitboard as bb
from g2048.agents import ntuple as NT
from g2048.agents import baselines as B
from g2048.search.expectimax import ntuple_expectimax_policy
assert bb.DET_CELL and bb.SPAWN_MODE == "hash"
bb.seed_numba(0)
starts = {int(bb.initial_board()) for _ in range(50)}
assert len(starts) > 10                              # random initial boards
net = NT.NTupleNet(); net.train(50, 0.2, 2)
s = np.uint64(bb.initial_board())
for _ in range(30):
    a = NT.best_action(net.w, net.iso, s)
    if a < 0: break
    o, _ = bb.move(s, a); o = np.uint64(o)
    cells = {(int(bb.spawn(o)) ^ int(o)).bit_length() // 4 for _ in range(20)}
    assert len(cells) == 1                              # the spawn cell is a function of the afterstate
    ch = np.zeros(30, dtype=np.uint64); pr = np.zeros(30)
    n = bb.chance_children(o, ch, pr)
    assert n == 2 and abs(pr[:n].sum() - 1) < 1e-12 and ch[0] != ch[1]
    exact = bb.P_TWO * NT.g_value(net.w, net.iso, ch[0]) + bb.P_FOUR * NT.g_value(net.w, net.iso, ch[1])
    assert abs(NT.cet_target(net.w, net.iso, o, 15) - exact) < 1e-6 * (1 + abs(exact))
    assert abs(NT.cet_target(net.w, net.iso, o, 2) - exact) < 1e-6 * (1 + abs(exact))
    s = np.uint64(bb.spawn(o))
boards = np.array([bb.initial_board() for _ in range(4)], dtype=np.uint64)
ntuple_expectimax_policy(net, ply=2)(boards, bb.legal_mask_batch(boards))
B.expectimax_policy(1)(boards, bb.legal_mask_batch(boards))
print("ok")
"""


@pytest.mark.parametrize("p4", ["0", "0.1"])
def test_deterministic_spawn_mode(p4):
    import os
    env = dict(os.environ, G2048_SPAWN="hash", G2048_P4=p4)
    r = subprocess.run([sys.executable, "-c", DET], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


# ------------------------------------------------------------------ global features (age, pairs)
def _played_boards(n=200, seed=5):
    bb.seed_numba(seed)
    net = NT.NTupleNet()
    aft, _ = NT.collect_transitions(net.w, net.iso, n)
    return [np.uint64(a) for a in aft]


@pytest.mark.parametrize("kw", [dict(age=True), dict(pairs=True), dict(age=True, pairs=True),
                                dict(rel="plain", age=True, pairs=True), dict(rel="scaled", pairs=True)])
def test_global_update_moves_value_by_delta(kw):
    net = NT.NTupleNet(**kw)
    errs = []
    for b in _played_boards():
        v0 = NT.value(net.w, net.iso, b)
        NT.update(net.w, net.iso, b, 100.0)
        errs.append(abs(NT.value(net.w, net.iso, b) - v0 - 100.0) / 100.0)
        NT.update(net.w, net.iso, b, -100.0)
    assert np.median(errs) < 0.02  # exact up to repeated tuple indices


def test_global_features_are_symmetric_and_shared_by_age():
    from g2048.env import symmetry as sym
    net = NT.NTupleNet(age=True, pairs=True)
    boards = _played_boards(100)
    for b in boards[:50]:
        NT.update(net.w, net.iso, b, 37.0)
    g = net.w[-1]
    for b in boards[50:]:
        v = NT.global_value(g, net.iso, b)
        for s in range(8):
            bs = np.uint64(sym.transform_board(np.uint64(b), sym.DEST[s]))
            assert NT.global_value(g, net.iso, bs) == pytest.approx(v, rel=1e-5, abs=1e-6)
    # same tile sum -> same age-baseline contribution
    a = np.uint64(0x21)            # tiles 2 and 4 (sum 6)
    c = np.uint64(0x1000000000002)  # tiles 4 and 2 elsewhere (sum 6)
    na = NT.NTupleNet(age=True)
    NT.update(na.w, na.iso, a, 10.0)
    assert NT.global_value(na.w[-1], na.iso, a) == pytest.approx(NT.global_value(na.w[-1], na.iso, c))


@pytest.mark.parametrize("kw", [dict(age=True, pairs=True, tc=True), dict(rel="plain", age=True, pairs=True)])
def test_global_training_and_roundtrip(tmp_path, kw):
    bb.seed_numba(4)
    net = NT.NTupleNet(**kw)
    net.train(200, 1.0 if kw.get("tc") else 0.2, 2)
    assert np.isfinite(net.w).all() and np.abs(net.w[-1, 1:]).sum() > 0
    net.save(tmp_path / "w.npz")
    net2 = NT.NTupleNet.load(tmp_path / "w.npz")
    assert (net2.rel, net2.age, net2.pairs) == (kw.get("rel", "none"), True, True)
    b = bb.initial_board()
    assert NT.value(net.w, net.iso, b) == NT.value(net2.w, net2.iso, b)


# ------------------------------------------------------------------ two-stage weights, search in the loop
def test_two_stage_selects_block_and_promotes(tmp_path):
    net = NT.NTupleNet(stages=11)
    ref = NT.NTupleNet()                                  # single-stage reference (same repeated-index gain)
    P = 4
    lo = np.uint64(0x21)                                  # max tile 4
    hi = np.uint64((11 << 4) | 1)                         # max tile 2048
    NT.update(net.w, net.iso, lo, 50.0)
    NT.update(ref.w, ref.iso, lo, 50.0)
    v_lo = NT.value(ref.w, ref.iso, lo)
    assert NT.value(net.w, net.iso, lo) == pytest.approx(v_lo, rel=1e-5)
    assert np.abs(net.w[P:2 * P]).sum() == 0 and net.w[-1, 2] == 0  # stage 2 untouched, not promoted
    v_hi_before = NT.value(net.w, net.iso, hi)               # stage 2 still zero
    assert v_hi_before == 0.0
    NT.update(net.w, net.iso, hi, 10.0)                   # first stage-2 update promotes stage 1
    assert net.w[-1, 2] == 1.0
    assert NT.value(net.w, net.iso, lo) == pytest.approx(v_lo, rel=1e-5)  # stage 1 unchanged
    net.save(tmp_path / "w.npz")
    net2 = NT.NTupleNet.load(tmp_path / "w.npz")
    assert net2.stages == 11 and net2.rel == "none"
    assert NT.value(net2.w, net2.iso, hi) == NT.value(net.w, net.iso, hi)


def test_two_stage_training_runs():
    bb.seed_numba(8)
    net = NT.NTupleNet(stages=8, pairs=True, tc=True)   # low threshold so stage 2 is reached quickly
    net.train(300, 1.0, 2)
    assert net.w[-1, 2] == 1.0 and np.isfinite(net.w).all()


def test_search_in_the_loop_matches_expectimax():
    from g2048.search.expectimax import _ntuple_search_batch
    bb.seed_numba(9)
    net = NT.NTupleNet()
    net.train(300, 0.2, 0)
    boards = np.array([b for b in _played_boards(64, seed=3)], dtype=np.uint64)
    boards = np.array([np.uint64(bb.spawn(b)) for b in boards], dtype=np.uint64)
    ours = np.array([NT.best_action_2ply(net.w, net.iso, b) for b in boards])
    ref = _ntuple_search_batch(net.w, net.iso, boards, 1)
    live = ours >= 0
    assert (ours[live] == ref[live]).mean() > 0.98      # equal up to float ties
    out = net.train(50, 0.2, 0, search_below=11)
    assert np.isfinite(net.w).all() and out[2].mean() > 50


def test_density_gated_search_in_the_loop():
    """search_empty=16 (every board qualifies) must reproduce search_below=16 exactly; -1 must equal off."""
    def run(**kw):
        bb.seed_numba(10)
        net = NT.NTupleNet()
        net.train(40, 0.2, 0, **kw)
        return net.w.copy()
    np.testing.assert_array_equal(run(search_empty=16), run(search_below=16))
    np.testing.assert_array_equal(run(search_empty=-1), run())
    assert not np.array_equal(run(search_empty=3), run())


def test_on_policy_targets():
    """on_policy bootstraps from the afterstate actually played: without search it stays close to the greedy
    target (same trajectory family), with search it changes the update; trainer rejects it with CET."""
    from g2048.agents import ntuple_train
    def run(**kw):
        bb.seed_numba(11)
        net = NT.NTupleNet(tc=True)
        out = net.train(60, 1.0, 0, **kw)
        return net, out
    a, oa = run(on_policy=True)
    b, ob = run()
    assert np.isfinite(a.w).all()
    assert abs(oa[0].mean() / ob[0].mean() - 1) < 0.5          # same learner up to fresh-value ties
    c, _ = run(search_empty=3, on_policy=True)
    d, _ = run(search_empty=3)
    assert np.isfinite(c.w).all() and not np.array_equal(c.w, d.w)
    with pytest.raises(ValueError):
        ntuple_train.train({"cet": "k2", "on_policy": True, "episodes": 1}, "/tmp/should_not_exist_g2048")
