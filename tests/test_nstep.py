"""n-step accumulators for the afterstate and DQN learners."""

import numpy as np

from g2048.agents.afterstate_net import AfterNStep
from g2048.agents.dqn import NStep


def test_afterstate_nstep_emission_and_flush():
    acc = AfterNStep(1, 3)
    outs = []
    for t, (r, d) in enumerate([(1, False), (2, False), (3, False), (4, True)]):
        outs.append(acc.push(np.array([100 + t], np.uint64), np.array([r], np.float32),
                             np.array([200 + t], np.uint64), np.array([d])))
    assert outs[0] is None and outs[1] is None
    a, R, last, nxt = outs[2]
    # item t=0 collects r_1 + r_2 and bootstraps from as_2 / s_3
    assert a.tolist() == [100] and R.tolist() == [5.0] and last.tolist() == [102] and nxt.tolist() == [202]
    a, R, last, nxt = outs[3]
    # episode end flushes every pending item with the final afterstate and terminal successor
    assert a.tolist() == [101, 102, 103] and R.tolist() == [7.0, 4.0, 0.0]
    assert last.tolist() == [103] * 3 and nxt.tolist() == [203] * 3


def test_afterstate_one_step_is_plain_td():
    acc = AfterNStep(2, 1)
    out = acc.push(np.array([1, 2], np.uint64), np.array([8, 4], np.float32),
                   np.array([11, 12], np.uint64), np.array([False, True]))
    a, R, last, nxt = out
    assert a.tolist() == [1, 2] and R.tolist() == [0, 0] and last.tolist() == [1, 2] and nxt.tolist() == [11, 12]


def test_dqn_nstep_discounting_and_flush():
    acc = NStep(1, 2, 0.5)
    o1 = acc.push(np.array([10], np.uint64), np.array([0]), np.array([4.0]), np.array([20], np.uint64),
                  np.array([30], np.uint64), np.array([False]))
    assert o1 is None
    s, a, R, af, nx, g = acc.push(np.array([11], np.uint64), np.array([1]), np.array([8.0]),
                                  np.array([21], np.uint64), np.array([31], np.uint64), np.array([True]))
    # first item: 4 + 0.5*8, gamma^2 bootstrap; second item flushed with one reward
    assert s.tolist() == [10, 11] and R.tolist() == [8.0, 8.0] and g.tolist() == [0.25, 0.5]
    assert af.tolist() == [21, 21] and nx.tolist() == [31, 31]
