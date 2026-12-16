"""merge3: Threes-style sliding-merge game (mechanics-only research environment) and its learners.

engine     -- bitboard rules, chance step, deck/hint
ntuple3    -- hint-indexed n-tuple afterstate TD (sampled / chance-exact targets, TC)
baselines  -- random, greedy, heuristic 2-ply expectimax
train      -- training driver (scripts/train.py algo ``merge3_ntuple``)
"""
