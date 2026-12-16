# Comparing Reinforcement Learning Algorithms on 2048 and Testing the Findings on Threes

ELEN 6885 (Columbia, Fall 2026) final project. A comparative study of reinforcement-learning
algorithm families on 2048 (DQN, DDQN+, PPO, a deep afterstate CNN, $n$-tuple networks trained by TD, and expectimax
search on top of each), followed by a test of which findings transfer to Threes, a related game with different
rules. One small change is studied throughout: *Chance-Exact Targets* (CET) replace the single sampled next state in
every bootstrap target with the exact average over all possible new tiles.

All timings in the report refer to one desktop PC (Intel Core Ultra 9 285K with 24 cores, NVIDIA RTX 5080, PyTorch
with CUDA). The 2048 $n$-tuple engine is deterministic, so a rerun of a seed plays the same moves and reaches the
same score.

## Setup

```bash
uv sync          # Python 3.12; numpy, numba, torch, pandas, scipy, matplotlib
uv run pytest    # engines vs. slow reference implementations, CET unbiasedness, symmetries, masking
```

## Layout

| Path | Contents |
|---|---|
| `src/g2048/env/` | numba bitboard 2048 engine, batched environment, D4 symmetries |
| `src/g2048/merge3/` | Threes-style engine (one-step slides, 12-card deck, bonus tiles, hints) and its n-tuple learner |
| `src/g2048/targets.py` | CET core: chance-node enumeration; sampled, exact and K-cell targets |
| `src/g2048/agents/` | `dqn.py` (DQN, Double, Dueling, n-step), `ppo.py`, `afterstate_net.py`, `ntuple.py` + `ntuple_train.py` (TD, TC, CET), `baselines.py` |
| `src/g2048/search/` | expectimax for any learner, tiered by the number of empty cells |
| `configs/` | one YAML per learner; `configs/grids/*.yaml` define experiment grids (resumable) |
| `scripts/` | training, evaluation, search and diagnostic scripts (list below) |
| `scripts/repro/` | shell scripts for the multi-run search and imitation experiments |

Raw runs (`results/runs/`) and network weights are not included because of their size.

## Running experiments

```bash
# one run
uv run python scripts/train.py --config configs/ntuple.yaml --cet k2 --seed 0
# a grid: resumable, skips finished runs; results go to results/runs/<grid>/<name>/<cet>/seed<s>/
uv run python scripts/run_grid.py configs/grids/main_ntuple.yaml
```

`--cet` takes one of these values:
- `none`: sampled targets.
- `exact`: full CET.
- `k<K>`: K-cell CET; `k2` is exact for 2048's two tile values.
- `cvk2`: control-variate CET.

## Experiments

| Experiment | Grid or script |
|---|---|
| One-hour time bench | `configs/grids/timebench.yaml`; 2-ply search: `scripts/evaluate_search.py` |
| Fixed move budgets, DQN / DDQN+ / PPO / afterstate CNN | `configs/grids/main_deep.yaml` |
| Fixed move budgets, n-tuple constant and decayed step | `configs/grids/main_ntuple.yaml` |
| Fixed move budgets, n-tuple TC and 8×6 TC | `configs/grids/ext.yaml`, `ext3.yaml`, `ext3_seeds.yaml` |
| Three input planes (representation) | `configs/grids/representation.yaml` |
| Engine throughput | `scripts/benchmark_engine.py` on an idle machine |
| Search cost per move | `scripts/timing_search_cost.py` (one thread) |
| 2048 baselines | `scripts/eval_baselines.py --p4 <p> --out <file>.json` |
| Threes baselines | `scripts/merge3_baselines.py` |
| DAgger | `scripts/repro/dagger.sh` |
| 2-ply search | `scripts/evaluate_search.py`, `scripts/repro/search_2048.sh` |
| Step-size sweeps | `configs/grids/nt_sweep.yaml` (2048), `configs/grids/m3.yaml` (Threes) |
| CET × TC factorial | `scripts/tc_factorial.py` and `scripts/tc_factorial_m3.py --cell {ss,sc,cs,cc} --seed {0,1,2}` |
| Threes and search | `configs/grids/m3.yaml`, `m3_8x6.yaml`, `m3_8x6_more.yaml`; `scripts/repro/search_threes.sh` |
| Planners | `scripts/evaluate_planners.py` |
| Counting bound | `scripts/slack_test.py --policy 0` and `--policy 2` (2048); `scripts/merge3_slack.py <weights>` (Threes, see note) |
| Deep-algorithm analysis | `scripts/deep_limits.py`, `scripts/action_gap.py`, `scripts/distill.py`, `scripts/repro/dagger.sh` |
| Search on crowded boards | `scripts/density_search.py`, `scripts/selective_search.py`, `scripts/stage_search.py`, `scripts/mistake_propagation.py` (2048); `scripts/merge3_density.py` (Threes) |
| Two-seed precision test | `scripts/sibling_consistency.py --games 120 --max-tile 1024 --out <file>.csv` and `scripts/sibling_consistency.py` (all stages); n-tuple seeds 2–4 (decayed) and seed 2 (TC + CET) were retrained bit-identically with `configs/grids/nt_seeds_5080.yaml` |
| Transformer body | `configs/grids/tf_check.yaml`, `configs/grids/tf_seeds.yaml`, `configs/grids/tf_afterstate_probe.yaml` (RTX 5080) |
| PPO problem setup | `configs/grids/ppo_pitch.yaml`, `configs/grids/ppo_logr_more.yaml` (RTX 5080) |
| Longer deep training | `configs/grids/long_5080.yaml` (plan `configs/night/wsl_night1.yaml`), `ppo_logr_long` in `configs/grids/ppo_logr_more.yaml` (RTX 5080); 2-ply search: `scripts/evaluate_search.py <final run dirs> --plies 2 --games 300 --out <file>.csv` |

Threes slack runs:
- Without a weights argument, `scripts/merge3_slack.py` uses the default 4×6 weights.
- `--search-empty 6 --tag _s6` gives the searched 4×6 variant.
- For the 8×6 runs, the weights are `results/runs/m3/m3_tc_8x6/exact/seed0/weights.npz`:
  - `--tag _8x6_greedy` gives the greedy run;
  - `--search-empty 16 --k3 3 --tag _8x6_g3` gives 2-ply search plus 3-ply when 3 or fewer cells are empty.

### Run times

On the desktop:
- A 500k-game 4×6 n-tuple run takes about 0.6 h with a constant or decayed step size and 1.3 h with TC, on one core.
- An 8×6 TC run of 1M games takes about 7 h.
- Deep learners take 0.1–0.6 h per fixed-budget run on the GPU.
- The Threes headline policy (3-ply plus 4-ply when crowded) is the slowest evaluation. It took about 40 min per
  300 games at 12 threads on the laptop.

### Note for Apple GPUs (MPS)

With PyTorch MPS (torch 2.15), a single forward pass with more than 65,536 boards returns wrong values. All
code here splits large batches (≤16,384 boards). Keep that limit in any new analysis code.
