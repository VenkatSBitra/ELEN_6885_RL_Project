#!/usr/bin/env bash
# 2048 8x6 TC agents (1M games) under test-time search, CET (k2) vs sampled (none), 3 seeds, 300 games
# (Table 1 "with search", Table 3, Appendix Table "search per seed").  Needs configs/grids/ext3.yaml +
# ext3_seeds.yaml in results/runs/ext3/best_8x6_tc_1M/<cet>/seed<s>/.
cd "$(dirname "$0")/../.."
for s in 0 1 2; do for c in k2 none; do
  NUMBA_NUM_THREADS=10 uv run python scripts/density_search.py results/runs/ext3/best_8x6_tc_1M/$c/seed$s --games 300 \
    --configs "greedy" "2-ply always" "2-ply always + 3-ply if empty<=3" "3-ply always + 4-ply if empty<=1" \
    --out results/summary/search_grid_2048/${c}_s${s}.csv
done; done
# report tables: merge3_search_tables.py is part of the report build, not of the code package
if [ -f scripts/merge3_search_tables.py ]; then uv run python scripts/merge3_search_tables.py; fi
