#!/usr/bin/env bash
# Threes (merge3) 8x6 TC agents under test-time search, CET (exact) vs sampled (none), 5 seeds
# (Table 3, Appendix Table "search per seed", Threes headline).  Needs the trained runs of
# configs/grids/m3_8x6.yaml + m3_8x6_more.yaml in results/runs/m3/m3_tc_8x6/<cet>/seed<s>/.
cd "$(dirname "$0")/../.."
D=results/summary/merge3_headline_grid
for s in 0 1 2 3 4; do for c in exact none; do
  r=results/runs/m3/m3_tc_8x6/$c/seed$s
  NUMBA_NUM_THREADS=6 uv run python scripts/merge3_headline.py $r --games 1000 \
    --policies "greedy" "2-ply always" "2-ply always + 3-ply if empty<=3" --out $D/${c}_s${s}.csv
  NUMBA_NUM_THREADS=6 uv run python scripts/merge3_headline.py $r --games 300 \
    --policies "3-ply always + 4-ply if empty<=1" --out $D/${c}_s${s}_4ply.csv
  # headline policy (~40 min per run at 12 threads)
  NUMBA_NUM_THREADS=12 uv run python scripts/merge3_headline.py $r --games 300 \
    --policies "3-ply always + 4-ply if empty<=3" --out $D/${c}_s${s}_4ply3.csv
done; done
# report tables: merge3_search_tables.py is part of the report build, not of the code package
if [ -f scripts/merge3_search_tables.py ]; then uv run python scripts/merge3_search_tables.py; fi
