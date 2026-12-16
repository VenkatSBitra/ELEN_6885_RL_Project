#!/usr/bin/env bash
# DAgger capacity study (Section "Deep learners", Appendix "Representation study"): CNN students imitating the
# 4x6 TC + CET n-tuple teacher (configs/grids/ext.yaml, run tc_a1.0/k2/seed0). Each run is capped at 6.5 h on
# the Apple GPU; the large student is continued twice from its own checkpoint (--init).
cd "$(dirname "$0")/../.."
T=results/runs/ext/tc_a1.0/k2/seed0
COMMON=(--teacher $T --encoding onehot_aux --n0 3000000 --rounds 14 --games 600 --keep 0.5 --cap 8000000
        --updates 30000 --batch 1024 --lr 0.0003 --pol-weight 1.0 --tau 0.005 --eval-games 300 --hours 6.5)
uv run python scripts/dagger.py "${COMMON[@]}" --tag dagger_mac_long --filters 64 --hidden 256 --seed 0
uv run python scripts/dagger.py "${COMMON[@]}" --tag dagger_mac_big --filters 128 --hidden 512 --seed 0
uv run python scripts/dagger.py "${COMMON[@]}" --tag dagger_mac_big2 --filters 128 --hidden 512 --seed 1 \
  --init results/summary/dagger/dagger_mac_big.pt
uv run python scripts/dagger.py "${COMMON[@]}" --tag dagger_mac_big3 --filters 128 --hidden 512 --seed 2 \
  --init results/summary/dagger/dagger_mac_big2.pt
# fresh 1000-game evaluation + overfitting check (train / held-out / student-state decision error)
uv run python scripts/dagger_eval.py results/summary/dagger/dagger_mac_{long,big,big2,big3}.pt
