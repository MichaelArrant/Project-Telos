#!/bin/bash
# Phase 3D (docs/phase3/PLAN.md, Amendment 2). One GPU job at a time. Run in WSL from the repo.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
export PYTHONPATH=src:experiments/mjx
for SEED in 0 1 2; do
  echo "=== p3d_wideideal_s$SEED $(date)"
  $PY -m telos_sac.train --env humanoid --num-envs 256 --total-steps 3000000 --learning-starts 10000 --utd 1.0 \
    --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 --eval-episodes 10 --checkpoint true \
    --hidden 256,256 --gamma 0.99 --tau 0.005 --lr 0.0003 --batch-size 256 --init-alpha 1.0 \
    --log-std-max 0.0 --mean-reg 0.001 --seed $SEED --fc-lo 3 --fc-hi 200 --fc-ideal 0.25 \
    --run-name p3d_wideideal_s$SEED 2>&1 | grep -v -i warp
done
echo DONE $(date)
