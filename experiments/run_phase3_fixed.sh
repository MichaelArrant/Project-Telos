#!/bin/bash
# Phase 3A (D013, docs/phase3/PLAN.md): the frozen Phase 1 configuration trained under a fixed bandwidth,
# then 3B with per-episode randomized bandwidth. One GPU job at a time. Run in WSL from the repo.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
COMMON="--env humanoid --seed 0 --num-envs 256 --total-steps 3000000 --learning-starts 10000 --utd 1.0
 --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 --eval-episodes 10 --checkpoint true
 --hidden 256,256 --gamma 0.99 --tau 0.005 --lr 0.0003 --batch-size 256 --init-alpha 1.0
 --log-std-max 0.0 --mean-reg 0.001"
export PYTHONPATH=src
for FC in 10 6 3; do
  echo "=== p3a fc $FC $(date)"
  $PY -m telos_sac.train $COMMON --fc $FC --run-name p3a_fc${FC}_s0 2>&1 | grep -v -i warp
done
echo "=== p3b randomized 3-30 Hz $(date)"
$PY -m telos_sac.train $COMMON --fc-lo 3 --fc-hi 30 --run-name p3b_rand3to30_s0 2>&1 | grep -v -i warp
echo DONE $(date)
