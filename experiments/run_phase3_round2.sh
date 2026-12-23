#!/bin/bash
# Phase 3 round 2 (docs/phase3/PLAN.md, Amendment 1). One GPU job at a time. Run in WSL from the repo.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
COMMON="--env humanoid --num-envs 256 --total-steps 3000000 --learning-starts 10000 --utd 1.0
 --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 --eval-episodes 10 --checkpoint true
 --hidden 256,256 --gamma 0.99 --tau 0.005 --lr 0.0003 --batch-size 256 --init-alpha 1.0
 --log-std-max 0.0 --mean-reg 0.001"
export PYTHONPATH=src:experiments/mjx
# cross-check of the CPU finding that the 6 Hz policy falls with ideal motors
echo "=== mjx nominal check p3_fc6 $(date)"
$PY experiments/mjx/evaluate_mjx.py --jax-actor runs/p3a_fc6_s0/checkpoints/actor_3008000.pkl \
    --seeds $(seq 4000 4049 | tr '\n' ' ') --out results/phase3/mjx_check/p3_fc6_s0_nominal.json 2>&1 | grep -v -i warp
train() {  # name seed extra-args
  echo "=== $1 $(date)"
  $PY -m telos_sac.train $COMMON --seed $2 $3 --run-name $1 2>&1 | grep -v -i warp
}
train p3c_wide3to200_s0 0 "--fc-lo 3 --fc-hi 200"
train p3b_rand3to30_s1  1 "--fc-lo 3 --fc-hi 30"
train p3c_wide3to200_s1 1 "--fc-lo 3 --fc-hi 200"
train p3a_fc6_s1        1 "--fc 6"
train p3c_wide3to200_s2 2 "--fc-lo 3 --fc-hi 200"
train p3b_rand3to30_s2  2 "--fc-lo 3 --fc-hi 30"
echo DONE $(date)
