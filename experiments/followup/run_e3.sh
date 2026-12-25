#!/bin/bash
# E3 (docs/plans/2026-12-24_followup_protocol.md, frozen): training seeds 3 and 4 of three configurations.
# One GPU job at a time. Run in WSL.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
export PYTHONPATH=src:experiments/mjx

run() {  # name, seed, extra flags...
  name=$1; seed=$2; shift 2
  if [ -e runs/$name ]; then echo "=== $name already exists, not overwriting"; return; fi
  echo "=== start $name $(date -Is)"
  $PY -m telos_sac.train --env humanoid --num-envs 256 --total-steps 3000000 --learning-starts 10000 --utd 1.0 \
    --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 --eval-episodes 10 --checkpoint true \
    --hidden 256,256 --gamma 0.99 --tau 0.005 --lr 0.0003 --batch-size 256 --init-alpha 1.0 \
    --log-std-max 0.0 --mean-reg 0.001 --seed $seed --run-name $name "$@" 2>&1 | grep -v -i warp
  echo "=== end $name rc=${PIPESTATUS[0]} $(date -Is)"
}

for s in 3 4; do
  run p3e_ideal_s$s      $s
  run p3e_wide_s$s       $s --fc-lo 3 --fc-hi 200
  run p3e_wideideal_s$s  $s --fc-lo 3 --fc-hi 200 --fc-ideal 0.25
done
echo "E3 training done $(date -Is)"
