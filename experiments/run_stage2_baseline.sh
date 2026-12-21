#!/bin/bash
# Stage 2 baseline (approved D003): Telos JAX SAC, vanilla SB3-matched hyperparameters,
# MJX Humanoid-v5, 3 seeds x 3M env steps, run one at a time. Detached so it survives the agent session.
# 256 parallel envs, UTD 1 (256 gradient updates per vector step), learning_starts 10k, buffer 1M.
cd /mnt/c/Users/Michael/Project-Telos
mkdir -p runs/logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 10 > runs/logs/stage2_gpu_monitor.csv 2>&1 &
MON=$!
for s in 0 1 2; do
  name=sac_jax_hum_base_s$s
  echo "$(date -Is) start $name" >> runs/logs/stage2_chain.log
  PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env humanoid --run-name $name --seed $s \
    --num-envs 256 --utd 1.0 --total-steps 3000000 --learning-starts 10000 --buffer-size 1000000 \
    --chunk-vec-steps 50 --eval-every 50000 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
  rc=$?
  echo "$(date -Is) end $name rc=$rc" >> runs/logs/stage2_chain.log
  if grep -q "eval       nan" runs/logs/$name.out.txt; then
    echo "$(date -Is) NaN eval in $name, stopping chain" >> runs/logs/stage2_chain.log; break
  fi
  [ $rc -ne 0 ] && break
done
kill $MON
echo "$(date -Is) chain done" >> runs/logs/stage2_chain.log
