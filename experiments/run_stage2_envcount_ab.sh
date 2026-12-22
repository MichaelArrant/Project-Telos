#!/bin/bash
# E014 (Stage 2 investigation, E013 hypothesis 1): does the parallel-env data regime explain the gap
# to SB3? Same SB3 settings, seed 0, but 32 envs instead of 256 (32 updates per vector step, UTD 1),
# 1.5M steps. Compare with sac_jax_hum_base_s0 (256 envs) and SB3 (1 env) at matched steps.
# Waits for the Stage 2 seed chain to finish so only one GPU job runs at a time.
cd /mnt/c/Users/Michael/Project-Telos
while pgrep -f run_stage2_baseline.sh > /dev/null; do sleep 60; done
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 10 > runs/logs/e014_gpu_monitor.csv 2>&1 &
MON=$!
name=sac_jax_hum_env32_s0
echo "$(date -Is) start $name" >> runs/logs/stage2_chain.log
PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env humanoid --run-name $name --seed 0 \
  --num-envs 32 --utd 1.0 --total-steps 1500000 --learning-starts 10000 --buffer-size 1000000 \
  --chunk-vec-steps 250 --eval-every 50000 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
echo "$(date -Is) end $name rc=$?" >> runs/logs/stage2_chain.log
kill $MON
