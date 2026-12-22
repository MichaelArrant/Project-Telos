#!/bin/bash
# Overnight follow-up to E014 (Michael's card choice "Follow-up to the test", 2026-12-21; D004).
# Waits for the E014 run, applies the pre-set decision rule (experiments/e014_decide.py), then:
#   HELPS -> E018: seeds 1 and 2 at 32 envs, 1.5M steps each (matches E014's budget)
#   NO    -> E017: our JAX SAC learner on ONE CPU Gymnasium env (SB3's exact data regime), seed 0, 1M steps
# One GPU job at a time. No hyperparameter or FastSAC changes.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log
while pgrep -f run_stage2_envcount_ab.sh > /dev/null; do sleep 60; done
verdict=$(~/telos-mjx/bin/python experiments/e014_decide.py | tail -1)
echo "$(date -Is) E014 decision: $verdict" >> $LOG
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 10 > runs/logs/overnight_gpu_monitor.csv 2>&1 &
MON=$!
if [ "$verdict" = "HELPS" ]; then
  for s in 1 2; do
    name=sac_jax_hum_env32_s$s
    echo "$(date -Is) start $name" >> $LOG
    PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env humanoid --run-name $name --seed $s \
      --num-envs 32 --utd 1.0 --total-steps 1500000 --learning-starts 10000 --buffer-size 1000000 \
      --chunk-vec-steps 250 --eval-every 50000 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
    echo "$(date -Is) end $name rc=$?" >> $LOG
  done
else
  name=sac_jax_cpu1env_s0
  echo "$(date -Is) start $name" >> $LOG
  PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train_cpu_env --run-name $name --seed 0 \
    --total-steps 1000000 --learning-starts 10000 --eval-every 50000 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
  echo "$(date -Is) end $name rc=$?" >> $LOG
fi
kill $MON
echo "$(date -Is) overnight done" >> $LOG
