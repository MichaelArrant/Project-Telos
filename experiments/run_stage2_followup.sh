#!/bin/bash
# D007 follow-up (approved by Michael 2026-12-22): E022 std cap on seed 2 (256 envs, 3M);
# E023 std cap + 32 envs (seed 0, 3M). Crash-tolerant, heartbeat every 5 min, CPU evals after each.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; HB=runs/logs/followup_heartbeat.log
PY=~/telos-mjx/bin/python; EVPY=.venv/Scripts/python.exe
echo current=none > runs/logs/followup_current.txt
( while true; do run=$(cut -d= -f2 runs/logs/followup_current.txt)
    echo "$(date -Is) alive; $run; $(tail -1 runs/$run/progress.csv 2>/dev/null | cut -d, -f1-3)" >> $HB; sleep 300; done ) &
HBPID=$!
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l 10 > runs/logs/followup_gpu_monitor.csv 2>&1 &
MON=$!
job () { name=$1; s=$2; n=$3; c=$4
  echo current=$name > runs/logs/followup_current.txt; echo "$(date -Is) start $name" >> $LOG
  PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed $s --num-envs $n --utd 1.0 \
    --total-steps 3000000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps $c --eval-every 50000 \
    --log-std-max 0 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
  echo "$(date -Is) end $name rc=$?" >> $LOG
  $EVPY experiments/stage2_eval.py runs/$name --last 10 > runs/logs/eval_$name.txt 2>&1
  echo "$(date -Is) cpu-eval $name rc=$?" >> $LOG; }
job sac_jax_hum_lsmax0_s2 2 256 50
job sac_jax_hum_env32_lsmax0_s0 0 32 250
kill $MON; echo current=done > runs/logs/followup_current.txt; echo "$(date -Is) followup done" >> $LOG; sleep 2; kill $HBPID
