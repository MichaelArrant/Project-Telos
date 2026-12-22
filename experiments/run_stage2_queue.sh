#!/bin/bash
# Overnight queue 2026-12-22 (plan: docs/notes/2026-12-22_overnight_plan.md). Replaces run_stage2_overnight.sh.
# Crash-tolerant: every job's exit code is logged and the queue moves on. Heartbeat every 5 min.
# A job starts only if its estimated duration ends before the 07:00 CST cutoff.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log
HB=runs/logs/overnight_heartbeat.log
PY=~/telos-mjx/bin/python
EVPY=.venv/Scripts/python.exe  # Windows venv (evaluate.py needs SB3); runs via WSL interop
CUTOFF=$(date -d "2026-12-22 07:00" +%s)
echo current=waiting_for_E014 > runs/logs/overnight_current.txt
( while true; do
    cur=$(cat runs/logs/overnight_current.txt 2>/dev/null)
    run=${cur#current=}
    last=$(tail -1 runs/$run/progress.csv 2>/dev/null | cut -d, -f1-3)
    echo "$(date -Is) alive; $cur; last progress: $last" >> $HB
    sleep 300
  done ) &
HBPID=$!
while pgrep -f run_stage2_envcount_ab.sh > /dev/null; do sleep 60; done
verdict=$($PY experiments/e014_decide.py | tail -1)
echo "$(date -Is) E014 decision: $verdict" >> $LOG
$EVPY experiments/stage2_eval.py runs/sac_jax_hum_env32_s0 --last 10 > runs/logs/eval_env32_s0.txt 2>&1
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -l 10 > runs/logs/overnight_gpu_monitor.csv 2>&1 &
MON=$!

run_job () {  # name est_minutes cmd...
  name=$1; est=$2; shift 2
  if [ $(( $(date +%s) + est*60 )) -gt $CUTOFF ]; then
    echo "$(date -Is) SKIP $name (est ${est} min would pass the 07:00 cutoff)" >> $LOG; return; fi
  echo current=$name > runs/logs/overnight_current.txt
  echo "$(date -Is) start $name" >> $LOG
  "$@" > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
  rc=$?
  echo "$(date -Is) end $name rc=$rc" >> $LOG
  if [ $rc -ne 0 ]; then echo "$(date -Is) FAILED $name; see runs/logs/$name.err.txt; moving on" >> $LOG; fi
  $EVPY experiments/stage2_eval.py runs/$name --last 10 > runs/logs/eval_$name.txt 2>&1
  echo "$(date -Is) cpu-eval $name rc=$?" >> $LOG
}
mjx () {  # name seed envs steps chunk [extra...]
  name=$1; s=$2; n=$3; t=$4; c=$5; shift 5
  PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed $s --num-envs $n --utd 1.0 \
    --total-steps $t --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps $c --eval-every 50000 "$@"
}
cpu1 () { PYTHONPATH=src $PY -m telos_sac.train_cpu_env --run-name sac_jax_cpu1env_s0 --seed 0 --total-steps 1000000 \
    --learning-starts 10000 --eval-every 50000; }

if [ "$verdict" = "HELPS" ]; then
  run_job sac_jax_hum_env32_s1 100 mjx sac_jax_hum_env32_s1 1 32 1500000 250
  run_job sac_jax_hum_env32_s2 100 mjx sac_jax_hum_env32_s2 2 32 1500000 250
  run_job sac_jax_cpu1env_s0 135 cpu1
  run_job sac_jax_hum_lsmax0_s0 110 mjx sac_jax_hum_lsmax0_s0 0 256 3000000 50 --log-std-max 0
else
  run_job sac_jax_cpu1env_s0 135 cpu1
  run_job sac_jax_hum_lsmax0_s0 110 mjx sac_jax_hum_lsmax0_s0 0 256 3000000 50 --log-std-max 0
  run_job sac_jax_hum_lsmax0_s1 110 mjx sac_jax_hum_lsmax0_s1 1 256 3000000 50 --log-std-max 0
fi
kill $MON
echo current=done > runs/logs/overnight_current.txt
echo "$(date -Is) overnight queue done" >> $LOG
sleep 2; kill $HBPID
