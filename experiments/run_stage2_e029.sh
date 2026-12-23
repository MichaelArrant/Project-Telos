#!/bin/bash
# E029 (D011, Michael approved 2026-12-22 18:49 CT): frozen Phase 1 baseline config = E025 (std cap log_std_max 0 +
# pre-tanh penalty 1e-3, 256 envs, SB3 defaults otherwise) on seeds 1 and 2, 3M steps each.
# Async evals (D010): checkpoint every 50k (same steps as E025 s0), CPU watcher evaluates each on dev seeds 1000-1009;
# sparse GPU eval every 500k keeps the Q/MC diagnostics. Sequential GPU jobs.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; PY=~/telos-mjx/bin/python; EVPY=.venv/Scripts/python.exe
for seed in 1 2; do
  name=sac_jax_hum_lsmax0_mreg_s$seed
  echo "$(date -Is) start $name (E029)" >> $LOG
  PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed $seed --num-envs 256 --utd 1.0 \
    --total-steps 3000000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps 50 \
    --eval-every 500000 --ckpt-every 50000 \
    --log-std-max 0 --mean-reg 1e-3 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt &
  TP=$!
  sleep 30
  $EVPY experiments/cpu_eval_watcher.py runs/$name --poll 30 > runs/logs/watch_$name.txt 2>&1 &
  WP=$!
  wait $TP; rc=$?
  echo "$(date -Is) end $name rc=$rc" >> $LOG
  wait $WP; echo "$(date -Is) cpu-watcher $name rc=$?" >> $LOG
  $EVPY experiments/stage2_eval.py runs/$name --last 10 > runs/logs/eval_$name.txt 2>&1
  rc=$?; echo "$(date -Is) cpu-eval $name rc=$rc" >> $LOG
done
echo "$(date -Is) E029 done" >> $LOG
