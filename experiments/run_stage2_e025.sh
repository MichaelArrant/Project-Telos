#!/bin/bash
# E025 (queued after the D007 follow-up): std cap + original-SAC mean/log-std regularization 1e-3,
# seed 0, 256 envs, 3M. Compare against cap-only seed 0 (sac_jax_hum_lsmax0_s0). One change: --mean-reg.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; PY=~/telos-mjx/bin/python; EVPY=.venv/Scripts/python.exe
while pgrep -f run_stage2_followup.sh > /dev/null; do sleep 60; done
name=sac_jax_hum_lsmax0_mreg_s0
echo current=$name > runs/logs/followup_current.txt
( while [ -f runs/logs/followup_current.txt ] && grep -q $name runs/logs/followup_current.txt; do
    echo "$(date -Is) alive; $name; $(tail -1 runs/$name/progress.csv 2>/dev/null | cut -d, -f1-3)" >> runs/logs/followup_heartbeat.log; sleep 300; done ) &
HB=$!
echo "$(date -Is) start $name" >> $LOG
PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed 0 --num-envs 256 --utd 1.0 \
  --total-steps 3000000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 \
  --log-std-max 0 --mean-reg 1e-3 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
echo "$(date -Is) end $name rc=$?" >> $LOG
$EVPY experiments/stage2_eval.py runs/$name --last 10 > runs/logs/eval_$name.txt 2>&1
echo "$(date -Is) cpu-eval $name rc=$?" >> $LOG
echo current=done > runs/logs/followup_current.txt; kill $HB 2>/dev/null
echo "$(date -Is) E025 done" >> $LOG
