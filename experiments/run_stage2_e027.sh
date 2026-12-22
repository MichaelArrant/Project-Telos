#!/bin/bash
# E027 (D008 item 1, parallelism): same as E014 (32 envs, seed 0, 1.5M, SB3 defaults, no cap) except
# --collect-per-update 8: 8 vector steps (256 transitions) collected with a fixed policy, then 256 updates.
# Same env count / state diversity as E014, same burst size and data-per-policy-version as the 256-env baseline.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; PY=~/telos-mjx/bin/python; EVPY=.venv/Scripts/python.exe
while pgrep -f "run_stage2_followup.sh|run_stage2_e025.sh" > /dev/null; do sleep 60; done
name=sac_jax_hum_env32_burst256_s0
echo current=$name > runs/logs/followup_current.txt
( while grep -q $name runs/logs/followup_current.txt 2>/dev/null; do
    echo "$(date -Is) alive; $name; $(tail -1 runs/$name/progress.csv 2>/dev/null | cut -d, -f1-3)" >> runs/logs/followup_heartbeat.log; sleep 300; done ) &
HB=$!
echo "$(date -Is) start $name (relaunch after OOM fix)" >> $LOG
PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed 0 --num-envs 32 --utd 1.0 \
  --total-steps 1500000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps 248 --eval-every 50000 \
  --collect-per-update 8 > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
rc=$?  # capture first: "$(date)" inside the echo reset $? and masked the 13:27 OOM as rc=0
echo "$(date -Is) end $name rc=$rc" >> $LOG
$EVPY experiments/stage2_eval.py runs/$name --last 10 > runs/logs/eval_$name.txt 2>&1
rc=$?
echo "$(date -Is) cpu-eval $name rc=$rc" >> $LOG
echo current=done > runs/logs/followup_current.txt; kill $HB 2>/dev/null
echo "$(date -Is) E027 done" >> $LOG
