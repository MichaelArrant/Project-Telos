#!/bin/bash
# D010 pilot P1 (observation normalization, per Sabatini 2605.24975 and FastSAC 2512.01996): E025 config
# (std cap + pre-tanh penalty 1e-3, 256 envs, seed 0) + running mean/std obs normalization (clip 10; stats saved
# in each checkpoint, frozen in evals). Default exploration settings (target -17, alpha0 1.0). 1M steps.
# Pre-set rule: worth a full run if survival over 0.5-1M >= 85% AND final saturation <= E025's (20%).
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; PY=~/telos-mjx/bin/python; EVPY=.venv/Scripts/python.exe
while pgrep -f "run_stage2_pilot_p2.sh" > /dev/null; do sleep 30; done
name=sac_jax_hum_pilot_p1_obsnorm_s0
echo "$(date -Is) start $name" >> $LOG
PYTHONPATH=src $PY -m telos_sac.train --env humanoid --run-name $name --seed 0 --num-envs 256 --utd 1.0 \
  --total-steps 1000000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 \
  --log-std-max 0 --mean-reg 1e-3 --obs-norm true > runs/logs/$name.out.txt 2> runs/logs/$name.err.txt
rc=$?
echo "$(date -Is) end $name rc=$rc" >> $LOG
$EVPY experiments/stage2_eval.py runs/$name --last 5 > runs/logs/eval_$name.txt 2>&1
rc=$?
echo "$(date -Is) cpu-eval $name rc=$rc" >> $LOG
