#!/bin/bash
# Evaluates each round-2 policy on the CPU sweep as soon as its training run finishes (Git Bash, repo root).
export PYTHONIOENCODING=utf-8
for pair in p3c_wide3to200_s0:p3_wide_s0 p3b_rand3to30_s1:p3_rand_s1 p3c_wide3to200_s1:p3_wide_s1 \
            p3a_fc6_s1:p3_fc6_s1 p3c_wide3to200_s2:p3_wide_s2 p3b_rand3to30_s2:p3_rand_s2; do
  run=${pair%:*}; name=${pair#*:}
  until [ -f runs/$run/run_summary.json ]; do sleep 120; done
  .venv/Scripts/python.exe experiments/phase2/sweep.py --policies $name --seeds 4000-4049 --workers 3 \
      --out results/phase3/sweep/p3_$name.json > runs/logs/p3_sweep_$name.log 2>&1
  echo "evaluated $name $(date)"
done
