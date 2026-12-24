#!/bin/bash
# Evaluates each 3D policy when its run finishes, with the Windows CPU simulator. Launched detached in WSL,
# so it keeps going if the assistant session drops (the earlier Git Bash watcher did not).
cd /mnt/c/Users/Michael/Project-Telos
for S in 0 1 2; do
  until [ -f runs/p3d_wideideal_s$S/run_summary.json ]; do sleep 120; done
  .venv/Scripts/python.exe experiments/phase2/sweep.py --policies p3_ideal_s$S --seeds 4000-4049 --workers 5 \
      --out results/phase3/sweep/p3_ideal_s$S.json > runs/logs/p3_sweep_ideal_s$S.log 2>&1
  echo "evaluated p3_ideal_s$S $(date)"
done
