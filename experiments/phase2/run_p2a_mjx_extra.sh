#!/bin/bash
# Resolving the CPU/MJX mismatch (D013): the three cells that failed the +-5-point bar, on seeds 3050-3099
# (the other 50 are already in the 3000-3049 runs). One GPU job at a time.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
SEEDS=$(seq 3050 3099 | tr '\n' ' ')
for FC in 15 10 8; do
  echo "=== fc $FC $(date)"
  $PY experiments/mjx/evaluate_mjx.py --jax-actor runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl \
      --seeds $SEEDS --fc $FC --out results/phase2/verification/mjx/ours_s0_fc_${FC}_extra.json 2>&1 | grep -v -i warp
done
echo DONE
