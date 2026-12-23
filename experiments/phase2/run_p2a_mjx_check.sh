#!/bin/bash
# Stage 2A: CPU vs MJX agreement under the filter. Reference policy, dev seeds 3000-3049, fc = inf, 20, 10, 6.
cd /mnt/c/Users/Michael/Project-Telos
PY=~/telos-mjx/bin/python
OUT=results/phase2/verification/mjx
mkdir -p $OUT
SEEDS=$(seq 3000 3049 | tr '\n' ' ')
T0=$(date +%s)
for FC in nominal 20 10 6; do
  if [ "$FC" = nominal ]; then ARG=""; else ARG="--fc $FC"; fi
  echo "=== fc $FC $(date)"
  $PY experiments/mjx/evaluate_mjx.py --jax-actor runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl \
      --seeds $SEEDS $ARG --out $OUT/ours_s0_fc_${FC}.json 2>&1 | grep -v -i "warp"
done
echo "DONE wall $(( $(date +%s) - T0 )) s"
