#!/bin/bash
# Stage 2A follow-up (failure analysis of the CPU-vs-MJX criterion at 10 Hz): MJX at 12 and 8 Hz to locate
# MJX's own f_c50 for the reference policy. Waits for run_p2a_mjx_check.sh to finish (one GPU job at a time).
cd /mnt/c/Users/Michael/Project-Telos
while pgrep -f run_p2a_mjx_check.sh > /dev/null; do sleep 20; done
PY=~/telos-mjx/bin/python
OUT=results/phase2/verification/mjx
SEEDS=$(seq 3000 3049 | tr '\n' ' ')
T0=$(date +%s)
for FC in 12 8 15; do
  echo "=== fc $FC $(date)"
  $PY experiments/mjx/evaluate_mjx.py --jax-actor runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl \
      --seeds $SEEDS --fc $FC --out $OUT/ours_s0_fc_${FC}.json 2>&1 | grep -v -i "warp"
done
echo "DONE wall $(( $(date +%s) - T0 )) s"
