#!/bin/bash
# E021: held-out check on the MJX simulator (seeds 5000-5049, final checkpoints fixed in advance: the same
# files as the CPU held-out check E015). Waits for the overnight queue so only one GPU job runs at a time.
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log
while pgrep -f run_stage2_queue.sh > /dev/null; do sleep 60; done
SEEDS=$(seq 5000 5049)
mkdir -p results/stage2/heldout
echo "$(date -Is) start E021 MJX held-out" >> $LOG
for s in 0 1 2; do
  PYTHONPATH=src:experiments/mjx ~/telos-mjx/bin/python experiments/mjx/evaluate_mjx.py \
    --jax-actor runs/sac_jax_hum_base_s$s/checkpoints/actor_3008000.pkl --seeds $SEEDS \
    --out results/stage2/heldout/mjx_sac_jax_hum_base_s$s.json >> runs/logs/e021_mjx_heldout.txt 2>&1
  echo "$(date -Is) E021 jax s$s rc=$?" >> $LOG
done
for s in 0 1; do
  PYTHONPATH=src:experiments/mjx ~/telos-mjx/bin/python experiments/mjx/evaluate_mjx.py \
    --sb3-npz runs/sac_nominal_s${s}_3m/final_actor.npz --seeds $SEEDS \
    --out results/stage2/heldout/mjx_sac_nominal_s${s}_3m.json >> runs/logs/e021_mjx_heldout.txt 2>&1
  echo "$(date -Is) E021 sb3 s$s rc=$?" >> $LOG
done
echo "$(date -Is) end E021" >> $LOG
