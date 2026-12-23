#!/bin/bash
# E030 (D011): the ONE final validation of the frozen Phase 1 baseline on the 100 reserved seeds
# (docs/VALIDATION_SEEDS.md). Candidates fixed in advance, final checkpoints only (no selection):
#   frozen JAX config (E025 setup) seeds 0,1,2: runs/sac_jax_hum_lsmax0_mreg_s{0,1,2}/checkpoints/actor_3008000.pkl
#   SB3 reference seeds 0,1: runs/sac_nominal_s{0,1}_3m/final_model.zip (CPU) / final_actor.npz (MJX)
# Both simulators: CPU Gymnasium MuJoCo and MJX. Starts only after E029 has finished (GPU free).
cd /mnt/c/Users/Michael/Project-Telos
LOG=runs/logs/stage2_chain.log; EVPY=.venv/Scripts/python.exe; PY=~/telos-mjx/bin/python
while pgrep -f "run_stage2_e029.sh" > /dev/null; do sleep 30; done
SEEDS=$($EVPY experiments/validation_seeds.py)
N=$(echo $SEEDS | wc -w); [ "$N" = "100" ] || { echo "$(date -Is) E030 ABORT: parsed $N seeds" >> $LOG; exit 1; }
OUT=results/stage2/validation; mkdir -p $OUT
echo "$(date -Is) start E030 final validation (100 reserved seeds)" >> $LOG
for s in 0 1 2; do
  ck=runs/sac_jax_hum_lsmax0_mreg_s$s/checkpoints/actor_3008000.pkl
  $EVPY experiments/evaluate.py --jax-actor $ck --seeds $SEEDS --out $OUT/cpu_jax_capreg_s$s.json >> runs/logs/e030.txt 2>&1
  echo "$(date -Is) E030 cpu jax s$s rc=$?" >> $LOG
  PYTHONPATH=src:experiments/mjx $PY experiments/mjx/evaluate_mjx.py --jax-actor $ck --seeds $SEEDS \
    --out $OUT/mjx_jax_capreg_s$s.json >> runs/logs/e030.txt 2>&1
  echo "$(date -Is) E030 mjx jax s$s rc=$?" >> $LOG
done
for s in 0 1; do
  $EVPY experiments/evaluate.py --model runs/sac_nominal_s${s}_3m/final_model.zip --seeds $SEEDS \
    --out $OUT/cpu_sb3_s$s.json >> runs/logs/e030.txt 2>&1
  echo "$(date -Is) E030 cpu sb3 s$s rc=$?" >> $LOG
  PYTHONPATH=src:experiments/mjx $PY experiments/mjx/evaluate_mjx.py --sb3-npz runs/sac_nominal_s${s}_3m/final_actor.npz \
    --seeds $SEEDS --out $OUT/mjx_sb3_s$s.json >> runs/logs/e030.txt 2>&1
  echo "$(date -Is) E030 mjx sb3 s$s rc=$?" >> $LOG
done
echo "$(date -Is) end E030" >> $LOG
