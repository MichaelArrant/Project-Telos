# Follow-up experiments: frozen protocol (2026-12-24)

Frozen **before** any new episode or training run. It applies GPT's review of `2026-12-24_followup_experiment_plan.md`, which Michael pasted into the project as the go-ahead. Order: E1, E2, E4, then E3. **E5 is rejected.** No PPO, FastSAC, tuning, reward change or Phase 4. Existing configurations and results are not overwritten; new files go to `results/followup/`.

## Common definitions

- **Combined success:** an episode survives the full 15 s **and** its mean forward speed is at least 1.0 m/s.
- **Evaluation uncertainty:** bootstrap over start states, using the **same** resampled start states for every policy and bandwidth in a replicate.
- **Training-seed variability:** shown as every seed's own value and the range. It is never merged into an evaluation interval.

## E1. Statistics and performance map (saved data only)

- **Hypothesis:** only the large effect (randomized vs ideal-motor training) holds at the level of training seeds. Survival overstates locomotion for some policies.
- **Method:** survival, survivor speed and combined success for 12 policies x 13 bandwidths from the 15,600 validation episodes; per-seed effect sizes against the ideal-motor runs; exact permutation p-values reported as description only; gait and saturation measures; training curves of the slow walkers.
- **Expected:** randomized training keeps its advantage on combined success at 4-8 Hz, but by less than on survival for slow walkers.

## E2. Motor-sensor counterfactual

- **Hypothesis:** randomized policies are sensitive to the applied-torque part of the observation.
- **Method:** frozen policies; physics and lag unchanged; only observation entries 253-269 (actuator force) are replaced by gear x command mapped to joint order, which is what an ideal motor reports. 12 policies, bandwidths ideal, 15, 10, 6, 4, 3 Hz, development starts 4000-4099.
- **Verification in the run:** at every step the true entries must equal gear x applied torque (checks indexing, scaling and timing). With ideal motors both conditions must give identical episodes.
- **Primary comparison:** 6 Hz. A method is "sensitive" if survival or combined success falls by more than 20 points on all three training seeds. Ideal-motor runs are near zero at 6 Hz, so they are compared at 15 Hz, secondary.
- **Interpretation limit:** a drop shows sensitivity to this intervention, not that the policy estimates bandwidth.

## E4. Saturation before instability

- **Hypothesis:** in randomized policies, fallers are more saturated than survivors **before** instability starts.
- **Method:** 3-200 Hz, 3-200 Hz + ideal and ideal-motor policies (9), cells with 10-90% validation survival, development starts 4000-4099, traced CPU re-runs. Fallers and survivors are compared inside the same policy and bandwidth, in the same elapsed-time windows.
- **Instability onset:** the first step from which, until termination, torso height stays below the survivors' 1st percentile or torso tilt stays above their 99th percentile (percentiles of that cell).
- **Windows:** 1-2 s before onset, 0-1 s before onset, and the last 1 s before termination. Saturation = share of commands above 95% of full scale. Cells need at least 10 fallers and 10 survivors with a full window; counts are reported.
- **Rule:** "precedes instability" if fallers exceed survivors in the 0-1 s pre-onset window in at least 80% of qualifying cells. Correlational only.

## E3. Two more training seeds

- **Configurations (frozen):** `telos_sac.train --env humanoid --num-envs 256 --total-steps 3000000 --learning-starts 10000 --utd 1.0 --buffer-size 1000000 --chunk-vec-steps 50 --eval-every 50000 --eval-episodes 10 --checkpoint true --hidden 256,256 --gamma 0.99 --tau 0.005 --lr 0.0003 --batch-size 256 --init-alpha 1.0 --log-std-max 0.0 --mean-reg 0.001`, seeds 3 and 4, with nothing more (ideal motors), `--fc-lo 3 --fc-hi 200`, or `--fc-lo 3 --fc-hi 200 --fc-ideal 0.25`. Six runs, one at a time, about 9-10 GPU-h. Final checkpoint only.
- **Hypotheses:** new 3-200 Hz and 3-200 Hz + ideal runs have lower f_c50 than new ideal-motor runs; some seed again misses the ideal-motor cost bar.
- **Evaluation:** all 18 policies (existing 12 + new 6), once, on 100 new start states. Bandwidths: ideal, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 and the previously untested 100, 60, 25, 11, 9, 7, 4.5, 3.5, 2.5 Hz.
- **Report:** per seed f_c50, ideal-motor survival and speed, combined success by bandwidth; effect sizes with intervals. New seeds 3 and 4 are reported **separately** as replication, because the two randomized designs were chosen after seeing seeds 0-2.
- **Statistics:** the descriptive test is the exact two-sided sign-flip test on five seed pairs, whose smallest possible p is 0.0625. So **no significance at 0.05 will be claimed**, and no other test is substituted. (This replaces the one-sided unpaired test in the first proposal.)
- **Failures:** every run and seed is reported. A crashed run is rerun with the same seed and logged.

## E3 start states

`numpy.random.default_rng(20261225).choice(pool, 100, replace=False)`, where pool is 100000-999999 without the Phase 1 and Phase 3 reserved sets, in increasing order. The rule fixes the set; the evaluation script builds it. Never used before. Used once.
