# Stage 2B protocol (fixed before the sweep is run)

Written 2026-12-22, before any Stage 2B episode was run. Only the 2A check cells for ours_s0 at ∞, 20, 10 and 6 Hz exist, on seeds 3000–3049. Changes after this point are logged in EXPERIMENT_LOG with a reason.

**Policies (6, frozen):** ours_s0, ours_s1, ours_s2 (the frozen Phase 1 baseline), sb3_s0, sb3_s1 (the SB3 CPU reference), and base_s0 (the Phase 1 JAX run without the std cap and pre-tanh penalty). Paths are in `experiments/phase2/sweep.py`.

**Cutoffs (13):** ∞, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 Hz.

**Model:** `experiments/phase2/actuator.py`, mode "mean". Activation starts at 0. The reward is unchanged. Simulator: CPU Gymnasium Humanoid-v5.

**Seeds:** Phase 2 development seeds 3000–3049 for every cell (matched across policies and cutoffs). They were never used in Phase 1.

**Predeclared rule for 100 seeds:** after the 50-seed pass, a cell gets 50 more seeds (3050–3099) if:
- its survival is between 10% and 90% inclusive, **or**
- it is the cutoff immediately above or below such a cell for the same policy.

The rule is applied once, mechanically, by `experiments/phase2/apply_seed_rule.py`.

**Statistics:**
- **Survival per cell:** rate with a 95% Wilson interval. The interval covers evaluation-seed uncertainty only.
- **Bandwidth threshold f_c50 per policy:** the cutoff where survival crosses 50%, by linear interpolation in log(fc) between the two neighbouring levels.
  - No monotonicity is forced. If survival crosses 50% more than once, every crossing is reported and the highest is flagged.
  - Also reported: f_c90, the highest cutoff where survival drops below 90%, interpolated the same way.
- **Uncertainty from evaluation seeds:** bootstrap with 2,000 resamples of the seed set. The same resampled seeds are used at every cutoff, because seeds are matched. Report the 95% percentile interval.
- **Variability across training seeds:** the spread of f_c50 across the three ours seeds (and across the two SB3 seeds), reported as mean, min and max. It is kept separate from the evaluation-seed intervals. With 3 and 2 training seeds, no significance claim is made.
- **Speed, distance, tracking error, saturation, cost of transport and gait measures:** cell means. Speed is also shown over surviving episodes only, with the count n.

**Outputs:**
- `results/phase2/sweep/sweep_50.json`, then `sweep_extra.json` for the added seeds.
- `results/phase2/sweep/summary.json`.
- Figures in `docs/phase2/figures/`.

**Not in 2B (D012):** pure-delay and joint-group sweeps, any training, and the reserved validation set.
