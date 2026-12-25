# Telos follow-up experiments for Phases 1–3 (proposal, 2026-12-24)

**Status: proposed. Nothing below has been run.** Michael will pass this to GPT, which approves or rejects each item. Phase 4, other RL algorithms (PPO, FastSAC, FastTD3, TD3) and reward changes are not part of it.

## Context for the reviewer

- **Project:** how non-ideal actuator dynamics affect RL humanoid locomotion, and whether training under them helps without a large nominal cost. Simulation only: Gymnasium Humanoid-v5 (348 observations, 17 torque motors), our SAC in JAX with 256 MuJoCo MJX environments, one RTX 2080 SUPER.
- **Actuator model:** first-order lag with bandwidth fc. f_c50 is the fc at which 15 s survival falls to 50% (lower is better).
- **Result so far (100 fresh start states, 3 training seeds each):**

| Trained with | f_c50 (Hz), seeds 0/1/2 | Survival, ideal motors | Speed, ideal motors (m/s) |
|---|---|---|---|
| ideal motors | 10.6 / 9.1 / 14.7 | 100 / 100 / 95% | 1.19 / 0.81 / 1.20 |
| random 3–30 Hz | 7.2 / 2.7 / 3.8 | 42 / 94 / 40% | 1.22 / 1.04 / 1.55 |
| random 3–200 Hz | 4.0 / 3.1 / 3.3 | 100 / 76 / 95% | 1.23 / 1.26 / 1.23 |
| 3–200 Hz + 25% ideal episodes | 3.1 / 5.8 / 3.8 | 100 / 98 / 100% | 1.23 / 0.60 / 1.48 |

- **Known weaknesses:** only 3 training seeds per method and large spread between them; the 3–200 Hz and 25%-ideal designs were chosen after seeing earlier results; fixed 6 Hz training passed the learnability bar on one seed (100%) and failed on the other (60%).

## Priority order

| # | Experiment | Question | Cost |
|---|---|---|---|
| E1 | Statistics and gait from saved data | What can the current data actually support? | CPU minutes, no new episodes |
| E2 | Motor-sensor counterfactual | Do randomized policies use the applied-torque input to cope with lag? | about 15 min CPU |
| E3 | Two more training seeds | Do the headline results hold for new training runs? | about 9–10 GPU-h plus 30 min CPU |
| E4 | Saturation before falls, Phase 3 policies | Does randomization change the failure mechanism? | about 15 min CPU |
| E5 | Third fixed-6 Hz seed (optional) | Is walking at 6 Hz usually learnable? | about 1.6 GPU-h |

## E1. Statistics and gait from saved data

- **Hypothesis:** with 3 seeds per method, only the large effect (randomized vs ideal-motor training) is supportable; differences between randomized methods are not.
- **Method:** exact permutation tests with the training seed as the unit; a bootstrap that resamples training seeds and start states; speed, command saturation, command jerk, high-frequency share and cost of transport from the 15,600 validation episodes; training curves of the two slow walkers (0.60 and 0.81 m/s) and of late-training instability.
- **Expected:** 3 vs 3 cannot give a two-sided p below 0.1, even with complete separation. No consistent gait difference at ideal motors, except higher command jerk for 3–30 Hz (a first look showed all three seeds above all reference seeds).
- **Decision rule:** descriptive. Claims that do not survive seed-level uncertainty are reworded in the reports.

## E2. Motor-sensor counterfactual

- **Why:** the observation includes the torque each motor is applying (17 of 348 numbers). We guessed that policies use it to sense lag. Never tested.
- **Hypothesis:** randomized policies depend on it at slow bandwidths.
- **Method:** frozen policies, no training, motors still lagged. In one condition the policy sees the true applied torque; in the other it sees what an ideal motor would report (gear × command, mapped to the right joint order). 12 policies × fc of ideal, 10, 6, 4 and 3 Hz × 100 existing development starts. A new script; no existing code changes.
- **Built-in check:** with ideal motors the two conditions are the same signal, so results must be identical. If not, the script is wrong.
- **Expected:** randomized policies lose survival at 4–6 Hz; ideal-motor policies change little.
- **Decision rule:** "uses the signal" for a method only if survival drops by more than 20 points at 4 or 6 Hz on all three seeds. A drop could also mean the policy is upset by an inconsistent input, so a positive result shows dependence, not how it is used. A null result shows it is not needed.

## E3. Two more training seeds (seeds 3 and 4)

- **Hypothesis:** new 3–200 Hz runs also have lower f_c50 than new ideal-motor runs. The ideal-motor cost bar (at least 95% survival and 1.0 m/s) will again fail on some seed.
- **Method:** frozen configuration, unchanged: 2 runs each of ideal-motor, 3–200 Hz and 3–200 Hz + 25% ideal (6 runs, one at a time). Evaluate all 18 policies once on a new set of 100 start states, committed before running.
- **Cost:** about 9–10 GPU-h (4 lagged runs of about 1.6 h, 2 nominal of about 1–1.7 h).
- **Decision rule, fixed now:** (a) confirmatory: the new seeds 3 and 4 are reported separately from seeds 0–2; (b) with 5 vs 5, a one-sided exact permutation test of f_c50, randomized below ideal-motor, at p < 0.05; (c) 3–200 Hz vs 25%-ideal is reported as inconclusive unless a two-sided test gives p < 0.05; (d) every seed is reported, including failures.
- **What it cannot do:** show that one randomized method is better than another unless the difference is large.

## E4. Saturation before falls, Phase 3 policies

- **Why:** in Phase 2, command saturation rose before falls (correlation only). Unknown for randomized policies.
- **Hypothesis:** their falls are also preceded by saturation above survivor level.
- **Method:** repeat the Phase 2 fall analysis (traced CPU re-runs) on the transition cells of the 3–200 Hz and 25%-ideal policies.
- **Decision rule:** "same pattern" if fallers are more saturated than survivors in at least 80% of cells in the last 2 s. Still correlational.

## E5. Third fixed-6 Hz seed (optional)

- **Hypothesis:** learnability at 6 Hz is seed-dependent.
- **Method:** one more run, same configuration, predeclared bar: at least 80% survival at 6 Hz on seeds 4000–4049.
- **Value:** lowest. It settles little with three seeds and does not affect the headline result.

## Deliberately not proposed

- **Tuning to close the late-training instability gap** (for example critic LayerNorm, a distributional critic): changes the baseline and drifts toward FastSAC.
- **A smoothness reward or action filter** against jitter: changes the task.
- **More ideal-episode shares** (10%, 50%): tuning without a question behind it until E3 shows the 25% variant matters.
- **A causal saturation-penalty study:** worth considering only if E4 shows the same pattern.

## How results will be recorded

Each experiment gets hypothesis, method, expected outcome, actual result and conclusion in `docs/EXPERIMENT_LOG.md`, compute time in `docs/COMPUTE_LOG.md`, and new files under `results/followup/`. Existing baselines, reports and data are not overwritten.
