# Project Telos: Phase 2 report: actuator bandwidth (Stages 2A–2C)

Michael Arrant · Project Telos · December 22, 2026 · Scope: D012 (frozen policies, original reward, no training)

## 1. Summary

**Question:** what happens to policies trained with ideal actuators when the motors can respond only as fast as a first-order lag with bandwidth fc allows?

- **Model (2A).** We built an exact first-order lag at the 3 ms physics step and verified it with 7 checks, all passing.
  - It matches the analytical step response to 3e-16.
  - Its measured frequency response matches theory to 3e-7, with a phase of exactly −45° at every cutoff.
  - With the filter off, it leaves Humanoid-v5 unchanged bit for bit.
  - Its exact state update equals MuJoCo's native `filterexact` to 1e-13.
  - It adds no delay. A timing check against a 100x finer simulation showed that the two native timing choices (`actearly` on and off) are each about half a physics step off, in opposite directions. Our "interval-mean" form is about 28x closer to the continuous filter (section 3).
- **Sweep (2B).** Six frozen policies, 13 bandwidths, 50 to 100 development seeds per cell: 5,650 episodes in total.
  - **Every policy keeps most of its nominal survival down to 20 Hz, and fails by 6 Hz.**
  - f_c50 (the bandwidth where survival drops to 50%) ranges from 7.2 Hz (SB3 seed 1) to 16.8 Hz (the Phase 1 policy without the fixes).
  - Our three frozen seeds reach 9.1, 10.4 and 14.9 Hz. Their spread across training seeds (5.8 Hz) is much larger than any single policy's evaluation-seed interval (±0.4–1.0 Hz).
- **Mechanisms (2C).** Falls are mostly mid-walk, not at start-up: only 9% happen in the first 2 s, and the median fall time is 5.4 s.
  - Before a fall, command saturation climbs from 34–44% of actuators two seconds before (survivors: 25–37%) to 87–99% at the fall. *(Corrected 2026-12-24: this said it climbs "from survivor levels (25–37%)" to 86–98%; the fall-aligned curves already start above survivor level. Recomputed from `results/phase2/falls/fall_analysis.json`.)* The realized activation follows only partly.
  - Across policies, those that saturate more under nominal actuators fall at higher bandwidths (Spearman ρ = 0.71, n = 6).
  - High-frequency "jitter" in the commands did **not** separate fallers from survivors, and did not predict f_c50 (ρ = 0.20).
  - All of this is correlational evidence for possible mechanisms, not proof.

**One check failed:** CPU and GPU (MJX) agree on the threshold (10.8 vs 11.1 Hz for the reference policy), but 3 of 7 cells near it missed the preset ±5-point criterion, in both directions. A follow-up shows that outcomes there change just as much on the CPU alone from a 1e-8 nudge of the start state (section 3).

**Status:** Stages 2A–2C are complete under D012's conditions, and the deferred delay and joint-group sweeps were run afterwards (sections 6–7). No policy was trained in Phase 2. Stage 2D (training under the filter) is Phase 3.

## 2. Setup

| Item | Setting |
|---|---|
| Task | Gymnasium Humanoid-v5, unchanged: 17 motors, ctrl ±0.4, 3 ms physics step, 5 substeps per 15 ms policy step, 15 s episodes |
| Policies (frozen) | ours s0, s1, s2 (frozen Phase 1 baseline, s0 = reference); SB3 s0, s1 (CPU reference); base s0 (Phase 1 JAX run without the std cap and pre-tanh penalty) |
| Actuator model | First-order lag on the scaled command, before the gear; activation starts at 0; reward from the commanded action; no torque limit added |
| Cutoffs | ∞, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 Hz |
| Seeds | Phase 2 development seeds 3000–3049 in every cell, plus 3050–3099 in the 35 transition cells by the predeclared rule (`docs/phase2/STAGE2B_PROTOCOL.md`). Never used in Phase 1. The reserved validation sets are untouched |
| Simulator | CPU Gymnasium (primary); MJX for the cross-check |
| Code | `experiments/phase2/` (actuator, verification, sweep, analysis, fall analysis, media); MJX filter in `experiments/mjx/telos_humanoid_mjx.py` |

Humanoid-v5 has no ankle actuators. The joint groups used here are abdomen (3), hips (6), knees (2) and arms (6).

## 3. Stage 2A: the actuator model and its verification

**Model.** For each motor, τ·da/dt = u − a, with τ = 1/(2π·fc).
- The command u is held for the 5 substeps of a policy step.
- Exact state update per 3 ms substep: a[k+1] = a[k] + α·(u − a[k]), where α = 1 − e^(−h/τ).
- MuJoCo applies one constant actuator force per substep, so a single value must be chosen for each substep. We use the **exact mean of the continuous activation over the substep**: a_mean = u + (a[k] − u)·(τ/h)(1 − e^(−h/τ)) (the "interval mean"). The force impulse delivered per substep then equals the continuous filter's.
- The joint torque is gear × a_mean, through the unchanged transmission.

**Why the interval mean.** MuJoCo's native `filterexact` applies either the end-of-substep value (`actearly="true"`) or the start-of-substep value (`actearly="false"`).
- We replayed the same command sequence against a reference that is 100x finer: a 0.03 ms step, where that choice no longer matters.
- After one policy step, the joint-angle RMS error was:
  - end value: 2.7e-3 rad;
  - start value: 2.6e-3 rad;
  - native RK4 with `actearly` on: 4.6e-3 rad; with `actearly` off: 4.1e-4 rad;
  - interval mean: **9.5e-5 rad**.
- The floor from the time step alone is 7e-6 rad after one step. Later it is about 1e-3 rad once contacts begin.
- The end and start values are biased by about ±1.5 ms. That is a lead and a lag of half a physics step, which shows as a phase of −35° and −57° at fc = 20 Hz instead of −45°.
- The interval mean has no timing bias.

| Test (criterion fixed beforehand) | Result |
|---|---|
| V1 step response, 12 cutoffs: state and applied value vs analytical (< 1e-9) | max error 2.8e-16; native `filterexact` (Euler, `actearly` 1) vs state 2.8e-16. **Pass** |
| V2 frequency response, measured with 333 Hz sine commands vs discrete theory (< 1e-6) | max error 2.6e-7. **Pass**. Phase at fc = −45.0° at every cutoff |
| V2 −3 dB point vs fc (draft-plan criterion: within 1%) | within 1% for fc ≤ 12 Hz (−0.02% to −0.84%); −1.3% at 15, −2.3% at 20, −4.9% at 30, −8.2% at 40 Hz. Averaging over a 3 ms step attenuates slightly near the 167 Hz physics Nyquist frequency. Reported, not hidden |
| V3 fc = ∞ reproduces Humanoid-v5 bit for bit (3 full episodes, both code paths) | identical observations, rewards and terminations. **Pass** |
| V4 reward uses the commanded action | error 0.0. **Pass** |
| V5 native `filterexact` (open-loop replay, 100 policy steps) | Euler: end value = `actearly` 1 to 1.1e-13; start value = `actearly` 0 to 6.2e-14. **Pass**. RK4 differs by design (MuJoCo integrates the activation inside the RK4 stages) |
| V6 no extra delay: first 3 ms after a command step | applies the exact continuous mean (e.g. 0.0109 of a 0.2 step at 6 Hz); native `actearly` 0 applies 0. **Pass** |
| V7 actuator force = applied activation (gain 1); torque = gear × activation | error 0.0. **Pass** |
| MJX filter unit check (activation after 10 steps vs closed form) | error ≤ 1.5e-8 (float32). **Pass** |
| CPU vs MJX, reference policy, 50 seeds, 7 cutoffs (criterion: survival ±5 points, speed ±0.05 m/s per cell) | **Fails in 3 of 7 cells.** Matches at ∞, 20, 12 and 6 Hz. Misses at 15 Hz (80% CPU vs 94% MJX), 10 Hz (40% vs 24%) and 8 Hz (2% vs 10%), with no consistent direction. f_c50 agrees: 10.8 Hz CPU vs 11.1 Hz MJX. See below |

**CPU vs MJX failure analysis.**
- **Symptom.** In the steep part of the curve, 3 of 7 cells differ by more than 5 points on 50 seeds, and per-seed outcomes agree in only 48–74% of episodes there.
- **Hypotheses:** (1) a filter bug; (2) a systematic robustness difference between the simulators; (3) near-threshold outcomes are chaotic, so any tiny numerical difference flips them.
- **Follow-up.** The three failing cells were extended to 100 seeds in MJX, and compared with 100 CPU seeds:

| Cutoff | CPU, 100 seeds | MJX, 100 seeds |
|---|---|---|
| 15 Hz | 87% | 94% |
| 10 Hz | 46% | 31% |
| 8 Hz | 3% | 8% |

- **Noise-floor test.** On the CPU alone, at 10 Hz and the same 100 start states, adding a 1e-8 nudge to the initial state gave 29%, 30%, 31%, 33% and 36% survival in five repeats, against 46% without the nudge. The MJX value of 31% sits inside that spread. The unperturbed CPU run was a high draw.
- **Conclusion:** mostly (3). The MJX unit check and the matching nominal cells rule out (1). No consistent direction is seen (MJX higher at 15 and 8 Hz, lower at 10 Hz), so there is no evidence for (2), though small differences of a few points cannot be excluded.
- **Consequences:**
  - The CPU sweep stays the primary result, but its single-run values near the threshold carry about ±10 points of numerical luck on top of seed sampling. The reported f_c50 intervals cover seed sampling only. For ours s0 the 10 Hz cell was on the high side, so its f_c50 of 10.4 Hz may be slightly optimistic.
  - Phase 3 comparisons must be large compared with this noise, or use repeated runs.
  - The preset ±5-point criterion was tighter than the noise floor allows. It is recorded as failed, not relaxed.

**Sampling rates.** Physics runs at 333 Hz (Nyquist 167 Hz). The policy updates at 66.7 Hz (Nyquist 33.3 Hz).
- Every cutoff above 33 Hz (40 Hz) lies beyond what the policy can command anyway. There, the filter mostly smooths the 15 ms command steps.
- E028's preliminary model filtered at the 15 ms policy rate with backward Euler. Its response flattens toward the policy Nyquist frequency (dashed lines in Figure 2). The new model replaces it.

![Step response at 20, 6 and 2 Hz: continuous curve, our interval mean, and MuJoCo's two native timing choices](../figures/p2_step_response.png)

![Frequency response: measured points on the discrete theory, continuous filter, policy and physics Nyquist frequencies](../figures/p2_bode.png)

![Oscilloscope view: commanded vs realized torque at the right hip and knee of the reference policy, nominal and at 20, 6 and 3 Hz](../figures/p2_oscilloscope_policy.png)

## 4. Stage 2B: how walking degrades

![Survival and survivor speed vs actuator bandwidth for the six frozen policies](../figures/p2_degradation_curves.png)

| Policy | Nominal survival | f_c90 (Hz) | f_c50 (Hz) [95% CI, evaluation seeds] | Monotonic |
|---|---|---|---|---|
| ours s0 (reference) | 100% | 16.2 | **10.4** [9.8, 11.1] | yes |
| ours s1 | 100% | 11.9 | **9.1** [8.7, 9.5] | no (98% at 40 Hz, 100% at 30 Hz) |
| ours s2 | 94% | 40 | **14.9** [14.0, 16.0] | yes |
| SB3 s0 | 96% | 26.6 | **9.6** [9.3, 10.3] | yes |
| SB3 s1 | 100% | 10.8 | **7.2** [7.0, 7.5] | yes |
| ours, no fixes (base s0) | 55% | 28.0 | **16.8** [16.3, 17.3] | no: 55% nominal, 91% at 30 Hz |

![f_c50 per policy with 95% bootstrap intervals over evaluation seeds](../figures/p2_fc50.png)

**Findings:**
- **There is a sharp transition between about 20 and 6 Hz for every policy.** At 6 Hz the best policy (SB3 s1) survives 16% of episodes. At 4 Hz and below, none survive.
- **Training-seed variability dominates.** Our three seeds give f_c50 of 9.1, 10.4 and 14.9 Hz (mean 11.5). The two SB3 seeds give 9.6 and 7.2 Hz (mean 8.4).
  - Each policy's own evaluation-seed interval is ±0.4–1.0 Hz, so the differences between training seeds are real for these policies.
  - With 3 and 2 training seeds, we make no claim that our training recipe is more or less robust than SB3's.
- **Mild filtering can help a shaky policy.** The Phase 1 policy without the fixes survives 55% with ideal actuators but 87–91% at 30–40 Hz. Smoothing its saturated, bang-bang commands apparently stabilizes it until about 20 Hz. This is why no monotonic relationship was forced.
- **Survivors slow down gradually.** Ours s0 goes from 1.20 m/s nominal to 1.01 m/s at 8 Hz, and SB3 s1 from 1.47 to 1.08 m/s at 5 Hz.

## 5. Stage 2C: why it fails

The 33 finite-cutoff transition cells were re-run with full traces: 3,300 episodes, all with the same outcome as in the sweep. Evidence below is correlational.

![Fall-aligned tracking error, saturation and torso height over the last 2 s before termination](../figures/p2_falls_aligned.png)

| Question | Evidence | Reading |
|---|---|---|
| Startup or mid-walk? | 1,434 falls: 9% before 2 s, 37% at 2–5 s, 54% after 5 s; median 5.4 s | **Mid-walk.** The warm-start diagnostic was not triggered (rule: run it if more than 50% of falls happen before 2 s) |
| Saturation | Last 2 s before a fall: command saturation 49–61% vs 17–39% in survivors' matched windows, in every cell. Fall-aligned, it climbs over about 1.5 s to 86–98% while realized activation reaches only 45–75%. In ours, torso height is still above 1.15 m 0.5 s before termination | Saturation build-up **precedes** the collapse. One possible mechanism: corrections escalate faster than the lagged actuator can deliver them, until even full command cannot recover. The build-up could also be the policy reacting to an imbalance that started earlier |
| Tracking error per group | Higher in fallers' last 2 s in every cell (e.g. ours s0 at 10 Hz: 0.238 vs 0.216). In ours, hips and arms rise most before falls. In SB3, arms rise while hips and knees stay flat | Consistent with less corrective authority. The effect is small, and the group pattern differs between families |
| Command frequency content | Power share above fc: fallers 0.18–0.38 vs survivors 0.11–0.38 (slightly higher). Above 5 Hz: fallers lower (0.38–0.66 vs 0.38–0.86). First 2 s: no difference. Across policies, nominal share above 5 Hz vs f_c50: ρ = 0.20 | **The jitter hypothesis is not supported** as an explanation of who falls. Pre-fall commands are dominated by saturated, slower swings |
| Across policies | Nominal command saturation vs f_c50: ρ = 0.71. Nominal survival vs f_c50: ρ = −0.83 (n = 6) | Policies that already lean on saturated commands, or are less stable with ideal actuators, tolerate less lag. That is weak evidence with 6 points |

**The dropped diagnostic.** Pre-smoothing the policy's own commands was dropped, because it adds a second dynamic constraint and would not isolate vibration (D012 condition 8).

![A fall at 10 Hz (reference policy, start state 3005), the last 1.4 s](../figures/p2_fall_filmstrip_10hz.png)

![Fall times and the frequency-content comparison](../figures/p2_falls_times_hf.png)

## 6. Deferred experiments: pure delay and joint groups

Run after the core results were reviewed (D012 condition 10): 4,800 more episodes, dev seeds 3000–3049, CPU, same policies, no training.

![Survival under pure command delay, and with one joint group slowed to 6 Hz](../figures/p2_delay_and_groups.png)

**Pure delay** (the command reaches the motors late, with no filtering; steps of 3 ms):

| Delay | 0–3 ms | 6 ms | 9 ms | 15 ms | 30 ms and more |
|---|---|---|---|---|---|
| Survival across the 5 fixed-setup policies | 92–100% | 84–100% | 66–100% | 8–84% | 0% |

- The break point is about 9–15 ms of delay for most policies; SB3 s1 holds 84% at 15 ms.
- A 10 Hz motor lags a slow input by about τ = 16 ms. So the two failure points are of the same order. That is a comparison of timescales, not a test that delay is the mechanism.
- The Phase 1 policy without fixes again does better with a little delay (64% at 0 ms, 84% at 6 ms), as it did with mild filtering.

**One joint group slowed, the others ideal** (survival at 6 Hz; policies ours s0, s1, s2, SB3 s0, s1, base s0):

| Group | Motors | Survival at 6 Hz | Survival at 10 Hz |
|---|---|---|---|
| hips | 6 | 0, 6, 0, 0, 0, 0% | 8, 62, 0, 14, 0, 0% |
| abdomen | 3 | 16, 32, 62, 94, 92, 4% | 78, 66, 84, 86, 96, 30% |
| knees | 2 | 74, 96, 88, 34, 94, 2% | 94, 98, 96, 58, 96, 22% |
| arms | 6 | 98, 100, 100, 100, 100, 70% | 100, 100, 96, 98, 100, 74% |

- **The hips are the critical group.** Slowing only the hips reproduces almost the whole failure.
- Arms hardly matter, except for the policy without fixes.
- The groups differ in size, so this is not a per-motor ranking. It does not say how the joints interact when slowed together.
- This changes the reading of Section 5: its "hips and arms rise before falls" pattern is about tracking error. The arm part does not translate into importance.

## 7. Due-diligence checks

| Check | Result |
|---|---|
| Reset: filter state must not carry over between episodes | A reused environment and a fresh one give identical episodes (same survival, length and speed). The first substep starts from a = 0. MJX auto-reset replaces the whole carried state, including the filter state |
| Warm start (activation = first command) vs a = 0, ours s0 and SB3 s0 at 15, 10, 8, 6 Hz, 50 seeds | Survival changes by −6 to +4 points. Individual outcomes change in up to 56% of seeds (the near-threshold noise). Startup choice does not drive the results |
| Seed sensitivity: first 50 vs second 50 seeds in the 35 transition cells | Mean difference 6 points, 3 cells above 14 points, largest 30 points (ours s2 at 15 Hz). Single 50-seed cells near the drop should not be read to better than about ±15 points; thresholds with 100 seeds and bootstrap intervals are the reliable quantity |
| Saturation threshold 90%, 95%, 99% of full scale | The level changes a lot (ours s0 nominal: 48%, 20%, 0%), the ordering does not: the policy without fixes is the most saturated at every threshold, and realized activation saturates less than the command under filtering |
| Trace artifacts | Each command is held 15 ms and the filter runs at 3 ms. Cost of transport and tracking measures are sampled at the policy rate or substep rate as listed in the raw-data index; frequency-content figures of short (fallen) episodes have coarser resolution than of full ones, so the fall comparison uses matched 2 s windows |
| CPU vs MJX | See section 3 and the noise-floor test below |

**Noise floor near the threshold.** Running the CPU twice on the same 100 start states, once with a 1e-8 nudge, flipped 15% of outcomes at 15 Hz, 52% at 10 Hz and 4% at 8 Hz. So an individual episode near the threshold is close to a coin toss, and only rates over many episodes are meaningful (section 3).

## 8. Limitations

- **Zero-shot only.** These are policies trained with ideal actuators. Whether slow actuators can be learned is a Phase 3 question. Failure here says nothing about physical feasibility.
- **Activation starts at 0.** Every episode begins with the actuators at rest. Startup falls are rare (9%), so this choice does not drive the results.
- **One cross-check simulator, one policy.** MJX was checked for the reference policy at 4 cutoffs. The sweep itself is CPU-only.
- **Few training seeds.** With 3 and 2 seeds per recipe, no comparison between training recipes can be made.
- **Correlation, not causation.** The mechanism findings show association. A causal test would need interventions, for example retraining with saturation penalties, which is Phase 3 material.
- **The 30–40 Hz cells sit at or beyond the policy Nyquist frequency (33.3 Hz).** There the filter mainly smooths command steps. The −3 dB point at 40 Hz is 8% below fc, because the force is averaged over each 3 ms step.

## 9. Compute

| Job | Device | Wall time |
|---|---|---|
| 2A CPU verification (V1–V7, figures) | CPU | 7 s per run |
| 2A timing check vs the 100x finer reference | CPU | ~3 min |
| 2A MJX unit check + CPU vs MJX (4 cells × 50 seeds) | RTX 2080 SUPER (WSL) + CPU | 0.78 h GPU (7 cells × 6–7.5 min; run one at a time) |
| 2B sweep, 50 seeds (3,900 episodes) | CPU, 4 workers | 346 s |
| 2B added seeds (1,750 episodes) | CPU, 4 workers | 206 s |
| 2C traced re-runs (3,300 episodes) + analysis | CPU, 4 workers | 376 s |
| Media (2 videos, filmstrip) | CPU | ~1 min |

No training was run. GPU use was limited to the MJX cross-check.

## 10. Where everything is

- **Plan:** `docs/phase2/PLAN_v1_draft.md` (draft) and `PLAN_v2_approved.md` (D012 conditions); `STAGE2B_PROTOCOL.md` (fixed before the sweep).
- **Code:** `experiments/phase2/actuator.py`, `verify_actuator.py`, `timing_vs_fine_reference.py`, `mjx_filter_unit.py`, `compare_cpu_mjx.py`, `sweep.py`, `analyze_sweep.py`, `fall_analysis.py`, `phase2_media.py`; MJX filter in `experiments/mjx/telos_humanoid_mjx.py` (`fc=`) and `evaluate_mjx.py --fc`.
- **Raw data:** `results/phase2/verification/`, `results/phase2/sweep/` (every episode's metrics, `summary.json`, `rule_cells.json`), `results/phase2/falls/fall_analysis.json`; index in `docs/phase2/raw_data/README.md`.
- **Figures and videos:** `docs/phase2/figures/`, `docs/phase2/videos/` (`ladder_ref_policy_seed3000.mp4`, `same_10hz_success_vs_failure.mp4`), `docs/phase2/media_manifest.json`.
- **Log:** EXPERIMENT_LOG entries E031 (2A), E032 (2B) and E033 (2C); COMPUTE_LOG rows.

## 11. What this means for Phase 3

1. **A clear target band.** The frozen policies lose walking between about 20 and 6 Hz, so the bandwidth distribution for training should cover roughly 4–30 Hz. Held-out conditions can come from inside and outside that band (for example 5 and 25 Hz) with untouched seeds.
2. **Saturation is the best-supported warning sign.** Phase 3 should log saturation and tracking error during training. A robust policy would be expected to keep both near survivor levels at low bandwidth.
3. **Training-seed spread is large.** Phase 3 comparisons need at least 3 training seeds per condition, with evaluation-seed and training-seed uncertainty reported separately, as done here.
4. **Stage 2D moves to Phase 3:** training with a fixed filter in the loop, as a reference for what can be learned at a given bandwidth.
5. **Hips first.** The joint-group sweep shows the hips dominate. A Phase 3 study could ask whether training needs slow hips only.

## 12. Lessons learned

**What went well**
- Writing the test criteria and sweep protocol before running anything. It made the one failed check visible instead of negotiable.
- Verifying the actuator model against three references (the analytical formula, MuJoCo's own filter, a 100x finer simulation). Each caught something the others could not.
- Keeping every episode's raw record. Later questions (seed halves, noise, faller comparisons) needed no new design.

**What did not go well, and bugs**

| Problem | How it showed | Fix |
|---|---|---|
| Humanoid-v5 computes its control cost from the simulator's motor signal, not from the action. The filter silently changed the reward | A verification test failed with an error of 0.18 | Write the commanded action back after each step |
| Both of MuJoCo's native timing options are half a physics step (1.5 ms) off | Phase at the cutoff was −35° or −57° instead of −45° | Apply the exact average over each step |
| The first timing reference was too coarse to decide between options | Ambiguous results | A reference 100x finer |
| CPU and GPU did not agree cell by cell near the breaking point | 3 of 7 cells outside ±5 points | Noise test: near the threshold, a 1e-8 nudge changes outcomes. Recorded as a failed criterion; it was set tighter than the noise allows |
| One unperturbed CPU run at 10 Hz was a lucky draw (46% vs 29–36% in repeats) | Looked like a CPU/GPU difference | Repeat before interpreting a single run near the threshold |
| The PDF footer said "Phase 1" | Seen on a page check | Footer now follows the report title |
| Work stopped after the approved stages and waited for review, leaving the machine idle | Michael pointed it out | Standing rule: keep working, ask only for very long runs or a change of question |

**To revisit**
- Why the Phase 1 policy without fixes does better with mild filtering or delay.
- Whether slowing only the hips during training is enough.
- A causal test of the saturation explanation.
