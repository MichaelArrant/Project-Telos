# Phase 3 - Robust learning

[Project home](../../README.md) | [Previous: Phase 2](../phase2/README.md) | [Next: Phase 4](../phase4/README.md)

**Status: complete, including the five-seed follow-up (E3).**

**Question:** Can training with non-ideal actuator bandwidth improve walking robustness without sacrificing nominal performance?

**Answer:** Randomized training improved robustness to the type of lag it encountered in training. The 3-200 Hz recipe lowered the survival-based cutoff in all five matched seed pairs, and improved combined walking success for four seeds in the 4-8 Hz band. Nominal performance still varies; no method meets the cost bar on every seed.

![Five-seed follow-up: survival threshold, combined walking success and nominal survival](figures/p3_followup_e3_seeds.png)

*Measured E3 results: 18 policies, 22 bandwidth conditions and 100 fresh start states per cell. Training seeds, rather than episodes, are the units for uncertainty about learning.*

## Method and results

SAC training uses the same task and prescribed training budget while varying actuator bandwidth. Compared recipes include ideal motors, fixed bandwidth, random 3-30 Hz, random 3-200 Hz and random 3-200 Hz with 25% ideal episodes.

- At 4-8 Hz, 3-200 Hz policies average about 59% combined walking success, versus about 0% for matched ideal-trained policies.
- One randomized seed survives but walks too slowly (about 0.65 m/s in the lagged band); survival alone overstates that policy.
- The two-sided sign-flip p-value for the five matched survival-cutoff pairs is 0.0625; no significance at 0.05 is claimed.
- A fixed-6 Hz experiment passed the 80% survival threshold on one seed and failed on another. Motor-sensor substitution was not consistently supported across seeds.

![Walking success by test bandwidth for policies trained with ideal and randomized actuators](../assets/readme/phase3_walking_success.png)

*Each pair compares the five independently trained policies per method at the same test bandwidth, with 100 evaluation starts per policy. Walking success requires remaining upright for 15 seconds and averaging at least 1 m/s forward speed. At 6 Hz, randomized training achieved 68.6% versus 0% for ideal-actuator training.*

## Explore the evidence

| Resource | Link |
|---|---|
| Technical report | [PDF](report/Phase3_Report.pdf) / [Markdown](report/Phase3_Report.md) |
| Follow-up E1-E4 and limitations | [Follow-up write-up](FOLLOWUP_2026-12-24.md) / [Frozen follow-up protocol](../plans/2026-12-24_followup_protocol.md) |
| Study guide | [PDF](study_guide/Telos_Phase3_Study_Guide.pdf) / [Lesson index](study_guide/README.md) |
| Protocol and data | [Plan and amendments](PLAN.md) / [Validation protocol](VALIDATION_P3.md) / [Raw data index](raw_data/README.md) / [Follow-up results](../../results/followup/) |
| Figures and code | [Phase 3 figures](figures/) / [Follow-up experiments](../../experiments/followup/) / [6 Hz illustrative comparison](../phase4/videos/locomotion_6hz_comparison.mp4) |

The final transfer tests use new fault types and fresh start states in [Phase 4](../phase4/README.md).
