# Phase 3 - Robust learning

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Previous: Phase 2](../phase2/README.md) | [Next: Phase 4](../phase4/README.md)

**Status: complete, including the five-seed follow-up (E3).**

**Question:** Can training with non-ideal actuator bandwidth improve walking robustness without sacrificing nominal performance?

**Answer:** Randomized training improved robustness to the type of lag it encountered in training. The 3-200 Hz recipe lowered the survival-based cutoff in all five matched seed pairs, and improved combined walking success for four seeds in the 4-8 Hz band. Nominal performance still varies; no method meets the cost bar on every seed.

![Five-seed follow-up: survival threshold, combined walking success and nominal survival](figures/p3_followup_e3_seeds.png)

*Measured E3 results: 18 policies, 22 bandwidth conditions and 100 fresh start states per cell. Training seeds, rather than episodes, are the units for uncertainty about learning.*

## Method and results

SAC training uses the same task and prescribed training budget while varying actuator bandwidth. Compared recipes include ideal motors, fixed bandwidth, random 3-30 Hz, random 3-200 Hz and random 3-200 Hz with 25% ideal episodes.

- The two-sided sign-flip p-value for the five matched survival-cutoff pairs is 0.0625; no significance at 0.05 is claimed.
- A fixed-6 Hz experiment passed the 80% survival threshold on one seed and failed on another. Motor-sensor substitution was not consistently supported across seeds.

### Five-seed walking-success comparison

**What we tested:** Five independent SAC training runs per group (10 total), using the same training budget.

| Training method | Motor behavior during training |
|---|---|
| Ideal actuator training | No actuator lag |
| Randomized bandwidth training | At the start of each episode, all 17 actuators share a randomly selected bandwidth between 3 and 200 Hz. |

After training, we tested both groups at 4, 5, 6 and 8 Hz, with 100 attempts per bandwidth (400 per policy). A successful attempt means the robot **does not fall within 15 seconds and averages at least 1 m/s forward speed**.

**What we found:** Across those conditions, walking success averaged **59.1% with randomized training versus 0.1% with ideal-actuator training.**

| Independent training run | Trained with ideal actuators | Trained with randomized bandwidth |
|---|---:|---:|
| Run 1 | 0.5% | 80.8% |
| Run 2 | 0% | 54.3% |
| Run 3 | 0% | 0% |
| Run 4 | 0% | 80.8% |
| Run 5 | 0% | 79.8% |
| **Average** | **0.1%** | **59.1%** |

*Each row represents two independently trained policies. The percentages show how many of each policy's 400 walking attempts succeeded.*

**Why did randomized Run 3 score 0%?** The robot often stayed upright, but averaged only about 0.65 m/s under these motor limitations, below our 1 m/s requirement. We have not established why that training run learned a slower walking pattern.

Five independent training runs per method are a small sample.

![Walking success by test bandwidth for policies trained with ideal and randomized actuators](../assets/readme/phase3_walking_success.png)

*Each pair compares the five independently trained policies per method at the same test bandwidth, with 100 evaluation starts per policy. Walking success requires remaining upright for 15 seconds and averaging at least 1 m/s forward speed. At 6 Hz, randomized training achieved 68.6% versus 0% for ideal-actuator training.*

## Nominal performance trade-off

Our goal was not simply to keep the robot upright, but to preserve its ability to walk when all actuators work normally. Under ideal actuation, our target was at least 95% survival and an average walking speed of at least 1 m/s.

Only two of five controllers trained with 3–200 Hz randomized bandwidth met both of those requirements with ideal actuators, compared with three of five ideal-trained controllers. None of the training designs met both requirements on every independent training run.

This is an important limitation: training with slow actuators improved performance under lag, but did not reliably preserve normal walking performance. Further improvement would need additional research, rather than simply declaring the new training method superior.

[Performance analysis and limitations](FOLLOWUP_2026-12-24.md#e1-survival-overstates-walking-for-several-policies) | [Phase 4 report](../phase4/report/Phase4_Report.md).

## Representative 6 Hz comparison

[Watch the matched 6 Hz comparison](../VISUALS.md#robustness-at-6-hz---representative-comparison).

**Why does the right robot still look awkward?** Although it walks without falling, its posture is hunched and its arms move unnaturally. The training reward encourages forward speed and staying upright, with penalties for control effort and contact forces; it does not explicitly require human-like posture or smooth movement. The learned gait (walking pattern) meets our walking criteria, but it is not a realistic human gait. We have not established the exact cause of this particular posture.

## Explore the evidence

| Resource | Link |
|---|---|
| Technical report | [PDF](report/Phase3_Report.pdf) / [Markdown](report/Phase3_Report.md) |
| Follow-up E1-E4 and limitations | [Follow-up write-up](FOLLOWUP_2026-12-24.md) / [Frozen follow-up protocol](../plans/2026-12-24_followup_protocol.md) |
| Study guide | [PDF](study_guide/Telos_Phase3_Study_Guide.pdf) / [Lesson index](study_guide/README.md) |
| Protocol and data | [Plan and amendments](PLAN.md) / [Validation protocol](VALIDATION_P3.md) / [Raw data index](raw_data/README.md) / [Follow-up results](../../results/followup/) |
| Figures and code | [Phase 3 figures](figures/) / [Follow-up experiments](../../experiments/followup/) / [6 Hz illustrative comparison](../phase4/videos/locomotion_6hz_comparison.mp4) |

The final transfer tests use new fault types and fresh start states in [Phase 4](../phase4/README.md).
