# Phase 5 - Mixed actuator dynamics and mechanical constraints

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Previous: Phase 4](../phase4/README.md) | [Documentation](../README.md)

**Status: complete (5A–5C evaluation). No new policy training.**

**Question:** Do SAC policies trained under simplified actuator dynamics remain robust when joints have different bandwidths and the knees have hardware-inspired force, speed and lever-arm limitations?

The separate mechanical investigation was inspired in part by [Tesla's 2022 Optimus hardware presentation](https://www.youtube.com/watch?v=ODSJsviD_SU&t=2062s), including rotary and linear actuators and the knee linkage that changes how actuator force translates to joint torque. Telos uses simplified hardware-inspired models rather than replicating Optimus.

## Results

![Phase 5 final held-out evaluation](figures/p5c_final.png)

*Each marker is one training seed evaluated on 100 fresh starts. Hollow markers show the two policies that never reach the primary 1 m/s walking threshold; they are not judged where the frozen protocol excludes them.*

| Stage | Main finding |
|---|---|
| 5A — Heterogeneous bandwidths | Hip-only lag at 10 Hz reduces walking success to 0–2% for all four evaluable ideal-actuator-trained policies. H1 supported; hip flexion is the most sensitive axis in these tests. |
| 5B — Knee mechanics | Walking-angle matching outperforms peak-angle matching under half-torque constraints; the full-torque contrast is small. |
| 5C — Held-out validation | H2 at 10 Hz, H3 and H4 at 1 m/s are inconclusive under their preset rules. H2 at 6 Hz and H4 at 0.75 m/s are supported as secondary results. |

A mixed-joint retraining trigger was met, but not for the combined systems. Retraining requires separate approval. These are results for specific simulated policies and conditions, not a physical hardware design recommendation.

## Method

- 15 frozen policies; three training designs, five training seeds each. Walking success requires surviving 15 seconds and averaging at least 1 m/s.
- 5A: 73 configurations, 54,750 episodes. 5B: 80 valid configurations, 60,000 valid episodes. 5C: 18,600 episodes using fresh start states and the prespecified selection rules.
- Four 5B conditions (3,000 episodes) were invalidated after a contact-force reporting fault. The corrected repeats are used, and the invalid data are retained with labels. V11 covers the correction.
- V9, the original time-step verification, failed. A separately defined 20,800-episode comparison met the amended tolerance: the largest tested shift was 3.62 percentage points. This is not a universal numerical-accuracy guarantee.

![Knee mechanics comparison](figures/p5b_model.png)

*Analytical knee response model, not physical measurements or walking outcomes. The force–speed scale is matched, and mechanical power varies with the operating point.*

## Reports and study materials

| Resource | Link |
|---|---|
| Phase 5 technical report | [PDF](report/Phase5_Report.pdf) / [Markdown](report/Phase5_Report.md) |
| Study guide (47 slides) | [PDF](study_guide/Telos_Phase5_Study_Guide.pdf) |
| Project-wide technical report | [PDF](report/Telos_Technical_Report.pdf) / [Markdown](report/Telos_Technical_Report.md) |
| Frozen protocol and amendments | [Protocol](PROTOCOL.md) |
| Numerical checks | [Time-step comparison](TIMESTEP_CHECK.md) / [Verification records](../../results/phase5/verification/) |
| Raw episode evidence and summaries | [5A](../../results/phase5/5a/) / [5B](../../results/phase5/5b/) / [5C](../../results/phase5/5c/) |
| Implementation and independent audit | [Scripts](../../experiments/phase5/) / [Saved-results audit](../../experiments/phase5/audit_saved_results.py) / [Publication review](PUBLICATION_REVIEW.md) |
| Figures and videos | [Visual gallery](../VISUALS.md#phase-5---mixed-actuator-dynamics) / [All figures](figures/) |

## Representative videos

- [Slow versus fast hips at 10 Hz](videos/hips_slow_vs_hips_fast_10hz.mp4)
- [Three knee drives at half torque](videos/linear_knees_half_torque.mp4)
- [One joint group versus all joints slow at 6 Hz](videos/one_group_vs_all_slow_6hz.mp4)
- [Narrated project summary](videos/telos_summary_narrated.mp4) / [captions](videos/telos_summary_narrated.srt)

Video examples illustrate behavior; the episode records and preset verdicts determine research conclusions.
