# Phase 4 - Held-out validation

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Previous: Phase 3](../phase3/README.md) | [Next: Phase 5](../phase5/README.md)

**Status: complete (Dec 27, 2026).**

**Question:** Does the benefit of bandwidth-randomized training extend to new actuator faults, and what does it cost under ideal conditions?

**Answer:** The improvement for slow motors replicated in Phase 3. Transfer to pure delay and single slow joint groups is **inconclusive** under the prespecified walking-success rule.

![Held-out delay and slow joint group results](figures/p4_held_out.png)

*Measured results with 100 fresh start states per cell; the report distinguishes all training seeds from the prespecified judged seed pairs.*

## Method and findings

15 frozen policies (five training seeds each of three training conditions, matched training steps), evaluated on ideal actuation, pure delay and one slow joint group at a time. The primary metric is survival for 15 s and mean forward speed of at least 1 m/s.

- Pure command delay (a command arrives late rather than gradually taking effect): +39 percentage points on average across four judged seed pairs, with gains in three pairs and a loss in one; the verdict is inconclusive. The fifth pair was not judged because its ideal-trained policy already failed the walking-speed requirement under ideal actuation.
- One slow joint group at 6 Hz (hips, knees, abdomen or arms, with all other joints ideal): +18 points on average, below the prespecified 20-point mean requirement; inconclusive.
- The worst joint group varies by randomized policy. This motivates Phase 5 but does not establish the mechanism.
- Nominal-performance and training-seed variation remain important; see the [normal-walking trade-off and seed results](../phase3/README.md#nominal-performance-trade-off).

## Explore the evidence

| Resource | Link |
|---|---|
| Technical report | [PDF](report/Phase4_Report.pdf) / [Markdown](report/Phase4_Report.md) |
| Study guide | [26-slide PDF](study_guide/Telos_Phase4_Study_Guide.pdf) |
| Protocol and audit | [Original objectives audit](PHASE4_AUDIT.md) / [Frozen protocol](HELD_OUT_PROTOCOL.md) / [Phase 3 five-seed follow-up](../phase3/FOLLOWUP_2026-12-24.md) |
| Raw data | [All held-out episodes and summaries](../../results/phase4/held_out/) |
| Videos | [15 ms delay](videos/delay_15ms.mp4) / [Single slow group](videos/one_slow_group_6hz.mp4) / [Ideal-trained vs randomized at 6 Hz](videos/locomotion_6hz_comparison.mp4) |
| Code | [Sweep, analysis and plotting](../../experiments/phase5/) / [Reproduction](../REPRODUCIBILITY.md#phase-4) |

The 6 Hz clip is one episode per policy (training seed 0, start state 3000); it is not an aggregate result. E3 combined success at 6 Hz over 100 fresh start states was 0 / 0 / 0 / 0 / 0% for ideal-trained and 91 / 68 / 0 / 88 / 96% for 3-200 Hz policies (training seeds 0-4).
