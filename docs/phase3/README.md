# Phase 3: Robust learning

**Status:** in progress. Plan and acceptance criteria: [PLAN.md](PLAN.md). Data: [raw_data/](raw_data/README.md). Results and lessons learned: [report](report/Phase3_Report.md).

![Rounds 1 and 2: survival and speed by test bandwidth](figures/p3_round2_curves.png)

**Goal (outline objective O3):** use evidence from Phases 1–2 to select a robust training strategy, initially dynamics randomization over actuator bandwidth, and train SAC under the modeled constraints.

**Hypothesis H2:** exposure to constrained dynamics during training can improve robustness. The effect may depend on how severe the training conditions are.
