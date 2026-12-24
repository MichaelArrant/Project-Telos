# Phase 3: Robust learning

To learn this phase from the beginning, use the [study guide](study_guide/Telos_Phase3_Study_Guide.pdf) ([about it](study_guide/README.md)).

**Status:** experiments finished and reported (Dec 24, 2026); awaiting review. Plan and acceptance criteria: [PLAN.md](PLAN.md). Data: [raw_data/](raw_data/README.md). Results and lessons learned: [report (PDF)](report/Phase3_Report.pdf). Validation protocol: [VALIDATION_P3.md](VALIDATION_P3.md).

![Survival and speed by test bandwidth, fresh seeds](figures/p3_final_curves.png)

**Goal (outline objective O3):** use evidence from Phases 1–2 to select a robust training strategy, initially dynamics randomization over actuator bandwidth, and train SAC under the modeled constraints.

**Hypothesis H2:** exposure to constrained dynamics during training can improve robustness. The effect may depend on how severe the training conditions are.
