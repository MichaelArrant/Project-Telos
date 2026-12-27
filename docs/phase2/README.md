# Phase 2 - Actuator dynamics

[Project home](../../README.md) | [Previous: Phase 1](../phase1/README.md) | [Next: Phase 3](../phase3/README.md)

**Status: complete.**

**Question:** How does finite actuator bandwidth degrade the locomotion of a previously trained policy?

**Answer:** All six frozen policies become unreliable as bandwidth drops. Their estimated 50%-survival bandwidths range from roughly 7 to 17 Hz; slowing only the hip motors strongly affects ideal-trained policies.

![Survival and walking speed versus actuator cutoff](figures/p2_degradation_curves.png)

*Measured simulation results; curves are policy-specific, not hardware tolerances.*

## Method and observations

A verified first-order actuator lag is inserted at the 3 ms physics step while the policy continues choosing actions at its original rate. Stages 2A-2C preserve the original reward and frozen weights. Subsequent sweeps examine pure command delay, individual joint groups and failures.

![Example of a fall under 10 Hz actuator bandwidth](figures/p2_fall_filmstrip_10hz.png)

*One simulated episode. Motor-command saturation increases before failures, but the association does not prove causation. The cross-simulator check near the failure threshold also exposed numerical and sampling sensitivity.*

## Explore the evidence

| Resource | Link |
|---|---|
| Technical report | [PDF](report/Phase2_Report.pdf) / [Markdown](report/Phase2_Report.md) |
| Study guide | [PDF](study_guide/Telos_Phase2_Study_Guide.pdf) / [Lesson index](study_guide/README.md) |
| Protocols and decisions | [Original draft](PLAN_v1_draft.md) / [Approved plan](PLAN_v2_approved.md) / [Frozen sweep](STAGE2B_PROTOCOL.md) |
| Visuals | [Bandwidth ladder MP4](videos/ladder_ref_policy_seed3000.mp4) / [Success vs failure at 10 Hz MP4](videos/same_10hz_success_vs_failure.mp4) / [Figures](figures/) / [Media manifest](media_manifest.json) |
| Data and code | [Raw data index](raw_data/README.md) / [Results](../../results/phase2/) / [CPU experiments](../../experiments/phase2/) / [MJX model](../../experiments/mjx/telos_humanoid_mjx.py) |

Training under the filter is deliberately separated into [Phase 3](../phase3/README.md).
