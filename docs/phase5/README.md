# Phase 5 - Mixed actuator dynamics and mechanical constraints

[Project home](../../README.md) | [Previous: Phase 4](../phase4/README.md) | [Documentation](../README.md)

**Status: in progress. No completed experimental sweep results are presented here.**

**Question:** Do SAC policies trained under simplified actuator dynamics remain robust when joints have different bandwidths and the knees have hardware-inspired force, speed and lever-arm limitations?

![Generic linear crank knee illustration](study_guide/figures/d_crank.png)

*Conceptual actuator-transmission model, not a physical Tesla Optimus knee or simulation result.*

## Planned investigation

| Stage | Research objective |
|---|---|
| 5A | Determine the effects of unequal joint-group bandwidths and identify policy-specific weak groups. |
| 5B | Compare constant-lever-arm and angle-dependent knee actuation under matched force-speed constraints. |
| 5C | Evaluate how the existing frozen SAC policies generalize to the combined constraints. Any retraining requires separate approval. |

The robot, primary RL algorithm, reward and core walking metric are unchanged. Phase 5 isolates mechanics at the knees and heterogeneous response across joint groups; it does not model a complete physical motor, electrical drive or specific commercial robot.

![Planned knee actuator model response](figures/p5b_model.png)

*Model prediction from the proposed equations, not experimental walking performance.*

## Evidence and protocol

- [Frozen Phase 5 protocol](PROTOCOL.md) - hypotheses, parameter assumptions, matching methods, checks, acceptance criteria and amendments.
- [Implementation and verification scripts](../../experiments/phase5/) and [verification records](../../results/phase5/verification/).
- [Current outline Rev. 0.5](../Project_Telos_Outline_Rev_0.5.pdf) and [Phase 4 motivation](../phase4/report/Phase4_Report.md).

Numerical verification is ongoing. Final reports, completed study materials and evaluation evidence will be linked here when available.
