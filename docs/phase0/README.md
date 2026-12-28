# Phase 0 - Mathematical foundations

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Documentation](../README.md) | [Next: Phase 1](../phase1/README.md)

**Status: study in progress.** This is the continuing learning track, not a completed experiment.

## What are we learning?

The mathematics behind Soft Actor-Critic (SAC), the algorithm used in Telos, and the control-system concepts needed to understand actuator constraints.

![Conceptual reinforcement learning feedback loop, from the Phase 1 study guide](../phase1/study_guide/figures/d_loop.png)

*Educational diagram, not a measured result.*

| Section | Scope | Progress |
|---|---|---|
| 1 | Maximum-entropy RL, expectation, temperature, soft maximum, on/off-policy learning | Taught; conceptual review in progress |
| 2 | Replay, soft Bellman targets, twin critics, target networks, Gaussian policy, reparameterization, tanh log-density correction and temperature loss | Taught; review in progress |
| 3 | One complete numerical SAC training iteration | Planned after review |
| 4 | Robotics, control theory, physical actuator dynamics, bandwidth and literature | Planned formal study |

## Study resources

- [Original SAC study guide (24-page PDF)](Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf) - derivations, worked examples, notation and review checklist.
- [Study progress and next steps](STUDY_PROGRESS.md) - coverage, quiz findings and conceptual gaps. See this document for the current study checkpoint (Section 1.5, hard vs. soft maximum, as of the existing record).
- [SAC math tests](../../tests/test_sac_math.py), [JAX implementation](../../src/telos_sac/), [Phase 1 report](../phase1/report/Phase1_Report.pdf).
- [Project outline](../Project_Telos_Outline_Rev_0.5.pdf), [original outline and reading list](../Project_Telos_Outline_Rev_0.3.pdf), [literature notes](../notes/).

The engineering baseline is documented in Phase 1. The learning track continues independently.
