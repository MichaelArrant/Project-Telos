# Phase 0: Mathematics study

**Status:** in progress, alongside the engineering phases. Sections 1–2 have been taught and documented; conceptual review is ongoing. The full worked SAC update (Section 3) and formal robotics/control-theory study (Section 4) remain unfinished.

## Study materials

| Material | Description |
|---|---|
| [SAC Study Guide (PDF)](Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf) | Original 24-page guide: SAC fundamentals, mathematical architecture, worked examples, notation and review checklist |
| [Study progress and next steps](STUDY_PROGRESS.md) | Topic-by-topic coverage, conceptual gaps, quiz findings and the next study session |

**Current study checkpoint:** Section 1.5, page 7 (hard versus soft maximum). Review prior fundamentals, then continue through on/off-policy learning and the soft Bellman target before completing the architecture review.

## Scope

- Section 1 — SAC fundamentals: maximum entropy, expectation, temperature, soft maximum and on/off-policy learning.
- Section 2 — SAC mathematical architecture: replay, soft Bellman equations, twin critics, target networks, Gaussian policies, reparameterization, tanh log-density correction and automatic temperature loss.
- Section 3 — one complete numerical SAC training iteration, planned after the review checkpoint.
- Section 4 — robotics and research: control theory, physical actuator dynamics, first-order response and bandwidth, and the literature behind Telos.

## Related material in the repository

- [Project outline](../Project_Telos_Outline_Rev_0.3.pdf) (reading list, page 8).
- [Literature and analysis notes](../notes/).
- [SAC math unit tests](../../tests/test_sac_math.py).
- [Phase 1 report](../phase1/report/Phase1_Report.pdf) and [implementation](../../src/telos_sac/).

Phase 0 is a continuing learning track, not a completed prerequisite. The engineering baseline is documented separately in Phase 1.
