# Phase 0 - Mathematical foundations

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Documentation](../README.md) | [Next: Phase 1](../phase1/README.md)

**Status: study in progress.** This is the continuing learning track, not a completed experiment.

## Why did we choose SAC?

Soft Actor-Critic (SAC) is the primary reinforcement learning algorithm in Telos. One of our research goals is to understand SAC deeply enough to implement it ourselves, rather than rely only on a library ([Phase 1 report, decision D002](../phase1/report/Phase1_Report.md)). It is suited to continuous motor commands, can reuse past experiences through a replay buffer, and encourages exploration through entropy. We have not established that SAC is better than PPO for this particular task.

## What are we learning?

We start with the roles of the **actor** (the policy that decides which motor commands to send) and the **critics** (networks that estimate the long-term value of actions). Then we learn how experience, rewards and entropy guide policy updates, before studying the equations.

**[Start here: Why Soft Actor-Critic? (5-slide introduction)](Phase0_SAC_Introduction.pdf)**

<a href="Phase0_SAC_Introduction.pdf"><img src="sac_intro_preview.png" alt="One of the five introductory slides: 348 observations are transformed by the actor into 17 continuous actuator commands" width="720"></a>

*Click the illustration to open the introduction. The full study guide below covers the derivations and worked examples.*

| Section | Scope | Progress |
|---|---|---|
| 1 | Maximum-entropy RL, expectation, temperature, soft maximum, on/off-policy learning | Taught; conceptual review in progress |
| 2 | Replay, soft Bellman targets, twin critics, target networks, Gaussian policy, reparameterization, tanh log-density correction and temperature loss | Taught; review in progress |
| 3 | One complete numerical SAC training iteration | Planned after review |
| 4 | Robotics, control theory, physical actuator dynamics, bandwidth and literature | Planned formal study |

## Study resources

- [Detailed SAC mathematics study guide (24-page PDF)](Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf) - derivations, worked examples, notation and review checklist.
- [Study progress and next steps](STUDY_PROGRESS.md) - coverage, quiz findings and conceptual gaps. See this document for the current study checkpoint (Section 1.5, hard vs. soft maximum, as of the existing record).
- [SAC math tests](../../tests/test_sac_math.py), [JAX implementation](../../src/telos_sac/), [Phase 1 report](../phase1/report/Phase1_Report.pdf).
- [Project outline](../Project_Telos_Outline_Rev_0.5.pdf), [original outline and reading list](../Project_Telos_Outline_Rev_0.3.pdf), [literature notes](../notes/).

The engineering baseline is documented in Phase 1. The learning track continues independently.
