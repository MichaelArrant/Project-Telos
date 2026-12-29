# Phase 0 - Mathematical foundations

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Documentation](../README.md) | [Next: Phase 1](../phase1/README.md)

**Status: study in progress.** This is the learning track, not an experimental-results page.

Soft Actor-Critic (SAC) is the primary reinforcement learning algorithm in Telos. The lessons below build from the role of the actor and critics to the equations used to train them, with worked examples and a review checkpoint.

[Slide lessons (PDF)](Phase0_SAC_Slide_Lessons.pdf) | [Detailed SAC mathematics (24-page study guide)](Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf)

Scroll through all 33 slides below. The slide lessons adapt Sections 1 and 2 of the detailed study guide; the examples are educational, not Telos experimental results. A complete numerical training iteration (Section 3) is planned after review.

## Why SAC for Telos?

![Slide 1: Why we chose SAC for Telos](lessons/slide-01.png)

![Slide 2: What does the policy actually do?](lessons/slide-02.png)

![Slide 3: The actor and critics have different jobs](lessons/slide-03.png)

![Slide 4: What makes Soft Actor-Critic soft?](lessons/slide-04.png)

## Maximum-entropy reinforcement learning

![Slide 5: The maximum-entropy objective](lessons/slide-05.png)

![Slide 6: Expected reward: weight each possible action](lessons/slide-06.png)

![Slide 7: Entropy measures uncertainty in a policy](lessons/slide-07.png)

![Slide 8: Temperature, learning rate and discount are different](lessons/slide-08.png)

![Slide 9: Automatic temperature behaves like feedback](lessons/slide-09.png)

![Slide 10: Hard maximum versus soft maximum](lessons/slide-10.png)

![Slide 11: Where the softmax policy comes from](lessons/slide-11.png)

![Slide 12: On-policy versus off-policy learning](lessons/slide-12.png)

## Experience replay and the critics

![Slide 13: Experience replay: old data, fresh actions](lessons/slide-13.png)

![Slide 14: Soft state value adds entropy to expected Q](lessons/slide-14.png)

![Slide 15: The soft Bellman target: reward + future value](lessons/slide-15.png)

![Slide 16: Why SAC uses two critics](lessons/slide-16.png)

![Slide 17: Slow target networks stabilize bootstrapping](lessons/slide-17.png)

![Slide 18: Critic training is a regression problem](lessons/slide-18.png)

## Continuous policies and actor updates

![Slide 19: The continuous actor predicts a distribution](lessons/slide-19.png)

![Slide 20: From Gaussian sample to bounded motor command](lessons/slide-20.png)

![Slide 21: The actor loss trades off value and entropy](lessons/slide-21.png)

![Slide 22: Actor loss: a two-action worked example](lessons/slide-22.png)

![Slide 23: Reparameterization: make sampling differentiable](lessons/slide-23.png)

![Slide 24: Chain rule: which way should the actor change?](lessons/slide-24.png)

![Slide 25: Tanh squashing changes the probability density](lessons/slide-25.png)

![Slide 26: The corrected log density used by SAC](lessons/slide-26.png)

![Slide 27: Complete the actor gradient: value plus entropy](lessons/slide-27.png)

## Automatic temperature

![Slide 28: Temperature optimization: derive the update direction](lessons/slide-28.png)

![Slide 29: Practical SAC learns log temperature](lessons/slide-29.png)

![Slide 30: Why differential entropy can be negative](lessons/slide-30.png)

## Mathematical architecture and review

![Slide 31: One replay batch, three optimization processes](lessons/slide-31.png)

![Slide 32: Keep these symbols straight](lessons/slide-32.png)

![Slide 33: Before moving on: explain, don't just memorize](lessons/slide-33.png)

## Study progress

| Section | Scope | Progress |
|---|---|---|
| 1 | Maximum-entropy RL, expectation, temperature, soft maximum, on/off-policy learning | Taught; conceptual review in progress |
| 2 | Replay, soft Bellman targets, twin critics, target networks, Gaussian policy, reparameterization, tanh log-density correction and temperature loss | Taught; review in progress |
| 3 | One complete numerical SAC training iteration | Planned after review |
| 4 | Robotics, control theory, physical actuator dynamics, bandwidth and literature | Planned formal study |

## Additional study resources

- [Study progress and next steps](STUDY_PROGRESS.md) - coverage, quiz findings and conceptual gaps. See this document for the current study checkpoint (Section 1.5, hard vs. soft maximum, as of the existing record).
- [SAC math tests](../../tests/test_sac_math.py), [JAX implementation](../../src/telos_sac/), [Phase 1 report](../phase1/report/Phase1_Report.pdf).
- [Project outline](../Project_Telos_Outline_Rev_0.5.pdf), [original outline and reading list](../Project_Telos_Outline_Rev_0.3.pdf), [literature notes](../notes/).

The engineering baseline is documented in Phase 1. The learning track continues independently.
