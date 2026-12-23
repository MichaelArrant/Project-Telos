# Phase 0 — SAC study progress

**Last study checkpoint:** December 2026 (before Phase 1 implementation began).
**Status:** Sections 1–2 taught and documented; review in progress. Section 3 has not been completed.
**Primary reference:** [SAC study guide, Sections 1–2 (24 pages)](Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf).

This is a study record, not an experimental result or a claim of mastery. The engineering track has since completed Phase 1; the study track continues independently.

## Structure and coverage

| Study section | Guide pages | Status |
|---|---:|---|
| 1.1 Maximum-entropy RL | 3 | Introduced; reviewed |
| 1.2 Entropy and expectation | 4 | Worked examples and conceptual quiz |
| 1.3 Temperature vs. learning rate | 5 | Reviewed; notation clarified |
| 1.4 Automatic temperature adjustment | 6 | Reviewed; conceptual understanding improving |
| 1.5 Hard vs. soft maximum | 7 | Worked discrete example; resume here |
| 1.6 On-policy vs. off-policy | 8 | Introduced and discussed; retention check pending |
| 2.1–2.2 Soft Bellman equations and replay | 9–10 | Introduced; revisit after fundamentals |
| 2.3–2.5 Twin critics, target networks, critic loss | 11–13 | Introduced; target smoothing analogy understood; full math review pending |
| 2.6 Gaussian policies and actions | 14–15 | Introduced; review sampling and normalized/scaled actions |
| 2.7 Actor loss | 16 | Introduced; gradient-flow review pending |
| 2.8 Reparameterization and tanh correction | 17–18 | Priority review |
| 2.9 Entropy temperature loss | 19–20 | Priority review |
| 2.10 Architecture recap | 21 | Integrate all components |
| Glossary and review checkpoint | 22–24 | Reference before Section 3 |
| 3 Complete numerical SAC iteration | Not yet written | Planned interactive worked example |
| 4 Robotics and research | Separate notes | Partially explored; connect to actuator dynamics |

## Demonstrated progress and remaining gaps

- **Entropy:** correctly identified why a balanced binary policy is less predictable than a concentrated policy. Worked through discrete entropy in nats (50/50 ≈ 0.693; 95/5 ≈ 0.199).
- **Expectation:** correctly interpreted expected reward as the long-run average of repeated policy samples at the same state, not the reward of one sample or the maximum reward.
- **Temperature:** initially confused temperature with optimizer learning rate. Now distinguishes the two and correctly identifies the direction of automatic temperature adjustment when observed entropy is below or above target. Increasing temperature makes a higher-entropy policy relatively more favorable, but does not guarantee it wins or that the entire objective increases after an update.
- **Policy stochasticity:** understands the distinction between epsilon-greedy's explicit random action selection and SAC's entropy incentive. Revisit the distinction between behavior and target policies; replay is useful for off-policy SAC but is not the definition of off-policy learning.
- **Soft maximum:** discussed the difference between max, argmax, log-sum-exp soft value, and softmax probabilities. The last worked example used discrete Q-values [10, 9, 5, 1]. Resume here to reconnect the soft value and policy before moving on to pages 8–9. The discrete example is intuition, not the continuous Gaussian sampling operation used by Telos.
- **Critics and targets:** recognized bootstrapping and the moving-target problem from DQN, and understood the low-pass-like response of Polyak averaging. Revisit why the minimum of two critic estimates reduces optimistic bias, why it can underestimate, and how this differs from PPO clipping.
- **Action coordinates:** correctly identified normalized actions for the critics and scaled commands for the MuJoCo environment in the study example. Review the actual implementation conventions when connecting to Phase 1.
- **Actor gradient:** correctly chose freezing critic parameters while preserving differentiation through their action inputs, but marked uncertainty.
- **Reparameterization:** initially thought epsilon was resampled for each partial derivative. Hold the sampled noise fixed while differentiating the sampled action.
- **Tanh log-density correction:** not yet established. Review how the change of variables modifies the density of bounded actions.
- **Automatic temperature loss:** review why optimizing beta = ln(alpha) keeps alpha positive, and how the common target-entropy heuristic changes with action dimension. Negative differential entropy is possible; it is not the same as discrete entropy.

The earlier advanced quiz highlighted the last three topics in particular. Correct answers obtained with uncertainty are not treated as mastery; missing responses are not assigned scores. No aggregate quiz score is asserted.

## Next study session

1. Revisit section 1.5 (page 7): one small numerical example of hard max versus soft value and the corresponding softmax distribution.
2. Check retention of on/off-policy learning (page 8), then construct a simple soft Bellman target (page 9).
3. Review the remaining architecture in short steps, with special attention to action sampling, gradient flow, tanh correction and log-temperature.
4. Before Section 3, be able to sketch the actor, twin online critics, twin target critics, replay buffer and temperature; explain the role of each and trace the data/gradient paths.
5. Work through a complete small continuous-action SAC update, referring to exact guide sections and checking the numerical result against code. Only then create a separate Section 3 worked-example guide incorporating the questions and corrections encountered.

## Study method

Use open-book questions anchored to exact PDF page numbers, one question at a time, with plausible distractors and an explicit "I don't know" response. Focus on explaining why, rather than repetitive arithmetic or recognizing the wording of the guide. Allow verbal explanations; assess reasoning and uncertainty separately from correctness. Introduce a simple worked example before increasing difficulty. Coverage is not evidence of proficiency.

## Connecting the math to the engineering project

- [Phase 1 technical report](../phase1/report/Phase1_Report.pdf): baseline, verification, instrumentation, and training findings.
- [Custom JAX SAC implementation](../../src/telos_sac/): one actor, twin online critics, twin target critics, learned temperature, replay and updates.
- [SAC mathematics tests](../../tests/test_sac_math.py): numerical validation of selected equations.
- [Literature and analysis notes](../notes/): research context and engineering decisions.

The study guide describes standard modern SAC and illustrative examples. The frozen Phase 1 training recipe includes an exploration standard-deviation cap and pre-tanh regularization; consult the actual code and experiment report for the implemented equations and settings. The study guide is not itself a frozen training configuration.

Phase 2 will connect these ideas to verified finite-bandwidth actuator modeling and evaluation of frozen policies. In particular, distinguish the dimensionless SAC target-network coefficient tau from the physical actuator time constant (seconds). Section 4's formal robotics/control-theory study is still in progress.
