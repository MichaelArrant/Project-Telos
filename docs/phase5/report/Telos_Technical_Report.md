# Project Telos: technical report

**How slow motors break a simulated walking policy, and how far training under the limit helps.**

Michael Arrant · Project Telos · 2026-12-28. Michael set the question, directed the work and made the decisions. An AI coding agent (Claude) wrote the code and helped run the experiments under Michael's direction. ChatGPT was used as an outside reviewer.

## 1. Summary

- **Question.** Reinforcement-learning walkers are usually trained with ideal motors. What happens when the motors respond slowly, and does training with that limit help?
- **Walking baseline (Phase 1).** Our own soft actor-critic (SAC) in JAX trains a walking policy in about 1 hour on one RTX 2080 SUPER, against 13.4 hours for Stable-Baselines3 on the CPU. The three final policies survive 99% of episodes on 100 reserved start states, at 0.8 to 1.2 m/s.
- **Slow motors break it (Phase 2).** Six frozen policies keep most of their survival down to 20 Hz of motor bandwidth while at 6 Hz even the best survived only 16% of attempts.
- **Training under the limit helps (Phase 3).** Randomizing bandwidth between 3 and 200 Hz moves the 50% survival point from 9–18 Hz to 3–4 Hz. This held in all five training-seed pairs.
- **It carries over only partly (Phase 4).** On faults never trained on, pure delay and one slow joint group, the average gain is +39 and +18 points of walking success, but both preset tests are inconclusive: in each, one seed pair goes the other way.
- **Unequal motors are a different problem (Phase 5).** Policies trained with ideal motors need fast hips above all. Policies trained with one shared random bandwidth can fail when a single joint group is slow, though they walk when every joint is equally slow. A linear knee can match a rotary one if it is geared for the angles the leg uses. One of four preset hypotheses is supported and three are inconclusive.
- **Variation between training seeds is as important as any average.** No randomized design met the ideal-motor cost bar on every seed.

## 2. Setup

| Item | Setting |
|---|---|
| Robot | Gymnasium Humanoid-v5, unchanged: 17 torque motors, 3 ms physics, a new command every 15 ms, 15 s episodes |
| Algorithm | SAC, one update per transition, 3,008,000 steps per run, 256 simulated humanoids in parallel |
| Motor model | first-order lag with bandwidth f_c on each motor command, advanced exactly every 3 ms |
| Phase 5 additions | bandwidth set per joint group; a force-speed limit and a lever arm on the knees |
| f_c50 | motor bandwidth at which survival falls to 50%; lower is better |
| Walking success | episode survives 15 s **and** averages at least 1.0 m/s; the main measure from Phase 4 on |

**How claims were protected.** From Phase 3 on, the rules of each final test were committed before the run, and its start states were used once. Every training seed is reported. Preset checks that failed are listed as failed (section 8).

## 3. Phase 1: a walking baseline

- The SAC update was checked step by step against Stable-Baselines3, and the GPU simulator against the CPU one.
- Training many humanoids at once was 8 times faster but less steady late in training. Two small changes closed part of the gap: a cap on the policy's standard deviation and a penalty on commands beyond the motor limit.
- Two changes taken from the literature (observation normalization, a different entropy target) made things worse in short pilots and were dropped.
- One of three seeds walks at only 0.8 m/s, and every SAC policy has a stiff, jittery gait. Both are documented, not fixed.

## 4. Phase 2: what slow motors do

- The lag model matches theory to numerical precision, and with the lag switched off the humanoid is unchanged bit for bit.
- f_c50 of the six policies ranges from 7.2 to 16.8 Hz. The spread between training seeds is much larger than the uncertainty for a single policy.
- Falls happen mid-walk, not at the start. Before a fall, more and more motors sit at their command limit. This is a correlation, not a proven cause.
- Slowing the hips alone does the most damage to the reference policies.

## 5. Phase 3: training under the limit

| Training | f_c50 (Hz), seeds 0–4 | Walking success at 4–8 Hz | Seeds meeting the cost bar |
|---|---|---|---|
| ideal motors | 10.6 / 8.8 / 14.9 / 13.6 / 18.4 | 0 / 0 / 0 / 0 / 0% | 3 of 5 |
| random 3–30 Hz | 7.1 / 2.7 / 4.3 | 20 / 63 / 29% | 1 of 3 |
| random 3–200 Hz | 3.9 / 3.1 / 3.1 / 3.5 / 4.1 | 81 / 54 / 0 / 81 / 80% | 2 of 5 |
| 3–200 Hz + 25% ideal | 3.1 / 6.1 / 3.9 / 5.0 / 3.5 | 29 / 0 / 18 / 0 / 8% | 3 of 5 |

Cost bar: at least 95% survival and 1.0 m/s with ideal motors. Numbers from follow-up E3, 100 start states used once.

- Training at one fixed bandwidth gives a narrow policy that fails with ideal motors.
- Survival overstates walking. Some policies stay upright under lag but shuffle well below 1 m/s. That is why walking success became the main measure.
- With five seed pairs the smallest possible two-sided p is 0.0625, so no significance at 0.05 is claimed.

## 6. Phase 4: faults never trained on

18,000 episodes on 100 untouched start states, rules fixed beforehand.

| Test (random 3–200 Hz against ideal-motor training) | Difference by judged pair | Mean | Verdict |
|---|---|---|---|
| pure delay, 9 to 15 ms | +67 / −40 / +54 / +76 | +39 | inconclusive |
| one joint group at 6 Hz | +31 / +2 / +50 / −9 | +18 | inconclusive |

Each 3–200 Hz policy has one joint group whose slowing cuts it to 13% success or less, and the group differs by seed.

## 7. Phase 5: unequal motors and a linear knee

No new training. The 15 frozen policies met 73 bandwidth settings (5A), 80 knee settings (5B) and one final test on 100 untouched start states (5C).

| Hypothesis | Result | Verdict by preset rule |
|---|---|---|
| H1: the hips matter most for ideal-motor training | 59.8 to 86.5 points of the loss, in all four judged seeds | **supported** |
| H2: one slow joint group can be worse than all slow (3–200 Hz training, 10 Hz) | true for three of five seeds, four needed; at 6 Hz four of five | inconclusive |
| H3: a linear knee matched at peak torque costs much, one matched at walking angles little | peak-matched costs 0 to 11 points at full torque | inconclusive |
| H4: 3–200 Hz training helps in combined systems | mean gains of 24, 15 and 25 points, each with a losing pair | inconclusive; supported at 0.75 m/s |

![Final test](../figures/p5c_final.png)

Each marker is one training seed. Hollow markers never reach 1 m/s and are not judged.

- **Arm-only lag had little effect in the tested settings.** Hip flexion was most sensitive for the evaluable ideal-trained policies.
- **Gearing strongly affected the simulated knee comparisons.** At half torque, ideal-motor policies average 91% with the walking-matched linear knee, 83% with the rotary one and 64% with the peak-matched one.
- **The preset trigger for retraining with unequal joints is met.** No retraining was done; it needs separate approval.

## 8. Checks that failed, and other limits

- **CPU against GPU (Phase 2):** 3 of 7 cells near the breaking point missed the 5-point bar. Repeats with a tiny nudge of the start state vary as much.
- **Time step (Phase 5, V9):** after one policy step the knee angle differs by more than 0.001 rad between 3 ms and 0.3 ms physics on about 23% of steps. The unmodified humanoid does the same. A separate test of 20,800 episodes showed that the losses caused by a fault agree within 3.6 points between the two steps, inside the preset 5.
- **Cost bar (Phase 3):** no design passes on every seed.
- **Ideal-motor seed 1 and seed 1 of the 25% design never reach 1 m/s**, so they are shown but not judged on walking success.
- Five training seeds at most, one robot, one algorithm, simulation only. The motor and knee parameters are assumptions, not measurements of a real machine.

## 9. Lessons across the project

- **Write the rule before the run.** A mean gain of 18 points against a preset 20 is easy to call a success afterwards.
- **Report every training seed.** The averages hide policies that fail completely.
- **Choose the measure that matches the goal.** Survival alone made slow shuffling look like robustness.
- **Run the control.** The failed time-step check looked like a fault in the new knee model until the original humanoid failed it too.
- **Cheap checks catch real errors:** a reversed criterion in Phase 3, a rounded inertia and a mislogged command in Phase 5.
- **Doubt a clean zero.** 0% for all 15 policies led to a fault in what the policy was shown, not in the motion.
- **Checks must cover what the policy observes,** not only the physics.

## 10. Where everything is

| No. | Report | Raw data |
|---|---|---|
| 1 | `docs/phase1/report/` | `docs/phase1/raw_data/`, `runs/` |
| 2 | `docs/phase2/report/` | `docs/phase2/raw_data/`, `results/phase2/` |
| 3 | `docs/phase3/report/`, `docs/phase3/FOLLOWUP_2026-12-24.md` | `docs/phase3/raw_data/`, `results/phase3/`, `results/followup/` |
| 4 | `docs/phase4/report/` | `results/phase4/held_out/` |
| 5 | `docs/phase5/report/` | `results/phase5/` |

Every experiment, including failed ones, is in `docs/EXPERIMENT_LOG.md`, and compute in `docs/COMPUTE_LOG.md`.
