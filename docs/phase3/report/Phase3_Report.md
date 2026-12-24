# Project Telos: Phase 3 report: training under motor limits (in progress)

Michael Arrant · Project Telos · updated 2026-12-23 22:20

Plan and criteria: `docs/phase3/PLAN.md` (with two dated amendments, each written after seeing earlier results). Evaluation: CPU, development seeds 4000–4049, plus 4050–4099 near thresholds. No untouched validation set has been used for Phase 3 yet.

## 1. Summary

- **Training with motor bandwidth drawn at random from 3–200 Hz works.** All three training seeds survive down to about 3–4 Hz (slow-side f_c50 3.8, 2.9, 2.9 Hz), against 9.4–15 Hz for the three ideal-motor seeds.
- **The cost with ideal motors is small but real.** Ideal-motor survival is 98%, 86% and 93%, so the preset bar of 95% is met by one seed of three.
- Training at one fixed speed gives a narrow policy: it fails with faster motors.

![Survival and speed by test bandwidth](../figures/p3_round2_curves.png)

Thick lines are means over training seeds; thin lines are single seeds. Speed is for survivors only, so it is not comparable where few survive.

## 2. Results by policy

| Trained with | Seed | Slow-side f_c50 (Hz) | Survival, ideal motors |
|---|---|---|---|
| ideal motors (Phase 1) | 0 / 1 / 2 | 10.7 / 9.4 / 15.0 | 100 / 100 / 97% |
| random 3–200 Hz | 0 / 1 / 2 | 3.8 / 2.9 / 2.9 | 98 / 86 / 93% |
| random 3–30 Hz | 0 / 1 / 2 | 7.2 / 2.8 / 3.9 | 49 / 92 / 50% |
| fixed 10 Hz | 0 | 8.7 | 1% |
| fixed 6 Hz | 0 / 1 | 3.7 / 2.9 | 0 / 0% |
| fixed 3 Hz | 0 | below 2 | 0% |

f_c50 is the motor bandwidth at which survival falls to 50%. Lower is better. Intervals are in `results/phase3/sweep/summary.json`.

## 3. Against the preset criteria

| Criterion | 3–200 Hz (3 seeds) | 3–30 Hz (3 seeds) |
|---|---|---|
| A2: f_c50 below the reference's by more than the intervals | met by all three | met by all three |
| A3: ideal-motor survival at least 95% and speed at least 1.0 m/s | survival met by 1 of 3; speed met by all | survival met by none |

A1 applies only to fixed-bandwidth runs: 6 Hz seed 0 and 3 Hz pass; 10 Hz fails (72%).

**Running now (Amendment 2):** 3D, the 3–200 Hz configuration with 25% of episodes on ideal motors, three seeds.

## 4. Pure delay and single slowed joint groups

Survival under a 15 ms pure command delay with ideal motors (E039, E040):

| Trained with | Survival at 15 ms, by seed |
|---|---|
| random 3–200 Hz | 82, 46, 84% |
| random 3–30 Hz | 16, 60, 48% |
| ideal motors | 42, 26, 12% |
| any fixed bandwidth | 0–8% |

- Randomized training also helps with delay, which it was not trained on, but the seeds differ a lot. Fixed-bandwidth training does not help.
- All policies fail at 30 ms.
- With one joint group slowed, no group is consistently critical for the 3–200 Hz policies. The test is not interpretable for policies that fail with ideal motors.

## 5. Limits

- Three training seeds per randomized setting; fixed settings have one or two.
- Development seeds only. A one-time run on a fresh validation set is planned after 3D, for the frozen candidates.
- Simulation only; the motor model is a first-order lag without torque limits.

## 6. Lessons learned (so far)

**What went well**
- Queuing training runs as detached jobs. Every queued run finished, although the assistant session dropped twice.
- Evaluating on the separate CPU simulator, with the ideal-motor baseline on the same seeds.
- Cross-checking the collapse with ideal motors on the GPU simulator before reporting it.
- Replicating with more training seeds. The 3–30 Hz results differ a lot between seeds (f_c50 2.8 to 7.2 Hz), so one seed would have misled.

**What did not go well, and bugs**

| Problem | Effect | Fix or status |
|---|---|---|
| The assistant session dropped about 2 AM (cause not known) | GPU idle from 7:45 to 11:24 AM | Longer queue |
| A second session drop in the afternoon (cause not known) | The automatic CPU evaluation stopped after its first model; results waited until 10 PM; GPU idle from 8:48 to 10:14 PM | Run by hand. A session-independent evaluator is still to do |
| Acceptance criterion A2 was written with the sign reversed | Would have judged robustness backwards | Corrected in PLAN.md, Amendment 1 |
| The 100-seed selection code was tied to Phase 2 policy names | Silently selected zero cells | Phase 3 has its own copy |
| Git Bash rewrote a path when calling into WSL | The keep-awake helper exited at once | Disable path conversion |
| Runs take about 1.5–1.7 h, not the planned 1 h | In-training evaluation is about 40% of run time | Kept, so runs stay comparable |
| Randomizing only 3–30 Hz excluded near-ideal motors | About 50% survival with ideal motors in two of three seeds | 3–200 Hz variant |
| Task Manager showed the GPU at 1% during training | Looked idle | It does not show WSL compute; use `nvidia-smi` |
| The queue's console log lags by minutes (buffered) | Looked stalled | Read `runs/<run>/progress.csv` |

**To revisit**
- Less frequent in-training evaluation to shorten runs.
- Why the fixed 6 Hz policy walks faster (about 1.5 m/s) than the ideal-motor policies.
- A speed check for the 3 Hz policy, which survives by shuffling at about 0.3 m/s.
