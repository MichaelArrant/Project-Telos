# Project Telos: Phase 3 report: training under motor limits

Michael Arrant · Project Telos · 2026-12-24 · awaiting review

Plan and criteria: `docs/phase3/PLAN.md` (two dated amendments, each written after seeing earlier results). Final numbers come from a **one-time run on 100 fresh seeds**, with the protocol committed beforehand (`docs/phase3/VALIDATION_P3.md`). CPU simulator, 15 s episodes, 15,600 episodes.

## 1. Summary

- **Training with randomized motor bandwidth moves the breaking point from about 9–15 Hz down to about 3–7 Hz.** All nine randomized policies beat the ideal-motor reference (A2).
- **No method met the cost bar (A3) on all three training seeds.** With ideal motors it asks for at least 95% survival and 1.0 m/s.
- **Adding 25% ideal-motor episodes fixed ideal-motor survival** (100, 98, 100%), but one of its seeds walks at only 0.60 m/s. Its slow-motor tolerance is a little worse on average than without them (4.2 vs 3.5 Hz).

![Survival and speed by test bandwidth](../figures/p3_final_curves.png)

Thick lines are means over training seeds; thin lines are single seeds. Speed is for surviving episodes, shown where at least 10 of 100 survived.

## 2. Results on fresh seeds

f_c50 is the motor bandwidth at which survival falls to 50%; lower is better. Values are listed for training seeds 0 / 1 / 2.

| Trained with | f_c50 (Hz) | Ideal-motor survival | Ideal-motor speed (m/s) |
|---|---|---|---|
| ideal motors (reference) | 10.6 / 9.1 / 14.7 | 100 / 100 / 95% | 1.19 / 0.81 / 1.20 |
| random 3–30 Hz | 7.2 / 2.7 / 3.8 | 42 / 94 / 40% | 1.22 / 1.04 / 1.55 |
| random 3–200 Hz | 4.0 / 3.1 / 3.3 | 100 / 76 / 95% | 1.23 / 1.26 / 1.23 |
| random 3–200 Hz + 25% ideal | 3.1 / 5.8 / 3.8 | 100 / 98 / 100% | 1.23 / 0.60 / 1.48 |

| Criterion, seeds passing | 3–30 Hz | 3–200 Hz | 3–200 Hz + ideal |
|---|---|---|---|
| A2: f_c50 below the reference (ours s0) by more than the intervals | 3 of 3 | 3 of 3 | 3 of 3 |
| A3: ideal-motor survival at least 95% and speed at least 1.0 m/s | 0 of 3 | 2 of 3 | 2 of 3 |

Intervals: `results/phase3/validation/summary.json`.

## 3. Training at one fixed bandwidth (development seeds)

These were not in the fresh-seed run, because they fail with ideal motors.

| Trained at | f_c50 (Hz), by seed | Ideal-motor survival |
|---|---|---|
| 10 Hz | 8.7 | 1% |
| 6 Hz | 3.7 / 2.9 | 0 / 0% |
| 3 Hz | below 2 | 0% |

A fixed bandwidth gives a narrow policy. A1 (at least 80% at the training bandwidth) passes for 6 Hz seed 0 and for 3 Hz, and fails for 10 Hz (72%).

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
- The 3D policies were not delay- or joint-tested: they finished after the instruction to add no new experiments.

## 5. Limits

- Three training seeds per randomized setting, which is few given how much they differ. Fixed settings have one or two.
- The 3–200 Hz variants were chosen after seeing earlier results, so they are follow-ups, not the original plan.
- The reference speed bar is strict: one ideal-motor reference seed itself walks at 0.81 m/s.
- Simulation only; the motor model is a first-order lag without torque limits.

## 6. Lessons learned

**What went well**
- Queuing training runs as detached jobs. Every queued run finished, although the assistant session dropped twice.
- Evaluating on the separate CPU simulator, with the ideal-motor baseline on the same seeds.
- Cross-checking the collapse with ideal motors on the GPU simulator before reporting it.
- Replicating with more training seeds. The 3–30 Hz results differ a lot between seeds (f_c50 2.8 to 7.2 Hz), so one seed would have misled.

- Writing the validation protocol and committing it before running the fresh seeds. Results matched the development seeds to within 0.5 Hz and 10 survival points.

**What did not go well, and bugs**

| Problem | Effect | Fix or status |
|---|---|---|
| The assistant session dropped about 2 AM (cause not known) | GPU idle from 7:45 to 11:24 AM | Longer queue |
| A second session drop in the afternoon (cause not known) | The automatic CPU evaluation stopped after its first model; results waited until 10 PM; GPU idle from 8:48 to 10:14 PM | Run by hand; round 3 used an evaluator running on its own in WSL, which worked |
| Acceptance criterion A2 was written with the sign reversed | Would have judged robustness backwards | Corrected in PLAN.md, Amendment 1 |
| The 100-seed selection code was tied to Phase 2 policy names | Silently selected zero cells | Phase 3 has its own copy |
| Git Bash rewrote a path when calling into WSL | The keep-awake helper exited at once | Disable path conversion |
| Runs take about 1.5–1.7 h, not the planned 1 h | In-training evaluation is about 40% of run time | Kept, so runs stay comparable |
| Randomizing only 3–30 Hz excluded near-ideal motors | About 50% survival with ideal motors in two of three seeds | 3–200 Hz variant |
| Task Manager showed the GPU at 1% during training | Looked idle | It does not show WSL compute; use `nvidia-smi` |
| Some analysis tables were first made with one-off inline code | Not reproducible from the repository | Saved as scripts and rerun (audit, 2026-12-23) |
| The work ran largely unreviewed for about a day, with follow-up runs chosen from results | More follow-ups than one review would have set; treat them as exploratory | Stop after Phase 3 and review together |
| The queue's console log lags by minutes (buffered) | Looked stalled | Read `runs/<run>/progress.csv` |

**To revisit**
- Less frequent in-training evaluation to shorten runs.
- Why the fixed 6 Hz policy walks faster (about 1.5 m/s) than the ideal-motor policies.
- A speed check for the 3 Hz policy, which survives by shuffling at about 0.3 m/s.
- Why one 3D seed (and one ideal-motor reference seed) walks much slower than the others.
- A minimum-speed requirement during training, or choosing by speed as well as survival.
