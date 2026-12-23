# Project Telos: Phase 3 report: training under motor limits (in progress)

Michael Arrant · Project Telos · updated 2026-12-23

## 1. Round 1 results (one training seed each)

Plan and criteria: `docs/phase3/PLAN.md`. Evaluation: CPU, dev seeds 4000–4099.

| Trained with | Survival, ideal motors | Slow-side f_c50 | Note |
|---|---|---|---|
| ideal motors (ours s0, Phase 1) | 100% | 10.7 Hz | reference |
| 10 Hz | 1% | 8.7 Hz | 72% at 10 Hz (A1 fail) |
| 6 Hz | 0% | 3.7 Hz | 100% at 6 Hz, 1.61 m/s |
| 3 Hz | 0% | below 2 Hz | 91% at 3 Hz, only 0.28 m/s |
| random 3–30 Hz | 49% | 7.2 Hz | about 95% from 10 to 30 Hz |

![Survival and speed by test bandwidth](../figures/p3_round1_curves.png)

- All four fail criterion A3 (ideal-motor survival of at least 95%). Each policy depends on the lag it trained with.
- These are pilots. A claim needs at least two training seeds. Round 2 adds them, and a 3–200 Hz randomization.

## 2. Lessons learned (so far)

**What went well**
- Queuing training runs as detached jobs. All four finished overnight although the assistant session dropped.
- Evaluating on the separate CPU simulator, on new seeds, with the ideal-motor baseline on the same seeds.
- Cross-checking the surprising result (collapse with ideal motors) on the GPU simulator before reporting it.

**What did not go well, and bugs**

| Problem | Effect | Fix or status |
|---|---|---|
| The assistant session dropped at about 2 AM (cause not known) | The queue ran out at 7:45 AM and the GPU sat idle until 11:24 AM | Longer queue (6 runs) and an automatic CPU evaluation script, both independent of the session |
| Acceptance criterion A2 was written with the sign reversed (higher f_c50 instead of lower) | Would have judged robustness backwards | Corrected in PLAN.md, Amendment 1, stated openly |
| The 100-seed selection code was tied to the Phase 2 policy names | Silently selected zero cells for Phase 3 | Phase 3 has its own copy of the rule |
| A path was rewritten by Git Bash when calling into WSL | The "keep WSL awake" helper exited at once | Disable path conversion for that call |
| Runs take about 1.7 h, not the planned 1 h | In-training evaluation is about 40% of the run time | Kept for now, so runs stay comparable |
| Randomizing only 3–30 Hz excluded near-ideal motors | 49% survival with ideal motors | Added a 3–200 Hz variant (chosen after seeing results, and labelled so) |

**To revisit**
- Less frequent in-training evaluation to shorten runs.
- Why the 6 Hz policy walks faster (1.6 m/s) than the ideal-motor policy (1.2 m/s).
- A penalty or check for the slow shuffle at 3 Hz, where survival alone overstates success.
