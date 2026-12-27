# Time-step check: do Phase 5's comparisons change at a finer physics step?

2026-12-27. Decision D016. Design and acceptance rules: [PROTOCOL.md](PROTOCOL.md), Amendment 3, committed before the run (61aba81).

**Result: consistent for 5A and for 5B, so both sweeps run at the standard 3 ms step.** The model check V9 stays failed: single trajectories do differ between 3 ms and 0.3 ms.

20,800 episodes: 8 conditions, 13 frozen policies, 100 development start states, each at 3 ms and 0.3 ms, with a new command every 15 ms in both.

![Loss of walking success at both steps](figures/p5_timestep.png)

Points of walking success lost against the stock humanoid with ideal motors, at the same step. Mean over all 13 policies, with 95% intervals over start states.

| Condition | Loss at 3 ms | Loss at 0.3 ms | Change (tolerance 5) | Outcome |
|---|---|---|---|---|
| all joints at 10 Hz | 35.4 | 37.1 | +1.7 [−0.6, 4.0] | consistent |
| hips at 10 Hz | 56.3 | 59.0 | +2.7 [0.0, 5.4] | consistent |
| abdomen at 6 Hz | 39.9 | 41.7 | +1.8 [−1.2, 4.7] | consistent |
| rotary knee, 75% torque, 15 rad/s | 16.9 | 17.3 | +0.4 [−2.8, 3.7] | consistent |
| peak-matched linear knee, same limits | 26.7 | 26.6 | −0.1 [−3.4, 3.1] | consistent |
| walking-matched linear knee, same limits | 26.5 | 30.1 | +3.6 [0.8, 6.5] | consistent |
| peak-matched knee (100%, 25 rad/s) with mixed bandwidths | 20.6 | 21.3 | +0.7 [−2.2, 3.6] | consistent |

- **Families (rule 2):** none material. The largest change is +5.8 [1.0, 10.8] points (25%-ideal training, walking-matched knee).
- **Reversals (rule 3):** none material. One order changes: peak- against walking-matched knee over all policies, −0.2 [−2.5, 2.1] at 3 ms and +3.5 [0.9, 6.0] at 0.3 ms. The first is a tie.
- **Thresholds (rule 4):** no flip between *robust* and *not robust*. One label moves to *inconclusive*: ideal-motor training with the walking-matched knee, because one policy's loss goes from 9 to 12 points across the 10-point line.
- **0.75 m/s bar:** same verdict.
- **Reference:** walking success 91.7% at 3 ms and 92.5% at 0.3 ms. Mean speed of survivors 1.28 m/s at both steps. Saturation changes by less than 0.3 points in every condition.

## What this limits

- **Losses are slightly understated at 3 ms.** The change is positive in six of seven conditions, 1.5 points on average, and most clearly for the walking-matched knee. In the sweeps, differences of about 5 points or less between the two linear knees should be read as ties, and any verdict that hangs on the walking-matched knee's 10-point line should say so.
- **Single policies move more:** 4 of 91 policy-condition pairs change by more than 10 points (largest 14).
- **Single episodes are not reproducible across steps:** 10 to 23% of them change outcome, in the stock humanoid too (10%). Only rates over many start states are used.
- Eight conditions were tested, not all of them. Conditions with much slower motors or weaker knees than these were not checked at 0.3 ms.

## Files

`experiments/phase5/timestep_check.py`, `timestep_analysis.py`; `results/phase5/timestep_check/` (every episode, `summary.json`, `summary.csv`). About 2.4 h on 4 cloud CPU cores. The run was stopped once between two finished parts and resumed; no part was run twice for its result.
