# Project Telos: Phase 4 report: robustness on held-out conditions

Michael Arrant · Project Telos · 2026-12-27

Phase 4 asks whether training with random motor bandwidth makes the walker more robust, and what it costs, judged on conditions and start states kept out of training. The comparison across bandwidths was done by follow-up E3. This report adds the missing part, actuator faults that **no policy trained on**, and gives the Phase 4 verdict. Protocol, frozen before the run: `docs/phase4/HELD_OUT_PROTOCOL.md`.

**Main measure: walking success.** An episode counts if the robot survives 15 s **and** averages at least 1.0 m/s.

## 1. Summary

- **Against slow motors, the kind of fault it trained on, random 3–200 Hz training helps clearly.** Walking success at 4–8 Hz is 81, 54, 0, 81 and 80% over five training seeds. With ideal-motor training it is 0% for all five (E3).
- **Against pure delay the result is inconclusive.** Three of four judged seed pairs gain 54 to 76 points. The fourth loses 40, because that policy stays upright but walks below 1 m/s.
- **With one slow joint group the result is inconclusive.** Three pairs gain (50, 31 and 2 points) and one loses 9. The average gain, 18 points, misses the preset 20.
- **Staying upright transfers better than walking.** At 18 and 21 ms of delay all five 3–200 Hz policies survive more often than their ideal-motor partners.
- **Every 3–200 Hz policy has a weak joint group.** Slowing just one group to 6 Hz cuts each of the five to 13% success or less, and the group differs by seed. Four of the five reach 68 to 96% when all joints run at 6 Hz (E3, other start states).
- **The cost remains.** With ideal motors, 3–200 Hz policies average 89% walking success against 96% for ideal-motor training, and no design met the original cost bar on every seed.

![Held-out delay and slow joint groups](../figures/p4_held_out.png)

Thick lines and bars: mean of the training seeds that count for a verdict. Thin lines and markers: single training seeds. Dotted lines and hollow markers: the two policies that never reach 1 m/s, shown but not judged. 100 start states per point.

## 2. Method

- **Policies:** 15 frozen final checkpoints, training seeds 0 to 4 of three designs: ideal motors, random 3–200 Hz, and 3–200 Hz with 25% ideal episodes. All were trained for 3,008,000 steps with the same SAC settings.
- **Conditions:** ideal motors; pure delay of 3 to 21 ms in 3 ms steps; one joint group at 6 Hz with the rest ideal.
- **Start states:** 100 never used before, drawn by a fixed rule, used once. 18,000 episodes.
- **Verdict rule:** supported if 3–200 Hz beats ideal-motor training in all four judged seed pairs and by at least 20 points on average. Not supported if the reverse holds. Otherwise inconclusive.
- **Judged pairs:** seeds 0, 2, 3 and 4. Ideal-motor seed 1 never walks at 1 m/s, so it cannot lose walking success.

## 3. Results

Walking success in percent, by training seed 0 / 1 / 2 / 3 / 4:

| Condition | Ideal motors | Random 3–200 Hz | 3–200 Hz + 25% ideal |
|---|---|---|---|
| no fault | 98 / 0 / 96 / 96 / 95 | 99 / 67 / 89 / 91 / 100 | 100 / 0 / 97 / 98 / 76 |
| delay 6 ms | 98 / 0 / 86 / 84 / 95 | 100 / 5 / 1 / 98 / 100 | 100 / 0 / 97 / 100 / 61 |
| delay 9 ms | 62 / 0 / 77 / 57 / 59 | 100 / 2 / 0 / 99 / 100 | 100 / 0 / 41 / 81 / 3 |
| delay 12 ms | 9 / 0 / 44 / 7 / 2 | 100 / 1 / 0 / 96 / 98 | 99 / 0 / 0 / 3 / 0 |
| delay 15 ms | 0 / 0 / 0 / 0 / 0 | 72 / 8 / 0 / 32 / 92 | 58 / 0 / 0 / 0 / 0 |
| delay 21 ms | 0 / 0 / 0 / 0 / 0 | 34 / 0 / 0 / 10 / 38 | 0 / 0 / 0 / 0 / 0 |
| hips at 6 Hz | 0 / 0 / 0 / 0 / 0 | 97 / 15 / 0 / 6 / 10 | 70 / 0 / 1 / 0 / 0 |
| knees at 6 Hz | 66 / 0 / 95 / 0 / 88 | 13 / 67 / 97 / 89 / 0 | 78 / 0 / 46 / 97 / 69 |
| abdomen at 6 Hz | 20 / 4 / 56 / 0 / 45 | 99 / 3 / 66 / 97 / 85 | 94 / 0 / 12 / 92 / 9 |
| arms at 6 Hz | 100 / 0 / 96 / 90 / 96 | 99 / 78 / 90 / 98 / 100 | 100 / 0 / 94 / 99 / 95 |

| Hypothesis (3–200 Hz against ideal) | Difference by pair, seeds 0 / 2 / 3 / 4 | Mean (points) | Verdict (the 0.75 m/s bar gives the same) |
|---|---|---|---|
| P4-H1: better under delay (mean of 9, 12, 15 ms) | +67 / −40 / +54 / +76 | +39 | **inconclusive** |
| P4-H2: better with one slow group (mean of four) | +31 / +2 / +50 / −9 | +18 | **inconclusive** |

- **Second design (secondary).** 3–200 Hz with 25% ideal episodes gives +6 points under delay and +13 with one slow group, both inconclusive. At the 0.75 m/s bar its delay result becomes supported (+27, all four pairs), so that verdict depends on the speed bar: these policies survive the delay but slow to between 0.6 and 1.1 m/s.
- **Statistics.** With four pairs the smallest possible two-sided sign-flip p is 0.125. No significance at 0.05 is claimed. Intervals over start states (in `summary.csv`) are 9 points wide at most and say nothing about training-seed spread.

## 4. What it means

- **The hips are the ideal-motor walker's weak point.** Slowing them alone to 6 Hz stops all five ideal-motor policies. This repeats the Phase 2 finding on new start states and two more seeds.
- **Randomized training moves the weak point instead of removing it.** The worst single group is the knees for seeds 0 and 4, the abdomen for seed 1, and the hips for seeds 2 and 3. Why is not established. These policies always practised with one bandwidth shared by all joints, which is one possible reason. Phase 5 studies this.
- **Seed 2 of 3–200 Hz decides the delay verdict.** It survives 12 ms of delay every time but at about 0.7 m/s. Survival alone would have called this a success.

## 5. Original Phase 4 objectives

| Outline requirement | Outcome |
|---|---|
| Compare robust and nominal training with matched budgets (O4) | Done (E3): equal steps, settings and start states |
| At least three training seeds | Done: five |
| Held-out conditions | Done: untouched start states, plus fault types never trained on |
| Trade-off quantified (H3) | Done: 95% survival and 1 m/s with ideal motors is met by 3 of 5 ideal-motor, 2 of 5 3–200 Hz and 3 of 5 25%-ideal policies |
| Survival and forward progress both required | Done: combined walking success is the main measure |
| Negative and inconclusive results reported (Gate 4) | Done: both held-out hypotheses are inconclusive |

**Answer to the project's central question.** Training under the modelled limit improves robustness to that limit. It carries over only partly to other actuator faults, and it varies a lot between training runs.

## 6. Limits

- Five training seeds, four of them judged in pairs.
- One robot, one algorithm, simulation only. Delay is a pure shift of the command, with no sensor delay.
- The delay levels were chosen knowing from development runs that nobody walks at 30 ms.
- Results come from a Linux cloud machine; earlier phases used a Windows PC. Four E3 conditions repeated here gave the same walking success within 3 points.

## 7. Lessons learned

**What worked**
- Auditing the outline before declaring the phase finished. It showed that "held-out" had been only partly true.
- Freezing the rule before the run. A 20-point mean was required and 18 was found. Without the rule it would have been tempting to call that a success.
- Reporting every seed. The averages hide that 3–200 Hz seed 0 scores 97% with slow hips while seed 2 scores 0%.

**What did not, or was unexpected**
- The 3–200 Hz average falls faster than expected under small delays (61% at 6 ms). Two of five policies walk near 1 m/s and drop below the bar at once.
- Survival and walking success tell different stories for delay. Earlier reports led with survival.

**To revisit (not approved work)**
- Why seed 2 slows down instead of falling.
- Whether training with unequal joint bandwidths removes the weak group.

## 8. Files

`results/phase4/held_out/` holds one JSON per condition with every episode, plus `summary.csv` and `summary.json`. Scripts: `experiments/phase5/sweep.py`, `analyze.py`, `figures.py` and `media.py`, each with the argument `phase4`. Clips: `docs/phase4/videos/`. Cloud compute: about 28 minutes on 4 CPU cores, no GPU.
