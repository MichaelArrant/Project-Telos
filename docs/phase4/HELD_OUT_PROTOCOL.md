# Phase 4 held-out test: protocol

**Frozen 2026-12-27, before any episode of this test was run.** Decision D015 (Michael approved completing Phase 4's outstanding experiments). It closes the gap found in [PHASE4_AUDIT.md](PHASE4_AUDIT.md): actuator conditions that **no policy trained on**, on **untouched start states**, for **all five training seeds** of all three designs.

**Question.** Does the benefit of random-bandwidth training carry over to actuator faults of a different kind?

**Conditions (12).** No policy trained on delay or on joints with unequal bandwidth.

1. Ideal motors.
2. Pure delay of the motor command, no lag: 3, 6, 9, 12, 15, 18, 21 ms. (Earlier development runs scored 0% walking success for every policy at 30 ms and above, so those levels are left out.)
3. One joint group at 6 Hz, the rest ideal: hips, knees, abdomen, arms.

**Policies.** The same 15 frozen final checkpoints as Phase 5: seeds 0-4 of *ideal*, *wide* (3-200 Hz) and *wide+ideal* (3-200 Hz with 25% ideal episodes).

**Start states.** 100 new ones, set H: `default_rng(20261228)`, 100000-999999 without the 300 used earlier and without Phase 5's sets F and R (`experiments/phase5/seeds.py`). Used once.

**Size.** 12 x 15 x 100 = 18,000 episodes.

**Primary measure.** Combined walking success: survives 15 s **and** averages at least 1.0 m/s. Survival and speed are diagnostics. The 0.75 m/s sensitivity table and the evaluable seeds are those of the Phase 5 protocol, section 2.

**Verdicts**, each for *wide* against *ideal*, training seeds paired (0, 2, 3, 4 evaluable in both):

| | Statement | Supported if |
|---|---|---|
| P4-H1 | *Wide* training helps under pure delay | mean combined success over 9, 12 and 15 ms is higher in all 4 pairs and by at least 20 points on average |
| P4-H2 | *Wide* training helps when one joint group is slow | mean combined success over the four 6 Hz groups is higher in all 4 pairs and by at least 20 points on average |

**Not supported** if *ideal* leads by the same rule; otherwise **inconclusive**. The same comparison for *wide+ideal* is reported as secondary.

**What we already know.** Development runs with seeds 0-2 suggest P4-H1 will not hold for every seed: *wide* seed 2 survives a 9 ms delay but walks below 1 m/s, while *ideal* seed 2 still walks. The rule was not softened for this.

**Set H:**

```
103265 107210 120389 121813 133175 179470 180449 181413 189937 203357
204338 206188 206502 207439 209950 262353 264830 267172 268040 282202
284490 302824 303167 312368 321188 324126 326688 327112 335021 352977
360651 371807 397317 406189 410214 419699 424944 431671 436634 445106
447604 450563 454231 473990 486822 488604 494506 496641 505299 506884
521153 526494 529762 539711 544020 559919 591336 606186 614710 617852
620190 642343 643425 650867 657705 683420 685755 686765 704030 704768
710736 719614 752123 758244 762612 775651 777343 785369 792133 799167
806690 859374 870995 873121 896056 909766 926336 927343 930594 936504
951811 953720 954940 959832 964484 977320 987266 990500 993973 998242
```
