# Project Telos: Phase 5 report: unequal motors and linear knees

Michael Arrant · Project Telos · 2026-12-28

Earlier phases gave every joint the same motor bandwidth. Real humanoids mix actuator types. Phase 5 asks which joints need fast motors, what a linear knee drive changes, and whether bandwidth training carries over. No policy was trained. The protocol was frozen beforehand, with four dated amendments: `docs/phase5/PROTOCOL.md`.

**Main measure: walking success.** An episode counts if the robot survives 15 s **and** averages at least 1.0 m/s.

## 1. Summary

- **Hip lag is most damaging for evaluable ideal-trained policies (H1 supported).** Slowing only the hips to 10 Hz nearly eliminates walking success. Arm-only lag had little observed effect in these tests.
- **Unequal motors can be worse than slow motors.** With all joints at 6 Hz, four of five 3–200 Hz policies walk in 71 to 97% of episodes. With only their worst joint group at 6 Hz they reach 0 to 12%. At 10 Hz, the preset test (H2), three of five show the effect and four were needed: **inconclusive**.
- **Gearing strongly affected the simulated knee comparisons.** A linear knee matched where the policy walks does as well as the rotary one, or better at half torque. Matched at its peak it is usually the weakest. At full torque the difference is small, so H3 is **inconclusive**.
- **Bandwidth training helps on average in combined systems, not reliably.** The gains are 24, 15 and 25 points, but one or two of four seed pairs go the other way: H4 is **inconclusive**. At a 0.75 m/s bar it is supported.
- **The preset trigger for retraining is met** for unequal joint groups, not for the combined systems. No retraining was done; it needs separate approval.

![Final test](../figures/p5c_final.png)

Each marker is one training seed, 100 start states. Bars: mean of the judged seeds. Hollow markers: two policies that never reach 1 m/s, shown but not judged.

## 2. Method

- **Policies:** the 15 frozen policies of Phase 4, training seeds 0 to 4 of three designs: ideal motors, random 3–200 Hz, and 3–200 Hz with 25% ideal episodes.
- **5A:** 73 bandwidth settings over four joint groups (hips, knees, abdomen, arms) and single axes.
- **5B:** 80 knee settings: three knee drives, torque, speed limit, all joints slow, added motor mass.
- **5C:** 12 settings (knee and control conditions fixed in the protocol, damaging groups selected from 5A by the preset rule), committed before testing **once** on 100 fresh start states, plus each 3–200 Hz policy's own worst joint group.
- **Knee model:** force falls in a straight line above 38% of the no-load speed when the drive pushes the motion, and stays full when it brakes. Lever arm and geometry come from a published linear knee. This is not a copy of any company's robot.
- **Checks before the sweeps:** nine of ten model checks passed. The tenth (V9, time step) failed, in the unmodified humanoid too. A separate test of 20,800 episodes then showed that the losses agree between 3 ms and 0.3 ms physics within 3.6 points (`docs/phase5/TIMESTEP_CHECK.md`).

## 3. Study 5A: which joints need fast motors

73 bandwidth settings, 15 policies, 50 start states: 54,750 episodes.

![All combinations of slow joint groups](../figures/p5a_combinations.png)

Each cell is one policy. Columns are training seeds 0 to 4. Two policies (seed 1 with ideal motors, seed 1 with 25% ideal) never reach 1 m/s and are not judged.

**H1 is supported: the hips matter most for policies trained with ideal motors.** Slowing only the hips to 10 Hz leaves 0 to 2% walking success in every one of them. The hips carry 59.8 to 86.5 points of the loss (Shapley share, average over every order of slowing the groups), the abdomen 6 to 32, knees and arms almost nothing.

![Share of the loss credited to each joint group](../figures/p5a_shares.png)

- **It is the forward-backward hip axis.** Slowing hip flexion alone to 10 Hz leaves ideal-motor policies at 14%. Slowing the sideways hip axis leaves 84%, the twist axis 96%.
- **Slow arms had little observed effect.** At 4 Hz the averages stay between 92 and 98%.
- **Fast hips are not enough at low bandwidth.** With only the hips fast, ideal-motor policies keep 72% when the rest runs at 10 Hz, 22% at 6 Hz and 0% at 4 Hz.

**For randomized training, more slow joints can be better than fewer.** With only the hips at 6 Hz, the 3–200 Hz policies average 25%. With hips and knees slow it is 64%, with everything slow 70%. For seed 4 the knees alone at 6 Hz give 0% and all joints give 98%. H2 tests this on fresh start states (section 5).

![One group slow, or one group fast](../figures/p5a_one_group.png)

- **Average success is not always highest with fast motors.** The 3–200 Hz average is lower with all joints at 20 Hz (64%) than at 10 Hz (77%). Two seeds cause it: seed 1 drops to 20% and seed 2 to 0%, both while staying upright, so they are slow rather than falling. At the 0.75 m/s bar the picture changes, and those cells are marked as speed-bar dependent in `summary.csv`.

## 4. Study 5B: rotary and linear knees

80 conditions, 15 policies, 50 start states: 60,000 episodes, four conditions repeated after a fault (end of this section). The hips, abdomen and arms keep ideal motors unless stated.

The three knees share the same force–speed power scale (maximum force × no-load speed); actual mechanical power varies with the operating point. They differ as follows:

- **Rotary:** constant lever arm.
- **Linear, peak-matched:** equals the rotary knee at its best angle (52.5° bent). Nearly straight, where these policies walk, it has 55% of the torque.
- **Linear, walking-matched:** equals the rotary knee nearly straight. It gets there with 1.8 times the force and 0.55 times the rod speed.

![The three knees](../figures/p5b_model.png)

![Walking success by knee, torque and speed limit](../figures/p5b_knees.png)

- **Ideal-motor policies hardly notice the knee at full torque.** All three knees stay between 90 and 98%, even with a 10 rad/s speed limit. At half torque the order becomes clear: walking-matched 85 to 96%, rotary 74 to 90%, peak-matched 60 to 68%.
- **Geometry decides more than "linear or rotary".** With unlimited speed, the walking-matched linear knee equals the rotary one at full torque (96 against 96% for ideal-motor training, 91 against 89% for 3–200 Hz) and is as good or better at half torque. The peak-matched one is the weakest of the three for the ideal-motor and 3–200 Hz families in 33 of 36 cells.
- **Randomized-bandwidth policies depend more on the knee.** Peak-matched at half torque leaves the 3–200 Hz family between 22 and 29%. Seed 4 falls from 100 to 4% as soon as the peak-matched knee is fitted, at full torque and unlimited speed.
- **Speed limits hurt mainly the randomized families.** From no limit to 10 rad/s at full torque, the rotary knee costs ideal-motor training about 1 point, 3–200 Hz training 15 and the 25%-ideal design 44.
- **Slow motors dominate a limited knee.** With every joint at 10 Hz, ideal-motor policies score 5 to 11% whichever knee they have. 3–200 Hz policies keep 59 to 79%.

**A policy that walks on nearly straight legs** (median knee angle below 2° for most policies) asks for torque where a crank linkage gives least. That is why the matching angle matters so much. A policy that walks with bent knees could rank the knees differently.

**Heavier motors.** 20 kg of moving mass at the actuator leaves ideal-motor policies at 94% with any knee. The 3–200 Hz family drops to 84% (rotary), 68% (peak-matched) and 62% (walking-matched). At 40 kg the walking-matched knee falls to 13%, because its gearing multiplies the mass by 3.3. The masses are guesses, so this shows a direction, not a design limit.

**A drive that does not know its own lever arm** costs the walking-matched knee 11 points for ideal-motor and 22 for 3–200 Hz training. For the peak-matched knee it changes 5 points or less.

**A fault, found and repaired.** The four linear knees with added mass first gave 0% for all 15 policies. The motion was right, but MuJoCo reported the motor's inertia force as an outside push, and the policy read it as ground contact. Contact forces are now rebuilt for these conditions, a new check (V11) covers it, and the four were repeated. The faulty files are kept and marked (Amendment 4). No other condition uses that part of the model.

## 5. Study 5C: the one-time final test

18,600 episodes on untouched start states.

| Hypothesis | Rule (short) | Result | Verdict by preset rule |
|---|---|---|---|
| H1 hips matter most for ideal-motor policies (5A data) | largest share in all 4 judged seeds | 59.8 to 86.5 points in all 4 | **supported** |
| H2 one slow group can be worse than all slow, 3–200 Hz, 10 Hz | at least 20 points worse in 4 of 5 seeds | 11 / 79 / 0 / 50 / 55 points worse | **inconclusive** |
| H2 at 6 Hz (secondary) | same | 79 / 68 / 0 / 85 / 97 points worse | supported |
| H3 peak-matched knee costs much, walking-matched little | at least 20 and less than 10 points in all 4 | peak 0 / 11 / 3 / −1; walking 1 / −1 / 2 / 1 | **inconclusive** |
| H4 3–200 Hz beats ideal-motor training in combined systems | all 4 pairs and 20 points on average, in 2 of 3 systems | see below | **inconclusive** |

- **H2:** seed 2 cannot show the effect because it already scores 0% with all joints slow. It stays upright but walks below 1 m/s.
- **H3:** the walking-matched half of the claim held. The peak-matched knee was simply not costly at full torque. In 5B it cost ideal-motor policies 14 to 25 points at half torque and 9 or less otherwise, and this test did not include half torque.

Combined systems have hips and abdomen at 20 Hz, knees and arms at 60 Hz, and a knee drive with 100% torque and 25 rad/s. Walking success, seeds 0 / 1 / 2 / 3 / 4:

| Knee drive (matching) | Ideal motors | Random 3–200 Hz | 3–200 Hz + 25% ideal | 3–200 Hz minus ideal, judged pairs |
|---|---|---|---|---|
| rotary | 95 / 0 / 43 / 39 / 61 | 100 / 21 / 35 / 98 / 100 | 100 / 0 / 97 / 61 / 43 | +5 / −8 / +59 / +39, mean +24 |
| peak-matched | 96 / 0 / 35 / 46 / 66 | 99 / 24 / 96 / 99 / 8 | 100 / 0 / 93 / 78 / 82 | +3 / +61 / +53 / −58, mean +15 |
| walking-matched | 96 / 0 / 51 / 34 / 64 | 100 / 23 / 43 / 100 / 100 | 100 / 0 / 98 / 35 / 30 | +4 / −8 / +66 / +36, mean +25 |

- **H4 depends on the speed bar.** At 0.75 m/s the rotary and walking-matched systems pass and the hypothesis is supported. At 1.0 m/s seed 2 walks slightly too slowly.
- **Statistics.** With four pairs the smallest possible two-sided sign-flip p is 0.125. No significance at 0.05 is claimed.

**Retraining trigger.** It asks for a loss of at least 20 points in 4 of 5 seeds of 3–200 Hz training. Met by hips at 6 Hz and by each seed's worst group at 10 and at 6 Hz. Not met by any combined system.

## 6. What it means

- **Hip flexion was most sensitive for these ideal-actuator-trained simulated policies.** The tested arm-only lag had little effect; this is not a hardware design prescription.
- **Shared-bandwidth training did not reliably transfer to unequal-joint conditions.** Lack of mixed-bandwidth training is a plausible explanation, not a demonstrated cause. Separate bandwidths per joint group in training would be the direct test.
- **Matching a linear knee is a design decision, not a detail.** Where the leg spends its time sets the right gearing.

## 7. Limits

- Five training seeds, four judged in most comparisons. One robot, one algorithm, simulation only.
- Limits apply to the knees only. Hips, abdomen and arms have bandwidth limits but no force-speed limit.
- Knee parameters mix published values and stated assumptions (protocol, section 4). The straight force-speed line and the moving masses are assumptions.
- These policies walk on nearly straight legs. Other gaits could rank the knees differently.
- At 3 ms physics, losses are understated by about 1.5 points on average. Differences of 5 points or less between the two linear knees are ties.
- 5A and 5B used 50 start states per cell and are exploratory apart from H1.

## 8. Lessons learned

**What worked**
- **Checking the comparison, not only the trajectory.** The failed time-step check looked like a stop sign. Testing whether losses change answered the question that mattered.
- **Doubting a clean zero.** 0% for all 15 policies led to a real fault within minutes.
- **Rehearsing the one-time test** on old start states before spending the new ones.
- **Reporting each seed.** Seed 4 of 3–200 Hz training walks with two of the knees and fails with the third. The average hides it.

**What did not**

| Problem | Effect | Fix |
|---|---|---|
| The checks covered motion, not what the policy observes | 3,000 invalid episodes | V11 added, conditions repeated |
| H3 was tested at full torque only | The knees hardly differ there | Reported as inconclusive; half torque is in 5B |
| H2 needed 4 of 5 seeds, but one seed cannot show the effect | A strict rule with little room | Kept as written |
| MuJoCo's file export rounds to 6 digits | Inertia wrong by 2e-7 (V8) | Edit the original file's text |

**To revisit (not approved work)**
- Training with separate bandwidths per joint group.
- Policies that walk with bent knees.
- Force-speed limits on the hips, the joints that matter most.

## 9. Files

`results/phase5/` holds one JSON per condition with every episode, and a `summary.csv` and `summary.json` per study. Code: `experiments/phase5/`. Figures: `docs/phase5/figures/`. Compute: about 7.2 hours on 4 cloud CPU cores, no GPU.
