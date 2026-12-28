# Phase 5 protocol: mixed actuator dynamics and mechanical constraints

**Version 1.0, frozen 2026-12-26, before any Phase 5 code was run.** Decision D014 (Michael, after ChatGPT's review of the proposal). Commit history is the evidence. Later changes go in dated amendments at the end; nothing above them is edited.

**Permission:** implement and verify the model, then **stop for Michael's review**. The sweeps need that review. Retraining needs a separate approval, whatever the results say.

## 1. Question and scope

> Do SAC policies trained under simplified actuator dynamics remain robust in Humanoid-v5 when joints have different bandwidths and the knees have force, speed and lever-arm limits drawn from published humanoid hardware?

- Humanoid-v5, our SAC, the original reward and the CPU evaluation method stay as they are.
- Force, speed and linkage limits apply to the **knees only**. Other joints get bandwidth limits only.
- The knee is a generic model *inspired by* published hardware. It does not reproduce Tesla Optimus or any other robot.
- Out of scope: other algorithms or robots, ankles, friction, backlash, screw efficiency, heat, battery sag, actuator mass.

## 2. Outcome measures

- **Primary: combined walking success.** An episode counts if it survives the full 15 s **and** averages at least 1.0 m/s. Every hypothesis, robustness label and trigger below uses it.
- **Diagnostics, always shown beside it:** survival, speed of survivors, saturation, tracking error. They explain a result. They cannot replace a failed primary result.
- **Preset sensitivity check:** the same tables with a 0.75 m/s bar, because many policies walk close to 1 m/s. A verdict that changes with the bar is labelled *speed-bar dependent*.

**Policies (15, frozen, final checkpoints):** training seeds 0-4 of *ideal* (ideal motors), *wide* (random 3-200 Hz) and *wide+ideal* (3-200 Hz with 25% ideal episodes).

**Evaluable seeds.** A policy that never walks at 1 m/s with ideal motors cannot lose walking success. Two of the 15 are in this group in E3: *ideal* seed 1 (0.82 m/s) and *wide+ideal* seed 1 (0.60 m/s). They are run and reported in full, but verdicts use the evaluable seeds, fixed now from E3 (at least 50% combined success with ideal motors):

| Family | Evaluable seeds | A verdict needs |
|---|---|---|
| ideal | 0, 2, 3, 4 | all 4 |
| wide | 0, 1, 2, 3, 4 | at least 4 of 5 |
| wide+ideal | 0, 2, 3, 4 | all 4 |

## 3. Model

### 3.1 Signs

| Symbol | Meaning | Positive when |
|---|---|---|
| q | MuJoCo knee angle, range -160 to -2 degrees | the shin swings forward (extension) |
| theta = -q | knee flexion | the knee bends |
| L(theta) | distance between the two actuator pivots | - |
| v = dL/dt | actuator speed | the actuator lengthens |
| F | actuator force | it pushes the pivots apart |
| J(q) = dL/dq | signed lever arm; J = -r(theta) for the crank | - |
| tau | knee torque in MuJoCo's direction (200 x ctrl) | it extends the knee |

With these, v = J(q) dq/dt, tau = J(q) F, and so **tau dq/dt = F v**. The actuator *drives* when F v > 0 and *brakes* when F v < 0.

### 3.2 Bandwidth per joint

The Phase 2 first-order lag, unchanged (exact 3 ms update, interval mean, activation starts at 0), with one cutoff per motor. It acts on the torque command.

### 3.3 Crank

b = 47 mm, d = 259 mm, phi0 = 27.045 degrees:

    L(theta) = sqrt(b^2 + d^2 - 2 b d cos(phi0 + theta))
    r(theta) = dL/dtheta = b d sin(phi0 + theta) / L(theta)

r peaks at exactly b, at theta = 52.5 degrees. Outside about -27 to +153 degrees the formula reaches zero, so r is floored at 5% of its peak; every substep that uses the floor is counted and reported.

### 3.4 Force-speed limit (corrected)

The proposal gave one formula for both directions while its text said braking keeps full force. Those disagreed. The corrected limit has separate signed bounds:

    F_upper(v) = +F_max clip((1 - v/v0) / (1 - kappa), 0, 1)
    F_lower(v) = -F_max clip((1 + v/v0) / (1 - kappa), 0, 1)
    F = clip(tau_command / J(q), F_lower(v), F_upper(v)),    tau = J(q) F

- Pushing while lengthening (v > 0, driving): full force up to v = kappa v0, then a straight line to zero at v0.
- Pushing while shortening (v < 0, braking): the fraction is above 1, so the clip gives full force. No separate rule is needed, and the bound has no jump at v = 0.
- The lower bound is the mirror image.
- Above v0 no driving force is available. A real motor would also resist there; that is left out.
- v is measured at the start of each 3 ms substep and the force is held for that substep.

### 3.5 The three knees: what is constant and what changes

omega0 is the no-load speed setting (rad/s), s the torque setting (1, 0.75 or 0.5), and rho = r(0.7 deg)/b = 0.5518.

| Parameter | Rotary | Linear, peak-matched | Linear, walking-matched | Constant across the three? |
|---|---|---|---|---|
| Lever-arm shape | flat | crank | crank | **Changes** (rotary vs linear) |
| Lever arm at 0.7 deg / at peak | 47 / 47 mm | 25.9 / 47 mm | 25.9 / 47 mm | **Changes** (rotary vs linear) |
| F_max | s x 1,702 N | s x 1,702 N | s x 3,085 N (divided by rho) | **Changes** (walking-matched only) |
| v0 | omega0 x 47 mm | omega0 x 47 mm | omega0 x 25.9 mm (times rho) | **Changes** (walking-matched only) |
| Power scale F_max x v0 | same | same | same | Constant |
| Corner ratio kappa | 0.38 | 0.38 | 0.38 | Constant |
| Bandwidth, reward, observation, policy, body, armature 0.006 kg m^2 | same | same | same | Constant |
| Torque available at 0.7 deg, low speed | s x 80 Nm | s x 44 Nm | s x 80 Nm | Outcome |
| Peak torque available | s x 80 Nm | s x 80 Nm | s x 145 Nm (the command never asks for more than 80) | Outcome |
| No-load knee speed at 0.7 deg | omega0 | 1.81 omega0 | omega0 | Outcome |

So **peak-matched against rotary changes only the lever-arm shape**. **Walking-matched against peak-matched changes only the actuator gearing**: same linkage, same motor power, more force and less speed, as a finer screw lead would give. (The proposal described this as a larger lever arm with the same actuator. Both give the same knee behaviour, but that version would need a linkage longer than the thigh.)

The 0.7 degrees comes from one saved episode of one policy. Each policy's own median flexion will be logged and reported.

### 3.6 Controller, observation, reward, inertia

- The controller knows J(q) and requests F = tau_command / J(q). One diagnostic removes this knowledge and uses the constant matched arm. In that diagnostic alone the knee may receive more than 80 Nm, so its MuJoCo control range is widened.
- The policy observes the torque actually applied. The reward uses the commanded action.
- Reflected inertia (diagnostic): moving mass m at the actuator adds m J(q)^2 at the knee. For the same motor, the rotary joint gets m b^2, peak-matched m r^2, and walking-matched (m/rho^2) r^2. It is implemented as MuJoCo tendon armature, or joint armature for the rotary knee.

## 4. Where the numbers come from

**Specifications**, from the original publication or maker:

| Value | Source | Kind of evidence |
|---|---|---|
| Crank 47 mm, pivot distance 259 mm | [BHR8-J1 knee paper, arXiv 2506.12314](https://arxiv.org/html/2506.12314v1), sec. V-A1 | Design value of the built test platform |
| Linear knee: 250 Nm and 15 rad/s (platform), 286 Nm and 15.5 rad/s (robot) | same, sec. V-A2 and V-B | Measured, computed from motor current and encoder |
| Linear, 4,500 N for 0.5 s | [VLCA testbed, arXiv 1711.01649](https://arxiv.org/pdf/1711.01649.pdf), sec. VII-A | Measured with a load cell |
| Linear, 70 Hz force bandwidth | same, introduction | Authors' statement; no test identified in the text we could read |
| Linear, 7.5 to 20+ rad/s joint speed | same, sec. VI | Calculated from the linkage |
| Linear, 2,225 N and 0.19 m/s; Hoeken linkage arm varies about 5% | [Orekhov, Virginia Tech dissertation, 2014](https://vtechworks.lib.vt.edu/bitstreams/cad333b5-3135-419f-9ad0-b3e2b4b0e6ea/download), secs. 2-3 and 3-2-3 | Stated; measured or calculated not specified |
| Linear knee torque peaks near 55 deg; fastest with a straight leg | [Lohmeier et al., LOLA](https://scispace.com/pdf/humanoid-robot-lola-research-platform-for-high-speedwalking-1cvfa2ow7u.pdf), sec. 3.2 | Stated design property |
| Corner 9.48 and no-load 25.03 rad/s, 97 Nm | [Spot RL paper, arXiv 2504.17857](https://arxiv.org/html/2504.17857), Table I | **Fitted** to robot data by optimization, not measured directly |
| Rotary knee, 90 Nm (G1) and 120 Nm (G1 EDU) | [Unitree G1 page](https://www.unitree.com/g1) | Maker's maximum rating |
| Rotary, 103.7 Hz motor driver to foot force | [Wensing et al., MIT Cheetah actuator](https://fab.cba.mit.edu/classes/865.18/motion/papers/mit-cheetah-actuator.pdf), Table I | Measured |
| Rotary, 70 Hz closed loop (13 Hz passive) | [Paine et al., Valkyrie](https://sites.utexas.edu/hcrl/wp-content/uploads/sites/3888/2016/01/jfr-valkyrie-actuator-control-final.pdf) | Measured, elbow |
| Rotary, about 5 Hz open loop, 22 Hz with a force sensor | [Tregear et al., arXiv 2605.24127](https://arxiv.org/pdf/2605.24127.pdf), Table IV | Measured |
| Optimus: 3 rotary and 3 linear designs; knee linkage lowers peak force | [Tesla AI Day 2022 transcript](https://stockanalysis.com/stocks/tsla/transcripts/32847-ai-day-2022/), [WO2024073135A1](https://patents.google.com/patent/WO2024073135A1/en) | Maker's description. The force and torque numbers in circulation come from secondary sources, so **we use none of them** |

**Modelling assumptions**, ours and not from any source:

| Assumption | Reason |
|---|---|
| phi0 = 27.045 deg | Puts peak leverage at 52.5 deg, near LOLA's 55 |
| A straight-line force-speed limit with kappa = 0.38 for all knees | Simplest usual form. Spot's fitted ratio, 9.48/25.03, is from a quadruped |
| 80 Nm peak | Humanoid-v5's own limit, about 1.9 Nm/kg |
| No-load speeds 30, 25, 20, 15, 10 rad/s; torque 100, 75, 50% | 25 is near Spot's fit and 15 near BHR8-J1's measured speed; the lowest levels are stress tests |
| 60 and 20 Hz in the combined systems | Near the 70 Hz units, and near the 22 Hz one |
| 20 and 40 kg reflected mass | Order-of-magnitude guess; no published motor inertia was found |
| First-order lag, perfect geometry knowledge, no losses | Kept from Phase 2, or left out to limit scope |

A linear drive is never given a lower bandwidth or speed because it is linear.

## 5. Experiments

Start states 6000-6049 (new) for 5A and 5B.

**5A, 73 cells x 15 policies x 50 = 54,750 episodes**

- ideal; all 15 other fast/slow combinations of hips, knees, abdomen and arms at 10 Hz and at 6 Hz (31 cells);
- one group slow, one group fast, all slow, at 20 Hz and 4 Hz (18);
- single axes: hip x, z, y and abdomen x, y, z at 20, 10, 6, 4 Hz, both sides together for the hips (24).

**5B, 80 cells x 15 x 50 = 60,000 episodes**

- 3 knees x torque 100, 75, 50% x no-load speed unlimited, 30, 25, 20, 15, 10 rad/s (54);
- 3 knees x unlimited, 25, 15 rad/s x all joints at 20 and 10 Hz (18);
- 3 knees x 20 and 40 kg reflected mass, no force or speed change (6);
- 2 linear knees without geometry knowledge, 100% torque, unlimited speed (2).

**5C, once, set F, 12 cells x 15 x 100 = 18,000 episodes, plus up to 1,000 for H2**

1. ideal; all joints at 10 Hz; all joints at 6 Hz.
2. The most damaging single group at 10 Hz and at 6 Hz, and the most damaging pair at 10 Hz. "Most damaging" = lowest mean combined success over the 13 evaluable policies in 5A.
3. Each knee at 100% torque and 25 rad/s, ideal bandwidth.
4. Combined systems: each of those knees, with hips and abdomen at 20 Hz and knees and arms at 60 Hz.
5. For H2: each *wide* seed's own worst single group at 10 Hz and at 6 Hz, chosen in 5A.

The selected cells are committed before set F is opened.

## 6. Hypotheses

A 20-point margin is used because 50-episode cells carried up to about 15 points of noise in Phase 2.

| | Hypothesis | Supported if (combined success) | Data |
|---|---|---|---|
| H1 | The hips matter most for *ideal* policies | the hips have the largest Shapley share of the loss at 10 Hz in all 4 evaluable seeds | 5A |
| H2 | One slow joint group can be worse than slowing every joint equally, for *wide* policies | at 10 Hz, the seed's worst group alone is at least 20 points **below** all joints at 10 Hz, in at least 4 of 5 seeds. The 6 Hz result is secondary | set F |
| H3 | Knee geometry costs little when matched where the policy walks, and much when matched at peak | at 25 rad/s, against rotary: peak-matched loses at least 20 points **and** walking-matched less than 10, in all 4 evaluable *ideal* seeds | set F |
| H4 | Bandwidth training carries over to combined systems | *wide* scores higher than *ideal* in all 4 evaluable seed pairs and by at least 20 points on average, in at least 2 of the 3 combined systems | set F |

**Not supported** if the opposite holds by the same margin; otherwise **inconclusive**.

**H2 is exploratory until set F confirms it.** The saved data that suggested it look like this (E040 and Phase 3 sweeps, start states 4000-4049, 50 episodes per value, worst of eight cells picked afterwards):

| *wide* seed | Condition | Survival | Combined success | Speed of survivors |
|---|---|---|---|---|
| 0 | knees at 6 Hz / all at 6 Hz | 12 / 98% | 12 / 88% | 1.47 / 1.08 m/s |
| 1 | abdomen at 10 Hz / all at 10 Hz | 0 / 98% | 0 / 90% | none / 1.09 m/s |
| 2 | hips at 6 Hz / all at 6 Hz | 0 / 100% | **0 / 0%** | none / 0.64 m/s |

With walking success as the measure, **the pattern appears in two of three seeds, not three**: seed 2 only shuffles when every joint is slow. Even a confirmed H2 would show *that* mismatch hurts these policies, not *why*. Lack of mixed-bandwidth experience in training, timing between joints, and each policy's own gait would all remain possible.

**Statistics.** The training seed is the unit of evidence. Bootstrap intervals over start states are shown separately from the spread over seeds. With four or five pairs the smallest two-sided sign-flip p is 0.125 or 0.0625, so no significance at 0.05 is claimed.

**Robustness labels** (per family and condition, change from the same policy's ideal-motor combined success, evaluable seeds as in section 2): *robust* if it falls by 10 points or less, *not robust* if it falls by 20 or more, otherwise *inconclusive*.

## 7. Model checks (run now)

| | Check | Pass level |
|---|---|---|
| V1 | All effects off, through the new code path, 3 full episodes | observations, rewards and endings bit-identical to Humanoid-v5 |
| V2 | One shared bandwidth (10 Hz), and hips only (6 Hz), no knee limits | bit-identical to the Phase 2 filter and to the E035 joint-group code |
| V3 | L(theta) and J(q) against a MuJoCo tendon between the same pivots, -15 to 145 deg | error below 1e-6 m and 1e-6 m/rad |
| V4 | Signs: positive ctrl accelerates q upward and moves the foot forward; F v = tau dq/dt; a native MuJoCo tendon motor with force F gives the same accelerations | relative power error below 1e-9; acceleration difference below 1e-6 relative |
| V5 | Force-speed limit in all four quadrants, against a separately written driving/braking version, 1,000,000 random states | difference below 1e-9 Nm; full braking force everywhere; zero driving force at and above v0 |
| V6 | Section 3.5 table: matched torque, no-load speed and power scale | relative error below 1e-9 |
| V7 | Closed loop with limits: applied torque inside the bounds at every substep; observed knee torque = applied torque; reward uses the command; no state carried across resets | violation below 1e-9 Nm; observation and reward error below 1e-9; repeated episode identical |
| V8 | Reflected inertia: change of the knee entry of the mass matrix | equals m J^2 within 1e-9 kg m^2 |
| V9 | Time step: same commands replayed at a 10 times finer step for one policy step | knee-angle difference below 1e-3 rad |
| V10 | Chatter: policy steps with constant command where the applied knee torque reverses direction at all four substep changes by more than 4 Nm each | fewer than 1% of policy steps |

The three closed-loop episodes use old development start states 1000-1002. They test the code and are not performance results. A failed check is reported, diagnosed and not relaxed.

## 8. Retraining

Capped at five runs. **It never starts automatically.** Meeting the trigger only allows a request to Michael.

- **Trigger (set F):** *wide* falls by at least 20 points of combined success from its own ideal-motor value, in at least 4 of 5 seeds, in a combined system, a mixed-bandwidth cell, or its own worst-group cell.
- **Recipe:** *wide*, seeds 0-4, with bandwidth drawn separately per joint group, plus randomized knee limits only if a knee condition met the trigger. SAC settings unchanged. The existing *wide* runs are the matched control.
- **Judged on set R, not set F.** Set F may influence the decision to retrain, so it is spent. On set R the retrained policies, the *wide* control and the *ideal* reference all run once, on the same 12 cells (18,000 episodes).
- **Success on set R:** at least 20 points above the paired control in the triggering condition in at least 4 of 5 seeds, and the ideal-motor bar (95% survival and 1.0 m/s) met by at least as many seeds as the control.

## 9. Reserved start states

Drawn by `experiments/phase5/seeds.py` from 100000-999999 without the 300 used in earlier phases.

**Set F (5C, once):** `default_rng(20261226)`

```
100520 108144 116934 123347 131183 134974 139488 143139 149360 168875
206137 211421 211667 215928 254809 255091 255713 268157 269280 287677
292723 298427 306210 309716 313427 332546 345380 346688 349237 352131
354956 358186 363525 364160 366450 370519 385023 401018 406955 407935
416689 419581 425795 435632 439837 440323 440808 441382 441712 454634
461208 481459 481513 486481 488997 489887 494329 527263 530310 552685
561920 565039 565793 576075 599099 599329 621731 640138 647093 660486
667198 683804 687086 689313 710635 732099 742654 748735 754993 790361
797044 797483 813355 821986 824182 840784 843510 849986 851314 858333
864918 867848 868225 881894 893054 914394 920834 953899 978190 994598
```

**Set R (only if retraining is approved, once):** `default_rng(20261227)`

```
130695 134538 137313 146217 156001 159895 162939 163919 168080 170474
202288 208937 217433 224910 225512 227710 232941 235382 251031 310776
319964 327754 333897 334859 336341 349875 353522 372667 375897 388884
396913 412289 412425 415896 442821 459074 465795 471439 482893 484768
490644 503048 510603 513891 518093 530123 540072 565648 569937 597266
607002 616516 617475 629616 631625 644666 650269 662411 674220 677400
679243 688011 690436 692908 696707 701549 703924 706653 724657 726296
745544 757271 766205 780820 799317 814873 816878 824030 825541 838542
845213 845245 854113 857735 859811 879166 887128 892210 896026 904794
906425 915474 934206 956058 956190 968625 970300 971686 988507 996368
```

## 10. Order and stops

1. Freeze this protocol. 2. Implement and run V1-V10. **STOP: Michael reviews the verification.** 3. 5A and 5B. 4. Commit the selected cells, then 5C once. **STOP: joint review of the results.** 5. Retraining only with separate approval. 6. Final report with lessons learned.

Estimated compute: 3 to 7 h of CPU for steps 3 and 4. Retraining, if approved: 8 to 10 GPU-h plus about 0.5 h of CPU.

## Amendments

### Amendment 1 (2026-12-27, before any model check or sweep was run)

- **Permission (D015).** On 2026-12-26 Michael approved completing Phases 4 and 5, with the verification done before the full sweeps. So the first STOP in section 10 becomes: the sweeps start only if V1-V10 pass; a failure stops the work and is reported. The STOP before retraining is unchanged: it still needs a separate approval.
- **Where it runs.** The PC was not connected, so the episodes run in a Linux cloud container (4 CPU cores, Python 3.13, MuJoCo 4.2.0, Gymnasium 1.4.0, NumPy 2.4.6) instead of on Windows. MuJoCo and Gymnasium versions are those of the earlier phases. Trajectories are not bit-identical across machines (chaotic contact dynamics), so 4 conditions of the E3 test (400 episodes) are first repeated and compared with the PC's saved results.
- **Added detail.** V2 also covers the pure delay needed by the Phase 4 held-out test, against the E035 delay code. V9 is also run without knee limits, to show how much of any difference comes from MuJoCo's own time step.
- **Phase 4.** The missing held-out test has its own frozen protocol, `docs/phase4/HELD_OUT_PROTOCOL.md`, and its own start states.

No hypothesis, threshold, condition or start state above is changed.

### Amendment 2 (2026-12-27, before any Phase 5 sweep was run)

- **V9 failed.** Its pass level (1e-3 rad after one policy step) is exceeded on about 23% of policy steps. The original Humanoid-v5 without the knee model fails the same way (23%, up to 0.014 rad), because MuJoCo's contacts and joint stops do not converge to that level at 3 ms. Holding the knee limit for 3 ms adds up to 0.011 rad by itself. The level is **not** relaxed and the check stays failed. `experiments/phase5/v9_diagnosis.py` measured the effect on walking success on old development start states: 4 points or less per knee type. Whether the sweeps start despite this is Michael's decision.
- **Two checks failed at first and were fixed.** V8: MuJoCo's XML export rounds to 6 digits, which changed the reflected inertia by 2e-7 kg m^2; the original XML text is now edited instead. V7: the log recorded a saturated command as float32(0.4), 1.2e-6 Nm above what MuJoCo applies after clipping; only the log was wrong.
- **Wording made exact** ("the opposite holds by the same margin", section 6). H2 is *not supported* if the worst group alone is at least 20 points **better** than all joints slow in at least 4 of 5 seeds. H3 is *not supported* if peak-matched loses less than 10 points in all 4 seeds, or walking-matched loses at least 20 in all 4. H4 is *not supported* if *ideal* leads by the stated rule in at least 2 of 3 systems.

### Amendment 3 (2026-12-27, frozen before the check it describes was run)

**Decision D016 (Michael, after GPT's review of the failed check V9): wait, and run one narrow time-step check first.** The question is not whether trajectories agree at 3 ms and 0.3 ms (they do not, in the stock simulator either) but whether Phase 5's **comparisons** agree.

**Design** (`experiments/phase5/timestep_check.py`). Every condition runs at 3 ms and at 0.3 ms with the same 13 evaluable policies, the same 100 start states (3000-3099, old development ones, not those of the sweeps), 15 ms decisions and 15 s episodes. At 0.3 ms the motor lag and the knee limit are also updated every 0.3 ms. 8 conditions x 13 x 100 x 2 = 20,800 episodes.

| Role | Conditions |
|---|---|
| Reference | stock Humanoid-v5, ideal motors |
| 5A | all joints at 10 Hz; hips only at 10 Hz; abdomen only at 6 Hz |
| 5B | the three knees at 75% torque and 15 rad/s; one combined system (peak-matched knee at 100% and 25 rad/s, hips and abdomen at 20 Hz, knees and arms at 60 Hz) |

**Measure.** Degradation = walking success of the reference minus that of the condition, *at the same time step*. D = degradation at 0.3 ms minus degradation at 3 ms, in points. Intervals: 95%, bootstrap over start states, kept paired across policies, conditions and time steps. They do not cover training-seed variation.

**Acceptance, per condition**

1. *Tolerance (all 13 policies).* **Consistent:** D is within 5 points and its interval within 10. **Material:** the whole interval lies outside +-5 points. Otherwise **unresolved**.
2. *Families.* Material if a family's whole interval for D lies outside +-5 points.
3. *Reversals.* Compared at both steps: the three 5A conditions with each other and the three knees with each other (per family and over all policies), and *wide* against *ideal* in every condition. Material if the order reverses and the difference excludes zero at both steps. A change of order without that is reported as a tie.
4. *Thresholds.* Robustness labels (section 6) at both steps, per family. A flip between *robust* and *not robust* is material. A move to or from *inconclusive* is listed and examined.

**Consequence.** A study is numerically consistent if all its conditions are consistent under rule 1 and nothing is material under rules 2-4. Both consistent: 5A and 5B run at 3 ms, with the numerical limitation stated in the report. Only 5B not: 5A runs, 5B is investigated separately. 5A not: nothing runs and Michael decides. *Unresolved* counts as not consistent. MuJoCo and the knee model are not changed to pass.

Also reported: walking success at the 0.75 m/s bar, survival, speed and saturation at both steps. V9 itself stays failed.

### Amendment 4 (2026-12-28, after the 5B sweep, before the repeat it describes)

**Four 5B conditions are invalid and are repeated: the two linear knees with 20 and 40 kg of reflected mass.** All 15 policies fell within about 2 s in all of them, although the added inertia at the knee is smaller than in the rotary version, where they walk.

- **Cause.** The linear drive's inertia is a MuJoCo tendon with armature. The motion is right (mass matrix error 3e-15, velocity term error 1e-10). But MuJoCo also reports the tendon's inertia force as an *external force* on thigh and shin (`cfrc_ext`), and Humanoid-v5 feeds that to the policy as contact force. The policies saw hundreds of newtons with no foot on the ground.
- **Evidence.** Ideal-motor seed 0, start states 6000 to 6002: 126, 61 and 127 steps with the reported forces, 1000 each when it sees contact forces only, and 1000 each with the same inertia written without a tendon.
- **Fix.** For these conditions `cfrc_ext` is rebuilt from the contacts. New check V11: on the stock humanoid the rebuilt values equal MuJoCo's exactly, and without contact the policy sees zero.
- **What is repeated.** Only these four, same policies and start states, as `*_20kg_v2` and `*_40kg_v2`. The first files stay in place, marked invalid. No other condition uses a tendon, so nothing else changes, 5C included.
- **Why the checks missed it.** V8 tested the inertia, not what the policy observes.
