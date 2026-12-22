# E026: Is saturation a cause or a consequence of falls? Gait quality, quantified (D008 items 2 and 5)

- **Setup:** CPU only. Final checkpoints of 7 policies: ours at 256 envs (s0–s2), ours with the std cap (s0, s1), and SB3 (s0, s1). Each plays 50 development seeds (2000–2049), deterministic, on CPU MuJoCo Humanoid-v5.
- **Script:** `experiments/fall_gait_analysis.py`
- **Raw per-step data** (actions, joint angles, joint velocities, joint torques, raw foot contacts, torso height and tilt, forward velocity): `data/e026/*.npz`. This is on local disk and git-ignored because of its size.
- **Summary:** `results/stage2/falls/e026_summary.json`
- **Figures** (`reports/fall_figures.py`, copied to `docs/figures/phase1/`):
  - `e026_fall_examples.png`: one fall each, ours and SB3. Panels: commands for all 17 actuators, knee and hip angles, joint velocities, foot contacts, torso height.
  - `e026_saturation_aligned.png`: saturation aligned to the instability onset, all falls, against time-matched survivors.
  - `e026_gait_quality.png`: gait-quality metrics per policy.
- **Compute:** CPU, about 2.6 min per pass (run twice after a torque-indexing fix, below).

## Cause or consequence

**Instability onset.** This is the last moment before termination at which torso height and tilt were still inside the policy's own normal band. The band is the 5th–95th percentile over that policy's surviving episodes. From onset to termination takes 0.3–1.0 s.

| policy | falls / 50 | early falls (onset < 2 s) | saturated, 1 s before onset | survivors, same window | saturated after onset |
|---|---|---|---|---|---|
| ours 256 s0 | 29 | 6 | **0.65** | 0.39 | 0.94 |
| ours 256 s1 | 4 | 4 | 0.38 | 0.27 | 0.86 |
| ours 256 s2 | 6 | 0 | **0.43** | 0.35 | 0.80 |
| cap s0 | 8 | 8 | 0.36 | 0.33 | 0.66 |
| cap s1 | 2 | 1 | 0.63 | 0.39 | 0.87 |
| SB3 s0 | 1 | 1 | 0.48 | 0.19 | 0.95 |
| SB3 s1 | 1 | 1 | 0.22 | 0.21 | 0.63 |

**Reading:**

1. **Both, with a time order.**
   - During the fall itself (after onset), 63–95% of actuators sit at their limit in every policy, SB3 included. That part is a recovery/flailing response.
   - Averaged over our 49 falls, saturation is already above survivors 2 s before onset (0.44 vs 0.38). It climbs steadily to about 0.75 at onset, *before* the torso visibly leaves its normal band (aligned figure). So saturation is an early warning, and plausibly part of the cause.
2. **There are two kinds of falls.**
   - *Mid-walk falls* (most of ours 256 s0 and s2): saturation clearly leads the loss of balance (0.65 vs 0.39 for s0).
   - *Start-up falls* (onset within the first 2 s; all of cap s0's, all of 256 s1's, and both SB3 falls): saturation before onset is close to the survivors' level. These look like failures to get through the transient after reset, not saturation-led collapses.
3. **What this cannot show.** A correlation that comes first in time is not proof of cause: the policy may already be off its normal states in ways height and tilt do not yet show. The causal test is an intervention that lowers saturation while leaving the rest alone. E025 (the pre-tanh penalty) is that intervention.

**Example fall (ours, s0).**
- In the 2 s before the fall, the commands flip between the two limits at high frequency on most joints, while the knees barely bend.
- After onset, the right knee and right hip flex sharply (to −85° and −40°) as the torso drops.
- **SB3's single fall looks different.** Commands are more graded until about 0.7 s before the end. Then most actuators lock at one limit for the rest of the fall: a rigid, frozen posture rather than chatter.

## Gait quality: "stiff-legged, almost vibrating," quantified

Surviving episodes, 50 dev seeds:

| metric | ours 256 (s0/s1/s2) | cap (s0/s1) | SB3 (s0/s1) |
|---|---|---|---|
| mean knee bend (°; 0 = locked straight; joint limit is −2° to −160°) | 3 / 2 / 5 | 3 / 3 | 4 / **8** |
| knee range of motion, 5th–95th percentile (°) | 21 / 14 / 33 | 27 / 21 | 21 / 31 |
| share of command energy above 5 Hz | 0.88 / 0.79 / 0.85 | 0.86 / 0.82 | 0.89 / 0.73 |
| commands jumping > half their range in one 15 ms step | 0.12 / 0.07 / 0.16 | 0.14 / 0.10 | 0.14 / 0.08 |
| raw foot-contact on/off changes per second | 29 / 22 / 29 | 30 / 24 | 36 / 23 |
| actions at the limit | 0.41 / 0.25 / 0.34 | 0.40 / 0.38 | **0.13 / 0.16** |
| mechanical cost of transport, Σ\|τ·ω\| / (m g v) | 2.5 / 2.0 / 3.4 | 3.4 / 2.5 | 2.7 / 2.2 |

**Findings:**

1. **The animation's look is real, and it is not specific to our implementation.**
   - Every policy walks with knees almost locked straight (2–8° of mean bend).
   - 73–89% of the command signal's energy sits above 5 Hz (control rate 66.7 Hz).
   - Feet make and break contact 22–36 times a second.
   - SB3's policies show the same signature. SB3 s1, the best walker, has the most knee bend and the least high-frequency energy.
   - So stiff, vibrating gaits are what SAC learns on the Humanoid-v5 reward, which has no smoothness term.
2. **The literature agrees.**
   - Policies trained with RL on Gym/MuJoCo tasks are known to produce high-frequency, jittery actions.
   - CAPS (Mysore et al., arXiv:2012.06644) adds temporal and spatial action-smoothness terms to the policy loss.
   - Grad-CAPS (arXiv:2407.04315) and a 2024 smoothness benchmark (arXiv:2410.16632, which measures jitter as action energy in the 8–25 Hz band) evaluate on Humanoid among others.
3. **The one gait metric where we differ from SB3 is saturation** (25–41% vs 13–16%).
   - Knee bend, high-frequency energy, chatter, big-jump rate and cost of transport overlap between the groups.

## Why this matters for the research question (flagged, not acted on)

- Phase 2 studies non-ideal actuator dynamics: delay, bandwidth limits, saturation.
- A policy that relies on 5–30 Hz bang-bang commands is likely to be fragile to exactly those.
- So *how smooth the nominal baseline is* may decide the Phase 2 results. A smoothness penalty (CAPS-style) or an action-rate cost would be a deliberate change to the baseline's task definition, not a bug fix.
- That is a scope decision for the joint baseline review. Until then, nothing is changed here; this is noted only.

## Fix made during the analysis (reported)

The first pass computed cost of transport from `actuator_force`. That is in actuator units, without the gear ratio, and in actuator order, which differs from joint order: abdomen_y and abdomen_z are swapped. The values came out about 100× too small (≈ 0.02).

Fixed to use the joint-space torque `qfrc_actuator[6:]`, and re-ran. Joint angles and velocities are now indexed by joint name throughout, and an assertion caught the order mismatch. No other metric changed.
