# Phase 2 - Actuator dynamics

[Project home](../../README.md) | [Research phases](../RESEARCH_PHASES.md) | [Previous: Phase 1](../phase1/README.md) | [Next: Phase 3](../phase3/README.md)

**Status: complete.**

**Question:** How does finite actuator bandwidth degrade the locomotion of a previously trained policy?

**Answer:** All six frozen policies become unreliable as bandwidth drops. Their estimated 50%-survival bandwidths range from roughly 7 to 17 Hz; slowing only the hip motors strongly affects ideal-trained policies.

![Survival and walking speed versus actuator cutoff](figures/p2_degradation_curves.png)

*Measured simulation results; curves are policy-specific, not hardware tolerances.*

## Method and observations

A verified first-order actuator lag is inserted at the 3 ms physics step while the policy continues choosing actions at its original rate. Stages 2A-2C preserve the original reward and frozen weights. Subsequent sweeps examine pure command delay, individual joint groups and failures.

![Example of a fall under 10 Hz actuator bandwidth](figures/p2_fall_filmstrip_10hz.png)

*One simulated episode. Motor-command saturation increases before failures, but the association does not prove causation. The cross-simulator check near the failure threshold also exposed numerical and sampling sensitivity.*

**What we tested:** We selected six previously trained controllers (policies) from Phase 1.

The six policies were:

- **Four using our own SAC code:** we implemented the standard SAC algorithm in JAX ourselves so we could understand and control the training process and train many robots in parallel on the GPU. Three policies came from our final Phase 1 training setup, and one came from before we improved training stability.
- **Two using Stable-Baselines3 (SB3):** SAC models trained with an established reinforcement learning library, serving as a comparison.

All six policies were trained with ideal actuators. We then **tested them without further training** at 13 actuator settings: no lag (ideal) and 12 bandwidths from 40 Hz down to 2 Hz. At each setting, we tried different initial robot positions and motions. We counted the percentage of attempts that stayed upright for all 15 seconds.

**What we found:** At 20 Hz, most models retained much of their original survival rate. At 6 Hz, even the best model stayed upright in only 16% of attempts. The estimated bandwidth at which survival dropped to 50% ranged from 7.2 to 16.8 Hz across the six policies.

We also slowed only the **six hip actuators out of the robot's 17**, keeping the other 11 ideal. When the hips were limited to 6 Hz, survival dropped to 0–6% across all six policies. This suggests the hips are especially important for these trained robots' ability to stay upright, though it is not a universal ranking of humanoid joints.

[Failure-threshold data](raw_data/thresholds.csv)

## What 6 Hz means

**What is an ideal actuator?** An actuator is the mechanism that moves a robot's joint. The controller (the trained policy) requests a certain torque (turning force). In our ideal simulation, the actuator delivers the requested torque immediately, within its allowed range (think of an ideal step response: the torque jumps directly to the requested value). In the non-ideal simulation, the actuator starts responding to the command but takes time to reach the requested torque. That gradual response is the motor lag we are studying.

![Torque step response: ideal actuator jumps to 10 newton-metres; the 6 Hz actuator gradually reaches the same torque](../assets/readme/actuator_step_response.png)

*Mathematical illustration of an ideal step response versus a 6 Hz actuator. Both receive the same 10 N·m command at time zero. [Optional animation](../assets/readme/actuator_step_response.gif).*

**Why 6 Hz?** The [representative locomotion comparison](../VISUALS.md#robustness-at-6-hz---representative-comparison) uses an actuator bandwidth of 6 Hz for both robots. Bandwidth measures how quickly a motor can follow changing torque commands. Higher bandwidth means a faster response; lower bandwidth means more lag.

For example, suppose the controller asks a joint to produce 10 newton-metres (N·m) of torque, starting from zero:

- **Ideal actuator:** delivers the full 10 N·m immediately.
- **6 Hz actuator:** delivers about 6.3 N·m after 27 milliseconds, then continues approaching 10 N·m.

**Where do these numbers come from?** We use a first-order model: the actuator changes its delivered torque at a rate proportional to the difference between the requested and delivered torque. A single time constant, $\tau$, describes how quickly it responds. For an actuator with bandwidth $f_c$:

$$
\tau = \frac{1}{2\pi f_c}
     = \frac{1}{2\pi(6\ \mathrm{Hz})}
     \approx 0.0265\ \mathrm{s}
     = 26.5\ \mathrm{ms}
$$

When the requested torque suddenly changes from zero to $T_{\mathrm{cmd}}$, the delivered torque $T(t)$ increases according to the equation below, where $t$ is the elapsed time after the command:

$$
T(t) = T_{\mathrm{cmd}}\left(1-e^{-t/\tau}\right)
$$

At one time constant ($t=\tau$), the fraction of the requested change that has been delivered is:

$$
\frac{T(\tau)}{T_{\mathrm{cmd}}} = 1-e^{-1}
\approx 0.632 = 63.2\%
$$

That's why the 6 Hz actuator delivers about 6.3 N·m out of the requested 10 N·m after 26.5 ms. The actual modeled response continues toward the requested torque; it does not stop at 63%.

Bandwidth is measured in hertz because it describes how well the actuator follows repeated changes in torque. It does not mean the motor spins six times per second. Our ideal actuator has no modeled response lag (equivalent to unlimited bandwidth); real actuators have finite bandwidth.

## Explore the evidence

| Resource | Link |
|---|---|
| Technical report | [PDF](report/Phase2_Report.pdf) / [Markdown](report/Phase2_Report.md) |
| Study guide | [PDF](study_guide/Telos_Phase2_Study_Guide.pdf) / [Lesson index](study_guide/README.md) |
| Protocols and decisions | [Original draft](PLAN_v1_draft.md) / [Approved plan](PLAN_v2_approved.md) / [Frozen sweep](STAGE2B_PROTOCOL.md) |
| Visuals | [Bandwidth ladder MP4](videos/ladder_ref_policy_seed3000.mp4) / [Success vs failure at 10 Hz MP4](videos/same_10hz_success_vs_failure.mp4) / [Figures](figures/) / [Media manifest](media_manifest.json) |
| Data and code | [Raw data index](raw_data/README.md) / [Results](../../results/phase2/) / [CPU experiments](../../experiments/phase2/) / [MJX model](../../experiments/mjx/telos_humanoid_mjx.py) |

Training under the filter is deliberately separated into [Phase 3](../phase3/README.md).
