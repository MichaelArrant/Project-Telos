# Project Telos

[![Concept illustration of humanoid locomotion and actuator response](docs/assets/banner.jpg)](docs/VISUALS.md)

**Learning robust humanoid locomotion under non-ideal actuator dynamics**

**Michael Arrant | Independent deep reinforcement learning and robotics research**

**[Explore the research phases](docs/RESEARCH_PHASES.md)** | [Visual gallery](docs/VISUALS.md) | [Technical report (PDF)](docs/phase5/report/Telos_Technical_Report.pdf)

## Research question

How does a humanoid robot's ability to walk change when its motors take longer to deliver the turning force requested by its controller? This is called **actuator response lag**. Can we train the robot to handle that lag without compromising its ability to walk under normal conditions?

Telos uses a simulated Gymnasium Humanoid-v5 robot, the MuJoCo physics engine, and a custom implementation of Soft Actor-Critic (SAC) in JAX. A learned neural-network controller receives [348 observations](docs/phase1/README.md#observation-and-action-space) and sends 17 actuator commands. Training uses parallel GPU simulation with MJX.

The research progresses from nominal walking to limited actuator bandwidth, robust training, and held-out validation. A follow-on investigation examines unequal actuator dynamics and simplified knee mechanics.

**Simulation only.** This is controlled robotics research, not a physical humanoid or a real-world safety validation.

## See the experiment

Can a robot trained with varying actuator response speeds handle slow actuators better than one trained with ideal actuators?

**What is actuator response lag?** The controller (the learned policy) requests a certain torque, or turning force, from an actuator at a robot's joint. In the ideal simulation, the actuator delivers that torque immediately, within its permitted range. A non-ideal actuator takes time to respond to a change in the command.

![One torque command, two actuator responses: ideal torque jumps to 10 N·m and a 6 Hz actuator gradually approaches it](docs/assets/readme/actuator_step_response.png)

*Mathematical illustration of a torque step response, not measured hardware data. Both actuators receive the same command at time zero. [Animated step response](docs/assets/readme/actuator_step_response.gif).*

**What does 6 Hz mean?** Actuator bandwidth measures how quickly the actuator can follow changing torque commands. Higher bandwidth means faster response; lower bandwidth means more lag. It does not mean the motor rotates six times per second.

Suppose the controller suddenly requests 10 newton-metres (N·m) of torque:

- **Ideal actuator:** delivers 10 N·m immediately.
- **6 Hz actuator:** delivers about 6.3 N·m after 26.5 milliseconds, then continues approaching 10 N·m.

For our first-order lag model, the time constant is $\tau=1/(2\pi f_c)$. With a bandwidth of $f_c=6\,\mathrm{Hz}$, $\tau\approx26.5\,\mathrm{ms}$. At one time constant, about 63.2% of the requested torque change has been delivered. [See the full derivation in Phase 2](docs/phase2/README.md#what-6-hz-means).

**Why does that matter for walking?** A learned policy may request a torque correction to keep the robot balanced, but the motor cannot deliver it immediately. Our hypothesis is that experiencing varied actuator response speeds during training can make the policy more robust to this lag. Both robots below have finished training and are tested with the same 6 Hz actuator bandwidth.

[![Two SAC-trained humanoids tested at 6 Hz: the ideal-actuator-trained robot falls and the randomized-actuator-trained robot keeps walking](docs/assets/readme/locomotion_6hz.gif)](docs/assets/readme/locomotion_6hz_comparison.mp4)

| | Left robot | Right robot |
|---|---|---|
| **Training** | Learned to walk with ideal actuators (no modeled motor lag) | Learned to walk with a different motor bandwidth drawn from 3–200 Hz each training episode |
| **Testing** | All actuators at 6 Hz (slower torque response); no further learning | All actuators at 6 Hz (same slower torque response); no further learning |
| **Algorithm** | Soft Actor-Critic (SAC) | Soft Actor-Critic (SAC) |
| **Result** | Falls after 2.9 seconds | Walks for the full 15 seconds at 1.17 m/s |

*Actual MuJoCo output, not concept art. Both robots start under the same conditions and face the same motor limitation. The difference is how they were trained. The left recording freezes when the simulator detects a fall. This is one representative example, not a guarantee of success. Read more in the [Phase 3 follow-up](docs/phase3/FOLLOWUP_2026-12-24.md) or explore the [visual gallery](docs/VISUALS.md#robustness-at-6-hz---representative-comparison).*

**Across repeated evaluations at 6 Hz:** randomized training achieved 68.6% walking success versus 0% for ideal-actuator training (five independently trained policies per method, 100 evaluation starts per policy). [Full Phase 3 results and plot](docs/phase3/README.md#method-and-results).

## Key research findings

- **Actuator lag can break a learned walking policy.** At 6 Hz even the best of six ideal-trained policies survived only 16% of attempts. [Phase 2 evidence](docs/phase2/README.md#method-and-observations).
- **Training with variable actuator bandwidth improves walking under lag.** Across 4, 5, 6 and 8 Hz, walking success averaged 59.1% versus 0.1% for ideal-actuator training. Walking success requires surviving 15 seconds and averaging at least 1 m/s. [Phase 3 evidence](docs/phase3/README.md#method-and-results).
- **Robustness is not universal.** Transfer to pure command delay and single slow joint groups was inconclusive under preset criteria. Normal walking performance also varied across training seeds. [Held-out results](docs/phase4/README.md) | [Nominal performance trade-off](docs/phase3/README.md#nominal-performance-trade-off).
- **The response of specific joints matters.** At 10 Hz, hip-only lag reduced walking success to 0–2% for all four evaluable ideal-trained policies. Knee mechanics and combined-system transfer are investigated separately. [Phase 5 evidence](docs/phase5/README.md).

## Core learning and simulation pipeline

![Telos learning pipeline: shared policy receives 348 observations, sends 17 motor commands through the actuator model to 256 parallel MJX simulations, and learns from experiences stored in the replay buffer](docs/assets/readme/core_learning_pipeline.png)

*The top loop shows how the policy controls the robots. The bottom loop shows how it learns from their experiences during training. The network and torque curves are schematic; the robot images are actual MuJoCo renders. During testing, we use the finished policy without further learning. See [Phase 1](docs/phase1/README.md) for SAC training and [Phase 2](docs/phase2/README.md) for the actuator model.*

## Limitations

- One simulated humanoid and one primary RL algorithm; no physical hardware deployment or specific commercial robot replication.
- Limited independent training seeds, stiff-legged learned gaits, and sensitivity to walking-speed thresholds.
- Actuator dynamics and knee mechanics are simplified models. Results do not establish real-world safety or sim-to-real transfer.

## Research documentation

- [Documentation center](docs/README.md) — technical reports, study guides, experimental records and the research roadmap.
- [Reproducibility guide](docs/REPRODUCIBILITY.md) — setup, frozen configurations, checkpoints, evaluation data and code.
