# Project Telos

[![Concept illustration of humanoid locomotion and actuator response](docs/assets/banner.jpg)](docs/VISUALS.md)

**Learning robust humanoid locomotion under non-ideal actuator dynamics**

**Michael Arrant | Independent deep reinforcement learning and robotics research**

[Explore the phases](#research-phases) | [Visual gallery](docs/VISUALS.md) | [Reports and study guides](docs/README.md) | [Reproduce the results](docs/REPRODUCIBILITY.md)

## Research question

How does a humanoid robot's ability to walk change when its motors take longer to deliver the turning force requested by its controller? Can we train it to handle these limitations without compromising its ability to walk under normal conditions?

Telos trains a simulated humanoid robot (Gymnasium Humanoid-v5) in the MuJoCo physics simulator using Soft Actor-Critic (SAC), a deep reinforcement learning algorithm. We implement SAC ourselves using **JAX**, a Python library for numerical calculations and automatic differentiation that supports GPU-accelerated training. We investigate motor response speed, command delays, differences in response between joints and, in the final phase, mechanical knee constraints.

**Simulation only.** This is a controlled robotics research project, not a physical humanoid or a real-world safety validation.

## See the experiment

Can a robot trained with varying motor response speeds handle slow actuators better than one trained with ideal actuators?

**What is an ideal actuator?** An actuator is the mechanism that moves a robot's joint. The controller requests a certain torque (turning force). In the ideal simulation, the actuator delivers the requested torque within its allowed range as soon as the command is issued. In our non-ideal simulation, the delivered torque gradually changes toward the requested value instead.

**What does 6 Hz mean?** Bandwidth describes how well an actuator can follow rapidly changing torque commands. A lower bandwidth means a slower response. For example, with our 6 Hz model, if the controller requests a sudden change from 0 to 10 N·m, the actuator delivers only about 6.3 N·m after 27 milliseconds and then continues toward 10 N·m. If the requested torque oscillates smoothly through six cycles per second (6 Hz), the delivered torque oscillates with about 71% of the requested swing and lags behind it. This is a simplified mathematical model of motor response, not a measured hardware specification. It is not the robot's walking frequency or command-update rate.

**Our hypothesis:** a controller that only learned to walk with ideal actuators may lose its balance when the motors can no longer keep up with its commands. A controller that practiced with varying actuator response speeds during training should be better prepared for that same limitation. In the video, both controllers have already finished training; neither learns anything new during the test.

[![Two SAC-trained humanoids tested at 6 Hz: the ideal-actuator-trained robot falls and the randomized-actuator-trained robot keeps walking](docs/assets/readme/locomotion_6hz.gif)](docs/assets/readme/locomotion_6hz_comparison.mp4)

| | Left robot | Right robot |
|---|---|---|
| **Training** | Learned to walk with ideal actuators (no modeled motor lag) | Learned to walk with a different motor bandwidth drawn from 3–200 Hz each training episode |
| **Testing** | All actuators limited to 6 Hz; no further learning | All actuators limited to 6 Hz; no further learning |
| **Algorithm** | Soft Actor-Critic (SAC) | Soft Actor-Critic (SAC) |
| **Result** | Falls after 2.9 seconds | Walks for the full 15 seconds at 1.17 m/s |

*Actual MuJoCo output, not concept art. Both robots start under the same conditions and face the same motor limitation. The difference is how they were trained. The left recording freezes when the simulator detects a fall. This is one representative example, not a guarantee of success. [Full MP4](docs/assets/readme/locomotion_6hz_comparison.mp4) | [Experimental results and technical details](docs/phase3/FOLLOWUP_2026-12-24.md) | [Original recording and run details](docs/VISUALS.md#robustness-at-6-hz---representative-comparison).*

## Key research findings

Phase 1 established our walking baseline: train controllers using SAC with ideal actuators. The next phases asked what happens when we introduce motor limitations, whether training with those limitations helps, and whether that benefit carries over to other types of motor problems. Each controller is a separately trained neural network (called a *policy* in reinforcement learning).

### 1. Slower motors can cause the robot to fall (Phase 2)

**What we tested:** We took six controllers previously trained in Phase 1 (three of our custom SAC baselines, two Stable-Baselines3 SAC reference models and one earlier custom SAC model). Without changing their learned weights, we tested them at 13 actuator settings, from ideal response down to 2 Hz. We repeated the tests from different initial robot states to measure the percentage of trials in which the robot stayed upright for the full 15 seconds.

**What we found:** Most controllers preserved much of their original survival rate at 20 Hz, but at 6 Hz, even the best controller stayed upright in only 16% of attempts. The estimated bandwidth at which survival fell to 50% ranged from 7.2 to 16.8 Hz across the six controllers. There was no single failure threshold shared by every model.

We also tested whether slowing certain body parts mattered more than others. When only the six hip actuators were limited to 6 Hz and every other actuator remained ideal, survival fell to just 0–6% across the six controllers. These tests identify the hips as a particularly vulnerable joint group for these models, not a universal ranking of humanoid joints.

[Phase 2 report](docs/phase2/report/Phase2_Report.pdf) | [Failure-threshold data](docs/phase2/raw_data/thresholds.csv)

### 2. Practicing with different motor speeds improves walking under motor lag (Phase 3)

**What we tested:** We trained five independent controllers with ideal actuators and five with one shared motor bandwidth randomly selected between 3 and 200 Hz at the start of each training episode. Both groups used SAC and the same training budget. We then tested the finished controllers under identical slow-motor conditions: 4, 5, 6 and 8 Hz.

A test counts as successful only when the robot **stays upright for 15 seconds AND averages at least 1 m/s forward speed**. Each controller was tested from 100 new starting states at each of the four bandwidths (400 attempts per controller). This prevents a robot that merely stands or shuffles from being counted as a successful walker.

**What we found:** Across those conditions, walking success averaged **59.1% with randomized training compared with 0.1% with ideal-actuator training.** The improvement was not consistent across all five training runs.

| Independent training run | Trained with ideal actuators | Trained with randomized bandwidth |
|---|---:|---:|
| Run 1 | 0.5% | 80.8% |
| Run 2 | 0% | 54.3% |
| Run 3 | 0% | 0% |
| Run 4 | 0% | 80.8% |
| Run 5 | 0% | 79.8% |
| **Average** | **0.1%** | **59.1%** |

*Each percentage is the fraction of that controller's 400 attempts that met both walking requirements (rounded to one decimal place). The five rows represent independent training runs, not five individual robot episodes.*

![Walking success by test bandwidth for controllers trained with ideal and randomized actuators](docs/assets/readme/phase3_walking_success.png)

**How to read the graph:** Each pair of bars compares the two training methods at the same test bandwidth, averaging their five independently trained controllers. At 6 Hz (the condition in the video), the randomized-training group's success rate was 68.6%, versus 0% for ideal-actuator training. The graph summarizes all five runs, rather than just the example shown in the video.

Run 3 of randomized training stayed upright in many tests but walked at about 0.65 m/s across the restricted-bandwidth conditions, below our 1 m/s requirement. Although the survival improvement replicated in all five matched runs, the training-run sample is small and the paired survival-threshold test did not reach the conventional 5% significance level.

[Phase 3 report](docs/phase3/report/Phase3_Report.pdf) | [Five-run follow-up and full technical plot](docs/phase3/FOLLOWUP_2026-12-24.md#e3-two-more-training-seeds)

### 3. Learning to handle slow motors does not guarantee protection against other motor problems (Phase 4)

**What we tested:** We took the trained controllers and introduced two conditions they had not specifically practiced during training:

- **Command delay:** instead of gradually responding to a command, the actuator receives the entire command late.
- **Unequal actuator response:** only one group of joints (hips, knees, abdomen or arms) has 6 Hz bandwidth while the other joints remain ideal.

**What we found:** Randomized training helped with command delay in three of four matched training runs, but made walking worse in the fourth. The fifth pair was not used for this decision because its ideal-trained controller already failed the walking-speed requirement under ideal actuation. For the single-slow-joint-group experiment, the average walking-success improvement was 18 percentage points, below our pre-established 20-point requirement. Neither experiment met the criteria we set before testing.

This means the improvement we observed in Phase 3 under the modeled slow-motor conditions did not consistently carry over to other actuator problems. The weak joint group also varied between randomized-trained controllers.

[Phase 4 report](docs/phase4/report/Phase4_Report.pdf) | [Pre-established test criteria](docs/phase4/HELD_OUT_PROTOCOL.md)

### 4. Better tolerance of slow motors can come at the cost of normal walking

Our goal was not simply to keep the robot upright, but to preserve its ability to walk when all actuators work normally. Under ideal actuation, our target was at least 95% survival and an average walking speed of at least 1 m/s.

Only two of five controllers trained with 3–200 Hz randomized bandwidth met both of those requirements with ideal actuators, compared with three of five ideal-trained controllers. None of the training designs met both requirements on every independent training run.

This is an important limitation: training with slow actuators improved performance under lag, but did not reliably preserve normal walking performance. Further improvement would need additional research, rather than simply declaring the new training method superior.

[Performance analysis and limitations](docs/phase3/FOLLOWUP_2026-12-24.md#e1-survival-overstates-walking-for-several-policies) | [Phase 4 report](docs/phase4/report/Phase4_Report.md).

## Research phases

<table>
<tr>
<td width="33%" valign="top" align="center"><a href="docs/phase0/README.md"><img src="docs/assets/readme/phase0.jpg" alt="Educational diagram of the reinforcement learning loop" width="100%"><br><b>Phase 0 - Mathematical foundations</b></a><br>Study in progress<br><sub>SAC theory and worked examples</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase1/README.md"><img src="docs/assets/readme/phase1.jpg" alt="Four simulated walking policies" width="100%"><br><b>Phase 1 - Nominal locomotion</b></a><br>Complete<br><sub>Custom SAC baseline and training diagnostics</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase2/README.md"><img src="docs/assets/readme/phase2.jpg" alt="Sequence of a simulated humanoid falling at restricted bandwidth" width="100%"><br><b>Phase 2 - Actuator dynamics</b></a><br>Complete<br><sub>Verified lag model and failure analysis</sub></td>
</tr>
<tr>
<td width="33%" valign="top" align="center"><a href="docs/phase3/README.md"><img src="docs/assets/readme/phase3.jpg" alt="Measured bandwidth and locomotion performance curves" width="100%"><br><b>Phase 3 - Robust learning</b></a><br>Complete<br><sub>Bandwidth randomization and five-seed follow-up</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase4/README.md"><img src="docs/assets/readme/phase4.jpg" alt="Held-out delay and joint-group evaluation plots" width="100%"><br><b>Phase 4 - Held-out validation</b></a><br>Complete<br><sub>Transfer, matched budgets and performance trade-offs</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase5/README.md"><img src="docs/assets/readme/phase5.jpg" alt="Conceptual crank knee mechanism" width="100%"><br><b>Phase 5 - Mixed actuator dynamics</b></a><br>In progress<br><sub>Heterogeneous bandwidth and mechanical knee limits</sub></td>
</tr>
</table>

*Click any card for the objective, evidence, methods, limitations and resources. The Phase 0 and Phase 5 diagrams illustrate models; the Phase 1-4 images show simulation output or experimental data. Phase 5 has no completed sweep results yet.*

## Core learning and simulation pipeline

```mermaid
flowchart LR
    S["Humanoid state<br/>348 observations"] --> A["SAC actor<br/>17 normalized actions"]
    A --> M["Action scaling<br/>actuator dynamics"]
    M --> P["MuJoCo / MJX<br/>physics simulation"]
    P --> S
    P --> R["Reward and transition"]
    R --> B["Replay buffer"]
    B --> C["Twin critics and<br/>SAC updates"]
    C --> A
```

*Conceptual interface diagram: during training, one policy is shared by 256 parallel MJX environments; SAC learns from the collected transitions. Frozen-policy evaluation uses CPU MuJoCo. See [Phase 1](docs/phase1/README.md) and [Phase 2](docs/phase2/README.md) for the implementation and mathematical model.*

## Limitations

- One simulated humanoid morphology and one primary RL algorithm; no hardware deployment or Tesla actuator replication.
- Limited training-seed count, unusual stiff-legged gaits and sensitivity to the chosen speed threshold.
- The Phase 2-4 model primarily represents finite bandwidth and delay. Mechanical constraints are being investigated in Phase 5; the final experiments and numerical verification are not complete.
- The research measures robustness to specific modeled conditions, not real-world safety or guaranteed sim-to-real transfer.

## Documentation and reproduction

- [Documentation center](docs/README.md) - phase reports, learning sequence, project outline revisions and experiment records.
- [Visual gallery](docs/VISUALS.md) - representative locomotion videos, actuator plots and mechanical illustrations.
- [Reproducibility](docs/REPRODUCIBILITY.md) - setup, frozen configurations, checkpoints, evaluation data and code.
- [Project outline Rev. 0.5 (PDF)](docs/Project_Telos_Outline_Rev_0.5.pdf) - approved roadmap, including Phase 5.

**Project roles:** Michael Arrant directs the research, determines scope and approves decisions. Claude assisted with implementation and experiment execution under Michael's direction; ChatGPT assisted with mathematical study, methodological review and repository presentation. The reports and logs document the work and its limitations.
