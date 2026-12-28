# Project Telos

[![Concept illustration of humanoid locomotion and actuator response](docs/assets/banner.jpg)](docs/VISUALS.md)

**Learning robust humanoid locomotion under non-ideal actuator dynamics**

**Michael Arrant | Independent deep reinforcement learning and robotics research**

[Explore the phases](#research-phases) | [Visual gallery](docs/VISUALS.md) | [Reports and study guides](docs/README.md) | [Reproduce the results](docs/REPRODUCIBILITY.md)

## Research question

How does a humanoid robot's ability to walk change when its motors take longer to deliver the turning force requested by its controller? This is called **actuator response lag**. Can we train the robot to handle that lag without compromising its ability to walk under normal conditions?

Telos trains a simulated humanoid robot (Gymnasium Humanoid-v5) in the MuJoCo physics simulator using Soft Actor-Critic (SAC), a deep reinforcement learning algorithm. We implement SAC ourselves using **JAX**, a Python library for numerical calculations and automatic differentiation that supports GPU-accelerated training. Together with MJX (MuJoCo's GPU-capable physics engine), JAX lets us simulate many humanoids in parallel, all sharing one learned controller. In Phase 1 we compared training with 32 and 256 parallel humanoids. Using 32 improved training consistency but was slower. After improving SAC's stability, we retained 256 for the final training configuration. [Phase 1 report](docs/phase1/report/Phase1_Report.pdf).

**What is the controller?** In this project, it is the robot's learned neural network, also called its *policy*. It observes the robot's current physical state, such as joint angles, how quickly its joints are rotating, and how its body is moving. It then decides what commands to send to its 17 actuators. It is software, not a physical motor driver or circuit board.

We investigate actuator response lag, command delays, differences in response between joints and, in the final phase, mechanical knee constraints. The mechanical investigation is inspired in part by [Tesla's 2022 Optimus hardware presentation](https://www.youtube.com/watch?v=ODSJsviD_SU&t=2062s), which discussed rotary and linear actuators and a knee linkage that changes how actuator force translates into joint torque. Telos uses simplified, hardware-inspired models rather than attempting to replicate Optimus.

**Simulation only.** This is a controlled robotics research project, not a physical humanoid or a real-world safety validation.

## See the experiment

Can a robot trained with varying motor response speeds handle slow actuators better than one trained with ideal actuators?

**What is an ideal actuator?** An actuator is the mechanism that moves a robot's joint. The controller (the trained policy) requests a certain torque (turning force). In our ideal simulation, the actuator delivers the requested torque immediately, within its allowed range (think of an ideal step response: the torque jumps directly to the requested value). In the non-ideal simulation, the actuator starts responding to the command but takes time to reach the requested torque. That gradual response is the motor lag we are studying.

[![Animated torque step response: ideal actuator jumps to 10 newton-metres; the 6 Hz actuator gradually reaches the same torque](docs/assets/readme/actuator_step_response.gif)](docs/assets/readme/actuator_step_response.png)

*Mathematical illustration of an ideal step response versus a 6 Hz actuator. Both receive the same 10 N·m command at time zero. The animation is slowed down for visibility; click it for a static diagram.*

**Why 6 Hz in the video below?** Both robots are tested with an actuator bandwidth of 6 Hz. Bandwidth measures how quickly a motor can follow changing torque commands. Higher bandwidth means a faster response; lower bandwidth means more lag.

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

**Our hypothesis:** a robot trained only with ideal actuators may lose its balance when its motors respond more slowly than they did during training. We expect a robot trained with varying motor response speeds to be better able to walk under the same lag. Both robots have finished training before the video begins; neither learns during the test.

[![Two SAC-trained humanoids tested at 6 Hz: the ideal-actuator-trained robot falls and the randomized-actuator-trained robot keeps walking](docs/assets/readme/locomotion_6hz.gif)](docs/assets/readme/locomotion_6hz_comparison.mp4)

| | Left robot | Right robot |
|---|---|---|
| **Training** | Learned to walk with ideal actuators (no modeled motor lag) | Learned to walk with a different motor bandwidth drawn from 3–200 Hz each training episode |
| **Testing** | All actuators at 6 Hz (slower torque response); no further learning | All actuators at 6 Hz (same slower torque response); no further learning |
| **Algorithm** | Soft Actor-Critic (SAC) | Soft Actor-Critic (SAC) |
| **Result** | Falls after 2.9 seconds | Walks for the full 15 seconds at 1.17 m/s |

*Actual MuJoCo output, not concept art. Both robots start under the same conditions and face the same motor limitation. The difference is how they were trained. The left recording freezes when the simulator detects a fall. This is one representative example, not a guarantee of success. [Full MP4](docs/assets/readme/locomotion_6hz_comparison.mp4) | [Experimental results and technical details](docs/phase3/FOLLOWUP_2026-12-24.md) | [Original recording and run details](docs/VISUALS.md#robustness-at-6-hz---representative-comparison).*

**Why does the right robot still look awkward?** Although it walks without falling, its posture is hunched and its arms move unnaturally. The training reward encourages forward speed and staying upright, with penalties for control effort and contact forces; it does not explicitly require human-like posture or smooth movement. The learned gait (walking pattern) meets our walking criteria, but it is not a realistic human gait. We have not established the exact cause of this particular posture.

## Key research findings

Phase 1 established our walking baseline: train the robot using SAC and ideal actuators. Phase 2 tested how those trained models react to motor lag. Phase 3 trained new models to handle lag. Phase 4 investigated other motor problems, such as commands arriving late or only certain joints responding slowly.

### 1. Will slower actuators cause the robot to fall? (Phase 2)

**What we tested:** We selected six previously trained controllers from Phase 1:

- Four models trained using our own SAC implementation (three final baseline models and one earlier version).
- Two comparison models trained using Stable-Baselines3, an existing reinforcement learning library.

All six were trained with ideal actuators, although their walking performance varied. We tested each at 13 different actuator settings: ideal response (no lag) and 12 finite bandwidths between 40 Hz and 2 Hz. We did not train the controllers again. At each setting, we started the robot in slightly different positions and motions, then counted how many attempts kept it upright for the full 15 seconds.

**What we found:** In general, the faster the actuators could respond, the better the robots could stay upright. At 20 Hz, most models retained much of their original survival rate. At 6 Hz, even the best model stayed upright in only 16% of attempts. Depending on the controller, the estimated survival rate reached 50% somewhere between 7.2 and 16.8 Hz. Different trained models handled slow actuators differently.

We also tested whether slowing certain body parts mattered more than others. When only the six hip actuators were limited to 6 Hz and every other actuator remained ideal, survival fell to just 0–6% across the six controllers. These tests identify the hips as a particularly vulnerable joint group for these models, not a universal ranking of humanoid joints.

[Phase 2 report](docs/phase2/report/Phase2_Report.pdf) | [Failure-threshold data](docs/phase2/raw_data/thresholds.csv)

### 2. Will training with different actuator response speeds improve walking under motor lag? (Phase 3)

Phase 2 only tested existing models; it showed how motor lag affects a robot that learned to walk with ideal actuators. Phase 3 takes the next step: change the training environment itself and see whether the robot learns to cope with lag.

**What we tested:** We trained two groups of five independent controllers from scratch. In the first group, all actuators were ideal throughout training. In the second group, every training episode began with a randomly selected actuator bandwidth between 3 and 200 Hz, shared by all 17 actuators. Both groups used SAC and the same amount of training. Afterwards, we tested the finished controllers under identical slow-actuator conditions: 4, 5, 6 and 8 Hz.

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
