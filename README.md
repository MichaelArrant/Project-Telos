# Project Telos

[![Concept illustration of humanoid locomotion and actuator response](docs/assets/banner.jpg)](docs/VISUALS.md)

**Learning robust humanoid locomotion under non-ideal actuator dynamics**

**Michael Arrant | Independent deep reinforcement learning and robotics research**

[Explore the phases](#research-phases) | [Visual gallery](docs/VISUALS.md) | [Technical report (PDF)](docs/phase5/report/Telos_Technical_Report.pdf) | [Reports and study guides](docs/README.md)

## Research question

How does a humanoid robot's ability to walk change when its motors take longer to deliver the turning force requested by its controller? This is called **actuator response lag**. Can we train the robot to handle that lag without compromising its ability to walk under normal conditions?

Telos trains a simulated humanoid robot (Gymnasium Humanoid-v5) in the MuJoCo physics simulator using Soft Actor-Critic (SAC), a deep reinforcement learning algorithm. We implement SAC ourselves using **JAX**, a Python library for numerical calculations and automatic differentiation that supports GPU-accelerated training. Together with MJX (MuJoCo's GPU-capable physics engine), JAX lets us simulate many humanoids in parallel, all sharing one learned controller. In Phase 1 we compared training with 32 and 256 parallel humanoids. Using 32 improved training consistency but was slower. After improving SAC's stability, we retained 256 for the final training configuration.

**What is the controller?** In this project, it is the robot's learned neural network, also called its *policy*. At each step, the policy receives a list of 348 numbers describing the robot's current physical state (its [observation vector](docs/phase1/README.md#observation-and-action-space)). It then decides what commands to send to its 17 actuators. It is software, not a physical motor driver or circuit board.

We investigate actuator response lag, command delays, differences in response between joints and, in the final phase, mechanical knee constraints. The mechanical investigation is inspired in part by [Tesla's 2022 Optimus hardware presentation](https://www.youtube.com/watch?v=ODSJsviD_SU&t=2062s), which discussed rotary and linear actuators and a knee linkage that changes how actuator force translates into joint torque. Telos uses simplified, hardware-inspired models rather than attempting to replicate Optimus.

**Simulation only.** This is a controlled robotics research project, not a physical humanoid or a real-world safety validation.

## See the experiment

Can a robot trained with varying motor response speeds handle slow actuators better than one trained with ideal actuators?

**What is an ideal actuator?** An actuator is the mechanism that moves a robot's joint. The controller (the trained policy) requests a certain torque (turning force). In our ideal simulation, the actuator delivers the requested torque immediately, within its allowed range (think of an ideal step response: the torque jumps directly to the requested value). In the non-ideal simulation, the actuator starts responding to the command but takes time to reach the requested torque. That gradual response is the motor lag we are studying.

![Torque step response: ideal actuator jumps to 10 newton-metres; the 6 Hz actuator gradually reaches the same torque](docs/assets/readme/actuator_step_response.png)

*Mathematical illustration of an ideal step response versus a 6 Hz actuator. Both receive the same 10 N·m command at time zero. [Optional animation](docs/assets/readme/actuator_step_response.gif).*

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

*Actual MuJoCo output, not concept art. Both robots start under the same conditions and face the same motor limitation. The difference is how they were trained. The left recording freezes when the simulator detects a fall. This is one representative example, not a guarantee of success. Read more in the [Phase 3 follow-up](docs/phase3/FOLLOWUP_2026-12-24.md) or explore the [visual gallery](docs/VISUALS.md#robustness-at-6-hz---representative-comparison).*

**Across repeated evaluations at 6 Hz:** randomized training achieved 68.6% walking success versus 0% for ideal-actuator training (five independently trained policies per method, 100 evaluation starts per policy). [Full Phase 3 results and plot](docs/phase3/README.md#method-and-results).

**Why does the right robot still look awkward?** Although it walks without falling, its posture is hunched and its arms move unnaturally. The training reward encourages forward speed and staying upright, with penalties for control effort and contact forces; it does not explicitly require human-like posture or smooth movement. The learned gait (walking pattern) meets our walking criteria, but it is not a realistic human gait. We have not established the exact cause of this particular posture.

## Key research findings

- **[Phase 1 — Establish a baseline](docs/phase1/README.md):** train the robot to walk with ideal actuators.
- **[Phase 2 — Understand the problem](docs/phase2/README.md):** take robots that learned to walk with ideal actuators in Phase 1, slow their motors during testing, and see how often they fall. No further training takes place.
- **[Phase 3 — Test a solution](docs/phase3/README.md):** train one group of robots with varying motor lag and another with ideal actuators. Then test both groups with the same slow motors to see which training method works better.
- **[Phase 4 — Evaluate other motor problems](docs/phase4/README.md):** test what happens when commands arrive late or only certain joints respond slowly.
- **[Phase 5 — Mixed actuator dynamics](docs/phase5/README.md):** isolate joint-group response speeds, compare hardware-inspired knee drives and test the frozen policies under combined constraints.

### Phase 2 — Will slower actuators cause an ideal-trained robot to fall?

**What we tested:** We selected six previously trained controllers (policies) from Phase 1. Think of a policy as the robot's learned instructions for walking. It looks at the robot's current position and motion, then tells its motors how much torque to apply. During training, many simulated robots practice at once using the same policy. Each robot makes decisions based on its own situation. Each independent training run learns its own policy.

The six policies were:

- **Four using our own SAC code:** we implemented the standard SAC algorithm in JAX ourselves so we could understand and control the training process and train many robots in parallel on the GPU. Three policies came from our final Phase 1 training setup, and one came from before we improved training stability.
- **Two using Stable-Baselines3 (SB3):** SAC models trained with an established reinforcement learning library, serving as a comparison.

All six policies were trained with ideal actuators. We then **tested them without further training** at 13 actuator settings: no lag (ideal) and 12 bandwidths from 40 Hz down to 2 Hz. At each setting, we tried different initial robot positions and motions. We counted the percentage of attempts that stayed upright for all 15 seconds.

**What we found:** At 20 Hz, most models retained much of their original survival rate. At 6 Hz, even the best model stayed upright in only 16% of attempts. The estimated bandwidth at which survival dropped to 50% ranged from 7.2 to 16.8 Hz across the six policies.

We also slowed only the **six hip actuators out of the robot's 17**, keeping the other 11 ideal. When the hips were limited to 6 Hz, survival dropped to 0–6% across all six policies. This suggests the hips are especially important for these trained robots' ability to stay upright, though it is not a universal ranking of humanoid joints.

[Phase 2 report](docs/phase2/report/Phase2_Report.pdf) | [Failure-threshold data](docs/phase2/raw_data/thresholds.csv)

### Phase 3 — Can training with varying motor lag improve the robot's walking?

In Phase 2, the robots first experienced motor lag after they had finished training. In Phase 3, we let one group experience motor lag while learning to walk. The other group trains with ideal actuators for comparison.

**What we tested:** Five independent SAC training runs per group (10 total), using the same training budget.

| Training method | Motor behavior during training |
|---|---|
| Ideal actuator training | No actuator lag |
| Randomized bandwidth training | At the start of each episode, all 17 actuators share a randomly selected bandwidth between 3 and 200 Hz. |

After training, we tested both groups at 4, 5, 6 and 8 Hz, with 100 attempts per bandwidth (400 per policy). A successful attempt means the robot **does not fall within 15 seconds and averages at least 1 m/s forward speed**.

**What we found:** Across those conditions, walking success averaged **59.1% with randomized training versus 0.1% with ideal-actuator training.**

| Independent training run | Trained with ideal actuators | Trained with randomized bandwidth |
|---|---:|---:|
| Run 1 | 0.5% | 80.8% |
| Run 2 | 0% | 54.3% |
| Run 3 | 0% | 0% |
| Run 4 | 0% | 80.8% |
| Run 5 | 0% | 79.8% |
| **Average** | **0.1%** | **59.1%** |

*Each row represents two independently trained policies. The percentages show how many of each policy's 400 walking attempts succeeded.*

**Why did randomized Run 3 score 0%?** The robot often stayed upright, but averaged only about 0.65 m/s under these motor limitations, below our 1 m/s requirement. We have not established why that training run learned a slower walking pattern.

The results are encouraging, but not conclusive: five independent training runs per method are a small sample, and the statistical test of the survival threshold did not reach the conventional 5% significance level.

[Phase 3 report](docs/phase3/report/Phase3_Report.pdf) | [Five-run follow-up and full technical plot](docs/phase3/FOLLOWUP_2026-12-24.md#e3-two-more-training-seeds)

### Phase 4 — Does the benefit extend to other motor problems?

**What we tested:** We took the trained controllers and introduced two conditions they had not specifically practiced during training:

- **Command delay:** instead of gradually responding to a command, the actuator receives the entire command late.
- **Unequal actuator response:** only one group of joints (hips, knees, abdomen or arms) has 6 Hz bandwidth while the other joints remain ideal.

**What we found:** Randomized training helped with command delay in three of four matched training runs, but made walking worse in the fourth. The fifth pair was not used for this decision because its ideal-trained controller already failed the walking-speed requirement under ideal actuation. For the single-slow-joint-group experiment, the average walking-success improvement was 18 percentage points, below our pre-established 20-point requirement. Neither experiment met the criteria we set before testing.

This means the improvement we observed in Phase 3 under the modeled slow-motor conditions did not consistently carry over to other actuator problems. The weak joint group also varied between randomized-trained controllers.

[Phase 4 report](docs/phase4/report/Phase4_Report.pdf) | [Pre-established test criteria](docs/phase4/HELD_OUT_PROTOCOL.md)

### Phase 5 — Do unequal joints and knee mechanics change walking robustness?

With 15 frozen policies and no new training, Phase 5 evaluated heterogeneous joint bandwidths and three hardware-inspired knee models. In the ideal-actuator-trained policies that met the walking threshold, slowing only the hips to 10 Hz reduced walking success to 0–2% (H1 supported). The primary 10 Hz test of unequal-joint effects, the knee comparison and combined-system transfer tests were inconclusive; the secondary 6 Hz unequal-joint test was supported. The criteria for considering mixed-joint retraining were met, but retraining requires separate approval.

[Phase 5 results and methods](docs/phase5/README.md) | [Phase 5 report (PDF)](docs/phase5/report/Phase5_Report.pdf)

### Walking performance trade-off — Better tolerance of slow motors can come at a cost

Our goal was not simply to keep the robot upright, but to preserve its ability to walk when all actuators work normally. Under ideal actuation, our target was at least 95% survival and an average walking speed of at least 1 m/s.

Only two of five controllers trained with 3–200 Hz randomized bandwidth met both of those requirements with ideal actuators, compared with three of five ideal-trained controllers. None of the training designs met both requirements on every independent training run.

This is an important limitation: training with slow actuators improved performance under lag, but did not reliably preserve normal walking performance. Further improvement would need additional research, rather than simply declaring the new training method superior.

[Performance analysis and limitations](docs/phase3/FOLLOWUP_2026-12-24.md#e1-survival-overstates-walking-for-several-policies) | [Phase 4 report](docs/phase4/report/Phase4_Report.md).

## Research phases

The findings above summarize the main experiments and results. Select a phase below to explore the work in more detail, including the experimental methods, actual results, graphs, simulation videos, technical reports, raw data and study guides where available.

<table>
<tr>
<td width="33%" valign="top" align="center"><a href="docs/phase0/README.md"><img src="docs/assets/readme/phase0_concept.jpg" alt="Concept illustration of the SAC entropy-regularized value term and a probability distribution" width="100%"><br><b>Phase 0 - Mathematical foundations</b></a><br>Study in progress<br><sub>SAC theory and worked examples</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase1/README.md"><img src="docs/assets/readme/phase1_concept.jpg" alt="Concept illustration of a wireframe humanoid walking gait cycle" width="100%"><br><b>Phase 1 - Nominal locomotion</b></a><br>Complete<br><sub>Custom SAC baseline and training diagnostics</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase2/README.md"><img src="docs/assets/readme/phase2_concept.jpg" alt="Concept illustration of a rotary motor and first-order torque response lag" width="100%"><br><b>Phase 2 - Actuator dynamics</b></a><br>Complete<br><sub>Verified lag model and failure analysis</sub></td>
</tr>
<tr>
<td width="33%" valign="top" align="center"><a href="docs/phase3/README.md"><img src="docs/assets/readme/phase3_concept.jpg" alt="Concept illustration of different actuator response speeds used during randomized training from 3 to 200 Hz" width="100%"><br><b>Phase 3 - Robust learning</b></a><br>Complete<br><sub>Bandwidth randomization and five-seed follow-up</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase4/README.md"><img src="docs/assets/readme/phase4_concept.jpg" alt="Concept illustration of command delay and a slow joint in held-out tests" width="100%"><br><b>Phase 4 - Held-out validation</b></a><br>Complete<br><sub>Transfer, matched budgets and performance trade-offs</sub></td>
<td width="33%" valign="top" align="center"><a href="docs/phase5/README.md"><img src="docs/assets/readme/phase5_concept.jpg" alt="Concept illustration of joint-specific actuator dynamics and a knee linkage" width="100%"><br><b>Phase 5 - Mixed actuator dynamics</b></a><br>Complete<br><sub>Heterogeneous bandwidth and mechanical knee limits</sub></td>
</tr>
</table>

*All six phase thumbnails are AI-generated conceptual illustrations, not measured data, actual MuJoCo output or physical hardware. The linked phase pages contain the research evidence.*

## Core learning and simulation pipeline

![Telos learning pipeline: shared policy receives 348 observations, sends 17 motor commands through the actuator model to 256 parallel MJX simulations, and learns from experiences stored in the replay buffer](docs/assets/readme/core_learning_pipeline.png)

*The top loop shows how the policy controls the robots. The bottom loop shows how it learns from their experiences during training. The network and torque curves are schematic; the robot images are actual MuJoCo renders. During testing, we use the finished policy without further learning. See [Phase 1](docs/phase1/README.md) for SAC training and [Phase 2](docs/phase2/README.md) for the actuator model.*

## Limitations

- One simulated humanoid morphology and one primary RL algorithm; no hardware deployment or Tesla actuator replication.
- Limited training-seed count, unusual stiff-legged gaits and sensitivity to the chosen speed threshold.
- The Phase 2-4 model primarily represents finite bandwidth and delay. Phase 5 also models simplified knee force–speed and linkage limits. The original time-step check (V9) failed; a separate targeted comparison met the amended tolerance. The knee models have not been physically validated.
- The research measures robustness to specific modeled conditions, not real-world safety or guaranteed sim-to-real transfer.

## Documentation and reproduction

- [Documentation center](docs/README.md) - phase reports, learning sequence, project outline revisions and experiment records.
- [Visual gallery](docs/VISUALS.md) - representative locomotion videos, actuator plots and mechanical illustrations.
- [Reproducibility](docs/REPRODUCIBILITY.md) - setup, frozen configurations, checkpoints, evaluation data and code.
- [Project outline Rev. 0.5 (PDF)](docs/Project_Telos_Outline_Rev_0.5.pdf) - approved roadmap, including Phase 5.

**Project roles:** Michael Arrant directs the research, determines scope and approves decisions. Claude assisted with implementation and experiment execution under Michael's direction; ChatGPT assisted with mathematical study, methodological review and repository presentation. The reports and logs document the work and its limitations.
