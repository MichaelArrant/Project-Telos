# Project Telos

[![Concept illustration of humanoid locomotion and actuator response](docs/assets/banner.jpg)](docs/VISUALS.md)

**Learning robust humanoid locomotion under non-ideal actuator dynamics**

**Michael Arrant | Independent deep reinforcement learning and robotics research**

[Explore the phases](#research-phases) | [Visual gallery](docs/VISUALS.md) | [Reports and study guides](docs/README.md) | [Reproduce the results](docs/REPRODUCIBILITY.md)

## Research question

How do actuator dynamics affect learned humanoid locomotion, and can training under physical constraints improve robustness without sacrificing nominal walking performance?

Telos uses Gymnasium Humanoid-v5, MuJoCo and a custom JAX implementation of Soft Actor-Critic (SAC). Rather than assuming that the robot can instantly execute every command, we study finite actuator bandwidth, command delay, unequal joint responses and, in the final phase, mechanical knee constraints.

**Simulation only.** This is a controlled robotics research project, not a physical humanoid or a real-world safety validation.

## See the experiment

[![Representative side-by-side simulation: ideal-trained policy falls, randomized-trained policy continues walking at 6 Hz](docs/assets/readme/locomotion_6hz.gif)](docs/phase4/videos/locomotion_6hz_comparison.mp4)

*Actual MuJoCo output, not concept art. Both policies use actuators limited to 6 Hz, training seed 0 and evaluation start state 3000. The ideal-trained policy falls at 2.9 s; the 3-200 Hz randomized policy completes 15 s. This is one illustrative comparison, not an aggregate benchmark. [Full MP4](docs/phase4/videos/locomotion_6hz_comparison.mp4) | [All evaluation results](docs/phase3/FOLLOWUP_2026-12-24.md).*

## Key research findings

**1. Finite actuator bandwidth can break an otherwise stable walking policy (Phase 2).** Across six frozen SAC policies, the estimated bandwidth at which survival drops to 50% ranged from approximately 7 to 17 Hz. Slowing the hips alone was especially damaging to ideal-trained policies. These are simulator results and the precise threshold is policy-dependent. [Evidence: Phase 2 report](docs/phase2/report/Phase2_Report.pdf) | [Threshold data](docs/phase2/raw_data/thresholds.csv).

**2. Training with randomized bandwidth improved walking under slow actuators (Phase 3).** In the five-seed follow-up, combined walking success at 4-8 Hz averaged approximately 59% for the 3-200 Hz training recipe, versus approximately 0% for ideal-motor training. One randomized seed nevertheless failed the walking criterion throughout that band.

| Training condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|
| Ideal motors | 0% | 0% | 0% | 0% | 0% |
| Random 3-200 Hz | 81% | 54% | 0% | 81% | 80% |

*Values are rounded means across the tested 4, 5, 6 and 8 Hz conditions, with 100 fresh start states per condition. Success requires both survival for 15 s and average forward speed of at least 1 m/s. Five seed pairs do not establish statistical significance at 0.05; see [E3 follow-up](docs/phase3/FOLLOWUP_2026-12-24.md#e3-two-more-training-seeds).*

![Per-training-seed results for the five-seed bandwidth follow-up](docs/phase3/figures/p3_followup_e3_seeds.png)

**3. Robustness does not automatically transfer to new fault types (Phase 4).** At matched training budgets, pure-delay and single-slow-joint-group tests produced gains in some seed pairs and losses in others. Both prespecified transfer hypotheses were inconclusive. [Evidence: Phase 4 report](docs/phase4/report/Phase4_Report.pdf) | [Held-out protocol](docs/phase4/HELD_OUT_PROTOCOL.md).

**4. Staying upright is not the same as walking well.** Some policies survive the entire episode but shuffle below the speed threshold. No tested recipe meets the original nominal-performance cost bar on every training seed. [Evidence: Phase 3 follow-up](docs/phase3/FOLLOWUP_2026-12-24.md#e1-survival-overstates-walking-for-several-policies) | [Phase 4 report](docs/phase4/report/Phase4_Report.md).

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
