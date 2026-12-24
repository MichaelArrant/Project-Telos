# SAC, PPO, TD3, FastSAC and FastTD3 for humanoid locomotion: review and feasibility

Michael Arrant · Project Telos · 2026-12-24 · for review · **literature review only**

Nothing was trained, simulated, benchmarked or tested for this note, and no code, dependency or frozen baseline changed. Nothing here is approval to run anything.

It builds on the [literature audit of our SAC (2026-12-22)](2026-12-22_literature_audit.md) and the [parallel-SAC literature check (2026-12-21)](2026-12-21_literature_parallel_sac.md), and does not repeat their line-by-line settings table.

## 1. Answer first

- **A PPO comparison would strengthen the research question, if it is designed as a check that our actuator findings are not special to SAC.** It would not be worth running as a speed or score contest.
- **A FastSAC or FastTD3 comparison would add little to the research question now.** Their published advantage is training time on much larger GPU setups. It changes several design choices at once, and it does not address actuator dynamics by itself.
- **Plain TD3 is not worth a run.** The evidence for it at scale is for FastTD3 and related recipes, not the 2018 algorithm.
- **In a targeted search I found no study that compares these five algorithms under a controlled actuator bandwidth.** That is a gap in what I found, not proof that none exists.

## 2. The five algorithms

| Algorithm | Data use | Policy | Core idea | Typical scale in the cited work |
|---|---|---|---|---|
| PPO [1] | On-policy (discards data after each update) | Stochastic Gaussian | Clipped policy updates | Thousands of parallel environments [4] |
| TD3 [2] | Off-policy (replay buffer) | Deterministic plus added noise | Two critics, take the minimum; delayed actor updates | One environment |
| SAC [3] | Off-policy | Stochastic, usually tanh-squashed | Maximizes reward plus entropy | One environment |
| FastTD3 [6] | Off-policy | As TD3 | Parallel simulation, very large batch, distributional critic | 128–4,096 environments, batch 32,768, one A100 |
| FastSAC [7] | Off-policy | As SAC, noise capped, low initial temperature | As above, plus layer normalization and mean of two critics | Thousands of environments, batch up to 8K, one RTX 4090 |

## 3. What the literature says, by question

**Training stability**

- **Off-policy methods need extra care with many parallel environments.** FastSAC names a noise cap (σ ≤ 1), a low initial temperature, layer normalization and mean-of-Q as its stabilizers, and reports that an earlier FastSAC setup was unstable [7]. FastTD3 also reports that its own SAC variant "tends to be unstable" [6].
- **SAC can be made to work at 8,192 environments** with joint-limit action bounds, a small initial standard deviation, correct timeout bootstrapping and 5-step returns. The authors still report more seed-to-seed variation than PPO [8].
- **All deep RL results vary with seeds and implementation**, which limits what a few runs can show [11].
- **Ours:** we saw the same pattern. At 256 environments plain SAC was less steady than at 32 (E014). The σ cap and pre-tanh penalty closed most of the gap. The other two published fixes we tried alone, observation normalization and target entropy 0, both failed our rule (P1, P2).

**Sample efficiency (environment steps)**

- SAC's authors report better sample efficiency and final performance than earlier on-policy and off-policy methods, with similar results across seeds [3]. That was on single environments.
- PQL reports that off-policy learning keeps its sample-efficiency advantage while also beating PPO on wall-clock time in massively parallel simulation [5].
- FastSAC compares wall-clock time, not environment steps, so it says nothing about sample efficiency [7].
- **Ours:** 3M steps is enough for our SAC to walk. We have no matched PPO result on our model.

**Wall-clock training time**

| Claim | Hardware and task | Source |
|---|---|---|
| PPO walks a quadruped on flat ground in under 4 minutes | One workstation GPU, ANYmal | [4] |
| FastTD3 solves a range of tasks in under 3 hours, and trains humanoid locomotion faster than PPO, especially on rough terrain | One A100 | [6] |
| FastSAC and FastTD3 train a humanoid walking policy in 15 minutes, well ahead of PPO (no numeric PPO time in the text read) | One RTX 4090, Unitree G1 and Booster T1 | [7] |
| Modified SAC closes the performance gap to PPO, but a wall-clock gap remains | RTX 3090, quadrupeds and humanoids | [8] |
| A newer SAC-family method, FlashSAC, needs about 20 minutes vs about 3 hours for PPO on flat ground | RTX 5090 | [9] |

"Off-policy is faster than PPO" therefore depends on the recipe, task and hardware. It is not a property of the algorithm name.

**Parallel environment scalability**

- PPO was designed around it in practice: thousands of environments on one GPU [4].
- PQL scales Q-learning to tens of thousands of environments [5]. FastTD3 finds that parallel environments speed up TD3 substantially [6]. FastSAC shows the effect most clearly on motion tracking [7].
- **Ours:** our physics measured 5,422 steps/s at 256 copies and 18,404 at 8,192 (E006). More environments would buy physics throughput, but plain SAC got less steady as the count rose.

**Gait quality**

This is the thinnest area.

- **Algorithm choice can change the gait under an identical reward.** In FastTD3's Figure 7, a reward tuned for PPO gave FastTD3 abrupt, undeployable arm motion, while PPO walked naturally. With stronger penalties FastTD3 became smooth, and PPO then walked slowly. No numeric smoothness metric is reported [6].
- High reward does not always mean natural movement on the Unitree G1 [8].
- Smoothness penalties (CAPS) can be added to TD3, SAC, DDPG or PPO. They were tested on small Gym tasks and a quadrotor, not a humanoid [10].
- **Ours:** every SAC policy, SB3 included, has knees bent only 2–8° and 73–92% of command energy above 5 Hz (E024/E026). We do not know whether PPO on our model would differ.

**Robustness under non-ideal actuator dynamics**

- Sim-to-real work handles actuators by **modeling or randomizing them**, not by changing algorithm. Examples: a learned actuator network with TRPO [12]; a motor model, latency and dynamics randomization with PPO [13]; randomization of 95 dynamics values with a recurrent deterministic-policy method [14].
- FastSAC's locomotion setup randomizes action delay and PD gains, with the same reward for FastSAC, FastTD3 and PPO [7]. Its robustness claims concern pushes and training under randomization, not a controlled sweep of actuator bandwidth.
- **Ours:** Phase 2 and 3 measured exactly that sweep, for SAC only. Ideal-motor policies break around 9–15 Hz; randomized training moves this to about 3–7 Hz, at a cost in some seeds.

## 4. What applies to Telos

| Topic | Published setups | Telos | Consequence |
|---|---|---|---|
| Actions | Joint position targets with a PD controller [7][8] | Direct torque, ±0.4, 17 motors | Action-bound advice does not transfer. Our filter acts on torque, so its bandwidth numbers are not directly comparable with PD-target hardware |
| Reward | Velocity tracking with action-rate and other penalties [7][8] | Stock Humanoid-v5: large alive bonus, forward speed, small effort cost, no smoothness term | Gait and tuning results will not transfer directly. This reward does not discourage jitter |
| Robot | Unitree G1, T1, quadrupeds | Gymnasium humanoid, 348 observations including contact forces, no ankle motors | Network and normalization results may differ (normalization alone hurt us) |
| Randomization | Masses, friction, gains, delay, pushes | Motor bandwidth only | Robustness claims from those setups are broader than ours |
| Hardware | A100, RTX 4090, RTX 5090 | RTX 2080 SUPER, 8 GB, via WSL2 | Published minutes will not be our minutes |
| Aim | Fast sim-to-real training | A research question about actuator dynamics | Speed matters only as far as it buys more seeds and conditions |

## 5. Expected computational requirements

Measured numbers are from our logs. Everything else is an **estimate that has not been benchmarked**.

| Option | Per run | Memory | Engineering needed | Confidence |
|---|---|---|---|---|
| Our SAC (current) | **Measured:** about 1.0 h nominal; 1.5–1.7 h for the Phase 3 randomized runs (3M steps) | **Measured:** replay of 1M transitions is 2.8 GB | None | High |
| PPO on our MJX Humanoid-v5 | About 1–4 h, for 50–200M steps. Physics alone is about 1.5 h per 100M at our measured rate | No replay buffer; 8 GB should be enough | A trainer on our environment, verification, evaluation export. Our earlier Brax PPO run (52M steps in 15 min) used Brax's simpler humanoid, so it does not predict this | Medium to low |
| FastSAC | Perhaps 1–3 h | 4M transitions would need about 11 GB and would not fit, so the buffer must be smaller | Layer norm, distributional critic, mean-of-Q, large batches, n-step or γ changes | Low |
| FastTD3 | Similar to FastSAC | Same limit; its batch of 32,768 is large for this card | A new actor and noise scheme as well | Low |
| Plain TD3 | Similar to SAC | As SAC | Small | Medium |

## 6. Would a comparison strengthen the research question?

The question: how do non-ideal actuator dynamics affect the stability of RL-based humanoid locomotion, and can training under them improve robustness without much nominal cost?

**PPO: yes, conditionally.**

- Today every answer we have is "for SAC on this task". A reviewer can fairly ask whether the collapse band and the benefit of randomization come from the robot or from SAC.
- PPO is the most different algorithm (on-policy, unsquashed Gaussian) and the usual one in legged robotics, so agreement would be strong support and disagreement would be a finding.
- It also tests a lead from Phase 2. Policies that saturated more with ideal motors tended to fail at higher bandwidths (ρ = 0.71 across only 6 policies). PPO may give a different saturation level, which would probe that relation. This is a hypothesis, not a prediction.
- The cost is real: a new trainer to verify, and tuning effort that must be fair to both sides.

**FastSAC or FastTD3: not now.** They would answer "which recipe trains fastest and highest on our machine". That is a useful engineering question and a different one. If they are ever wanted, the reason would be to afford more seeds, and that should be decided on a measured speed benchmark.

## 7. Possible future experiments (none approved)

| ID | Experiment | What it would answer | Rough cost | My view |
|---|---|---|---|---|
| F0 | No new training: report one smoothness and saturation table for all existing policies from saved data | Is there a baseline any new algorithm can be compared with? | Analysis only; may need short CPU re-evaluation if traces are missing | Recommended first, cheap |
| F1 | PPO pilot, nominal only, 1 seed, on our unchanged Humanoid-v5 MJX model, with a pass rule written first | Can PPO walk here with acceptable survival and speed? | Trainer work plus a few GPU-hours | Recommended if you want the comparison |
| F2 | PPO matched study: nominal and 3–200 Hz randomized, 3 seeds each, same bandwidth sweep and fresh seeds | Do the Phase 2 and 3 conclusions hold for PPO? | About 6–24 GPU-hours | Only if F1 passes |
| F3 | FastSAC speed benchmark | Could it buy more seeds on this card? | Implementation is the main cost | Not recommended now |
| F4 | TD3 | Little | Low to medium | Not recommended |

Rules to fix before F1 or F2: the same reward, observations, evaluation protocol and seed sets (new reserved seeds); comparisons reported both at matched environment steps and matched wall-clock time; a stated tuning budget for PPO; results reported per training seed.

## 8. Limits of this review

- It is focused, not systematic. Papers were found by web search and read through automated page fetches, parts of long papers as summaries. I did not re-check numbers against the PDFs or read every appendix.
- [7], [8] and [9] are recent preprints or reports from the groups that propose the methods.
- "Not reported" means not found in the text read.
- Run-time and memory estimates for algorithms we have not run are informed guesses.

## References

1. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
2. Fujimoto, van Hoof, Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
3. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* 2018. [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)
4. Rudin et al. *Learning to Walk in Minutes Using Massively Parallel Deep RL.* CoRL 2021. [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
5. Li et al. *Parallel Q-Learning.* ICML 2023. [arXiv:2307.12983](https://arxiv.org/abs/2307.12983)
6. Seo et al. *FastTD3: Simple, Fast, and Capable RL for Humanoid Control.* 2025. [arXiv:2505.22642](https://arxiv.org/abs/2505.22642)
7. Seo et al. *Learning Sim-to-Real Humanoid Locomotion in 15 Minutes.* 2025. [arXiv:2512.01996](https://arxiv.org/abs/2512.01996)
8. Sabatini, Li, Hutter. *Bridging the Gap: Enabling SAC for High Performance Legged Locomotion.* 2026. [arXiv:2605.24975](https://arxiv.org/abs/2605.24975)
9. Kim et al. *FlashSAC.* 2026. [arXiv:2604.04539](https://arxiv.org/abs/2604.04539)
10. Mysore et al. *Regularizing Action Policies for Smooth Control with RL (CAPS).* ICRA 2021. [arXiv:2012.06644](https://arxiv.org/abs/2012.06644)
11. Henderson et al. *Deep Reinforcement Learning that Matters.* AAAI 2018. [arXiv:1709.06560](https://arxiv.org/abs/1709.06560)
12. Hwangbo et al. *Learning Agile and Dynamic Motor Skills for Legged Robots.* Science Robotics 2019. [arXiv:1901.08652](https://arxiv.org/abs/1901.08652)
13. Tan et al. *Sim-to-Real: Learning Agile Locomotion for Quadruped Robots.* 2018. [arXiv:1804.10332](https://arxiv.org/abs/1804.10332)
14. Peng et al. *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.* 2017. [arXiv:1710.06537](https://arxiv.org/abs/1710.06537)
