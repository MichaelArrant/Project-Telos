# Plan: Telos SAC in JAX on MJX Humanoid-v5

Status: proposed 2026-12-21. Stage 0 and Stage 1 need no approval because there is no long training. **Stage 2 onwards needs Michael's approval** of this plan.
Decisions it implements: D001 (train on MJX), D002 (SAC is primary), and Michael's approval at 15:23 UTC of our own JAX SAC built up incrementally.

## Why this exists

This work serves the research question, robustness to non-ideal actuator dynamics. Phase 2 and Phase 3 need many training runs, one for each actuator setting and seed. Each run takes 3 to 4 h with SB3 SAC on CPU, which makes a sweep impractical. A SAC we understand line by line, running on the GPU, makes those sweeps affordable. It also makes the algorithm transparent.

The goal is a SAC that is correct, instrumented and fast enough. It is not a research project in RL algorithms, so the time budget and stop rules below are hard limits.

## Stage 0: groundwork (no training)

- Make the MJX env ready for training: an episode wrapper (1000-step limit, with truncation flagged separately from termination) and auto-reset.
- Turn on JAX's persistent compilation cache so the ~8-minute compile is paid once.
- Action scaling: the policy outputs tanh in [-1, 1] and the env receives 0.4·a, the same as SB3.

## Stage 1: vanilla SAC, built and verified piece by piece

**Code:** `src/telos_sac/`. It contains networks, the distribution, losses, the replay buffer, the training loop and the logger. Each part is a pure function, tested on its own.

**Components and the tests each must pass before any long run** (tests in `tests/`):

| Component | Test | Pass criterion |
|---|---|---|
| Gaussian actor (mean, log-std clipped to [-20, 2], as in SB3) | shapes and clipping | exact |
| Reparameterized sample a = tanh(μ + σ·ε) | gradient of a mean action wrt μ, σ vs finite differences | rel. error < 1e-4 |
| Tanh log-prob correction: log π(a) = log N(u) − Σ log(1 − tanh²u) | (1) vs numerically stable form 2(log2 − u − softplus(−2u)); (2) vs SB3/PyTorch on identical inputs; (3) the density integrates to 1 (1-D numerical quadrature) | (1)(2) < 1e-5; (3) within 1e-3 |
| Twin critics and Bellman target y = r + γ(1−terminated)(min Q' − α log π') | hand-computed 2-transition example; truncation bootstraps, termination does not | exact to 1e-6 |
| Critic, actor and temperature losses and gradients | same weights and batch, compared with a PyTorch reference that mirrors SB3's equations | losses and gradients < 1e-5 |
| Automatic temperature (loss −log α·(log π + H̄), H̄ = −17) | sign check: α goes up when entropy < target, down when above | exact sign; magnitude vs analytic |
| Polyak update θ' ← τθ + (1−τ)θ' | one step and 1/τ steps against closed form | < 1e-7 |
| Replay buffer (ring, on GPU) | wrap-around, uniform sampling (chi-square), stores terminated and truncated separately | p > 0.01; exact |
| Whole agent | learns a small known task (JAX Pendulum swing-up, a standard SAC sanity task) | return > −250 within 20k steps on 3 of 3 seeds |
| Determinism | same seed twice | identical, or differences explained (GPU reduction order) |

**Runtime:** about 4 to 6 h of my work. GPU use is minutes only.

## Stage 2: reproducible vanilla baseline on MJX Humanoid-v5 (needs approval)

- **Settings, matching SB3 so the comparison means something:** networks 256×256, lr 3e-4, batch 256, buffer 1M, γ 0.99, τ 0.005, auto-α with target −17, learning_starts 10k, update-to-data ratio 1. To keep UTD at 1 with N parallel envs, we take N gradient steps for every vector env step.
- **Pilot run:** 1 seed, 1M steps, 16 parallel envs. Checks that it learns and measures throughput.
- **Baseline:** 3 seeds, 3M steps each, run one at a time.
- **Benchmark, recorded for each run:** env steps/s, gradient updates/s, GPU utilization (nvidia-smi sampled every 5 s), peak VRAM, compile time, and wall time.
- **Logged every 5k steps:** α, policy entropy, critic loss, actor loss, mean Q, Q vs Monte-Carlo return on eval episodes (over-estimation bias), gradient norms, the 4 reward components, survival, speed and gait metrics.
- **Evaluation:** the fixed 10-seed protocol, on MJX and also on CPU Gymnasium (cross-simulator check).

**Estimated runtime.** This needs measuring in the pilot; the estimate is UTD-bound. A batch-256 update of 256×256 MLPs costs roughly 0.5 to 1 ms on this GPU, so 1M steps take about 10 to 20 min plus env stepping. Budget about 1 h per 3M-step seed, so **about 3 to 4 h for the 3-seed baseline**. SB3 needs about 12 h per seed.

**Acceptance criteria (Stage 2):**
1. Learning is comparable to SB3 per env step: at 1M steps, eval return is within SB3's seed range ±20% (SB3: ~5,100 to 5,200). Identical curves are not required. Any larger gap gets a written failure analysis before going further.
2. At 3M steps: the Phase 1 bar is met on the 10 fixed seeds, on both MJX and CPU Gymnasium. The proposed bar is 100% survival and mean speed ≥ 1 m/s. **Michael still needs to confirm this bar.**
3. Reproducible: the same seed gives the same result (or a documented tolerance).
4. At least 3x faster wall-clock than SB3 to the same return. Otherwise the GPU path isn't worth its complexity, and that is written down.

## Stage 3: controlled FastSAC ablations (needs approval of the list)

**Method:** change one thing at a time from the Stage 2 baseline. Run 3 seeds each, all with the same eval protocol and logs.

**Primary metrics:** wall-clock time to the bar, final return, stability (seed spread, Q overestimation, entropy behaviour).

**Rule:** a change is adopted only if its effect is larger than the seed-to-seed spread. Each adopted or rejected change gets a decision entry with the evidence.

**Candidate order,** from most to least relevant to our setting. The order is chosen from our own diagnostics, not copied from the paper:
1. Parallelism and the update ratio: number of envs {16, 256, 1024} × gradient steps per vector step × batch {256, 2k, 8k}. This is where wall-clock speed comes from, so it is the most important.
2. LayerNorm in the critic (and actor). This is stability at large batch.
3. Averaging the two target Qs instead of the min. The paper reports this helps only together with LayerNorm, so it is tested after #2.
4. Exploration: initial α (1 vs 0.001), target entropy (−17 vs −8.5 vs 0), and the log-std cap. This is chosen by what our α and entropy logs show.
5. Discount γ 0.99 vs 0.97. This is a sensitivity check; their 0.97 was for a different reward.
6. Distributional (C51) critic. Only if critic instability is seen in 1 to 5, because it is the most complex change.

**Estimated runtime:** about 1 h per configuration-seed, so about 3 h per ablation with 3 seeds. Items 1 to 5 come to about 15 to 20 GPU-hours, run overnight one at a time, never more than one GPU job at once.

**Acceptance (Stage 3):** a documented "Telos SAC" configuration that reaches the bar in less wall-clock time than Stage 2, stable across 3 seeds, with every component justified.

## Stage 4: PPO reference (secondary, bounded)

The existing E008 PPO run stays as the reference. At most one PPO baseline, 3 seeds on our MJX Humanoid-v5 (about 1 h total), to compare against the final SAC config. No PPO tuning.

## Hard limits (to keep this from becoming its own project)

- **Budget:** about 25 GPU-hours and about 3 working days in total for Stages 1 to 3. If the Stage 2 criteria are not met within the budget, stop and bring Michael a failure analysis rather than keep tuning.
- **Phase 2 starts** as soon as a Stage 2 or 3 configuration passes the bar. It adds the first-order actuator filter in the MJX env, validated against its analytical step response. Ablation items that are still open may be dropped.
- Existing results and runs are never modified. New runs go in new directories, logged in EXPERIMENT_LOG and COMPUTE_LOG.

## Decisions Michael needs to make

1. Approve Stages 2 and 3 as written: budget, settings and ablation order.
2. Confirm the Phase 1 acceptance bar: 100% survival on the 10 fixed seeds and ≥ 1 m/s, on both simulators.
