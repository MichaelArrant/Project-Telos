# Project Telos - 2027

![Concept illustration of humanoid locomotion and actuator-response dynamics](docs/assets/banner.jpg)

**Learning Robust Humanoid Locomotion Under Non-Ideal Actuator Dynamics**

Independent research by **Michael Arrant**. Telos asks two things about a simulated humanoid whose walking policy is learned with Soft Actor-Critic (SAC):
- How does it cope when its motors cannot respond instantly?
- Does training under those limits make it more robust?

Simulation only; **no physical deployment or safety claims**.

**Roles.** Michael Arrant leads and orchestrates the project and makes the decisions. Claude, an AI coding agent, wrote the code and helped conduct the experiments, with Michael's explicit permission and under Michael's direction.

[**Phase 1 report (PDF)**](docs/phase1/report/Phase1_Report.pdf) · [**Phase 1 visuals and videos**](docs/phase1/Visuals.md) · [**Project outline Rev 0.5 (PDF)**](docs/Project_Telos_Outline_Rev_0.5.pdf)

## Research question

How do non-ideal actuator dynamics affect the stability of reinforcement-learning-based humanoid locomotion, and can training under these physical constraints improve robustness without significantly sacrificing nominal performance?

## Phases

| Phase | Topic | Status | Folder |
|---|---|---|---|
| **Phase 0** | Mathematics study: SAC theory, control theory, actuator dynamics | In progress (separate study) | [docs/phase0](docs/phase0/) |
| **Phase 1** | SAC walking baseline: a reproducible nominal walking policy | **Complete** (Dec 22, 2026) | [docs/phase1](docs/phase1/) |
| **Phase 2** | Actuator dynamics: verify a bandwidth model, measure how walking fails as motors slow | **Complete** | [docs/phase2](docs/phase2/) |
| **Phase 3** | Robust learning: train under modeled constraints (initially dynamics randomization) | **Reported, awaiting review** | [docs/phase3](docs/phase3/) |
| **Phase 4** | Evaluation: robustness vs nominal performance on held-out conditions, with matched budgets | **Complete** (Dec 27, 2026; [report](docs/phase4/report/Phase4_Report.pdf)) | [docs/phase4](docs/phase4/) |
| **Phase 5** | Mixed actuators: joints with different bandwidths, knees with force, speed and lever-arm limits | **In progress** ([protocol](docs/phase5/PROTOCOL.md)) | [docs/phase5](docs/phase5/) |

## Phase 1: SAC walking baseline

- **Our own SAC,** written in JAX, trains **256 humanoids in parallel on the GPU** (MuJoCo MJX).
- **Speed:** a 3M-step run takes about **1 hour**, against **13.4 hours** for the standard Stable-Baselines3 (SB3) SAC on the CPU.
- **Task:** the stock Gymnasium Humanoid-v5, unchanged.

![Our three final policies and SB3 at the same moment of the same episode](docs/phase1/figures/four_policies_snapshot.png)

| Result | Value |
|---|---|
| Survival on 100 never-used start states (3 seeds, CPU and GPU simulators) | **99%** (SB3 reference: 97–98%) |
| Walking speed of the final policies | 0.8–1.2 m/s |
| Training time per 3M-step run | ~1.0 h (SB3: 13.4 h) |
| GPU and CPU simulators agree | within 1 point of survival and 0.01 m/s |
| First Phase 2 signal: slower actuators | every policy walks at 20 Hz and falls at 6 Hz or slower |

**Limitations, documented rather than tuned away:**
- Training is less steady than SB3's: about 85% vs 95% survival late in training.
- One seed walks slowly (0.8 m/s).
- Every SAC policy, SB3 included, has a stiff, jittery gait.

The [full Phase 1 report](docs/phase1/report/Phase1_Report.pdf) ([Markdown version](docs/phase1/report/Phase1_Report.md)) covers:
- all 30 experiments;
- every bug and how it was fixed;
- what worked and what didn't;
- ideas to come back to.

![Reference policy walking, 8 frames 0.15 s apart](docs/phase1/figures/gait_filmstrip_seed0.png)

## Phase 2: Actuator bandwidth (Stages 2A–2C, frozen policies)

- **The model:** an exact first-order lag on every motor, inserted at the 3 ms physics step. It passes 7 verification tests (step, magnitude and phase response, bit-for-bit nominal identity, match with MuJoCo's own `filterexact`, no added delay).
- **The test:** the six frozen policies were evaluated zero-shot at 13 bandwidths, from ideal down to 2 Hz, in 5,650 episodes.

![Survival and speed vs actuator bandwidth for the six frozen policies](docs/phase2/figures/p2_degradation_curves.png)

**Findings:**
- **Every policy fails between about 20 and 6 Hz.** The 50%-survival bandwidth is 7–17 Hz depending on the policy, and varies more between training seeds than between evaluation seeds.
- **Falls are mostly mid-walk.**
- **The hips matter most.** Slowing only the hip motors reproduces most of the failure; the arms hardly matter.
- **Pure delay** breaks walking at about 9–15 ms.
- **The best-supported precursor is saturation.** Commands pin at their limits over the ~1.5 s before a fall, faster than the lagged motors can follow. Command "jitter" did not predict who falls.

[Phase 2 report (PDF)](docs/phase2/report/Phase2_Report.pdf) · [Phase 2 folder](docs/phase2/)

## Documentation

| Material | Where to find it |
|---|---|
| Phase 0 mathematics | [SAC study guide (PDF)](docs/phase0/Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf) · [Study progress](docs/phase0/STUDY_PROGRESS.md) |
| Phase 1 technical report | [PDF](docs/phase1/report/Phase1_Report.pdf) · [Markdown](docs/phase1/report/Phase1_Report.md) |
| Phase 2 report (Stages 2A–2C) | [PDF](docs/phase2/report/Phase2_Report.pdf) · [Markdown](docs/phase2/report/Phase2_Report.md) · [Raw data index](docs/phase2/raw_data/README.md) |
| Compute time, every job | [Summary](docs/COMPUTE_SUMMARY.md) · [Ledger](docs/COMPUTE_LOG.md) · [Per-job CSV](docs/compute_runs.csv) |
| Visuals and videos | [Phase 1 gallery](docs/phase1/Visuals.md) · [Videos](docs/phase1/videos/) · [All figures](docs/phase1/figures/) |
| Raw data (every run's settings, training logs, evaluations; Excel-ready summaries) | [Raw data index](docs/phase1/raw_data/README.md) · [Results](results/) · [Runs](runs/) |
| Experiment log (every experiment, command and failure analysis, dated, append-only) | [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) |
| Compute log | [COMPUTE_LOG.md](docs/COMPUTE_LOG.md) |
| Literature and analysis notes | [docs/notes](docs/notes/) |
| Reserved validation seeds | [VALIDATION_SEEDS.md](docs/VALIDATION_SEEDS.md) |
| Project outline | [Rev 0.5 (PDF)](docs/Project_Telos_Outline_Rev_0.5.pdf), with Phase 5 and a revision history · [Rev 0.3 (PDF)](docs/Project_Telos_Outline_Rev_0.3.pdf), kept unchanged (its page headers say Rev 0.2) |
| Interim reports from Phase 1 | [reports/](reports/) |

## Repository structure

| Folder | Contents |
|---|---|
| [docs/](docs/) | One folder per phase (`phase0/` to `phase5/`), plus the experiment and compute logs, notes and plans |
| [src/telos_sac/](src/telos_sac/) | Our SAC in JAX: networks, tanh-Gaussian policy, replay buffer, updates, environment adapters, training loop |
| [experiments/](experiments/) | Evaluation, the MJX Humanoid-v5 environment (`mjx/`), analysis, media and run scripts |
| [configs/](configs/) | The frozen Phase 1 baseline configuration |
| [tests/](tests/) | SAC math unit tests and the update-by-update comparison with SB3 |
| [runs/](runs/) | One folder per training run: settings, training log, evaluations, final policy |
| [results/](results/) | All evaluation results (JSON, per episode) |
| [reports/](reports/) | Report-building scripts and interim Phase 1 reports |

## Getting started

```bash
git clone https://github.com/MichaelArrant/Project-Telos.git
cd Project-Telos
python -m venv .venv
.venv/Scripts/activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-lock.txt
# Evaluate the Phase 1 reference policy on the CPU simulator (10 dev seeds):
python experiments/evaluate.py --jax-actor runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl
```

**GPU training** needs Linux (we use WSL2 Ubuntu-22.04) with JAX 0.6.2 (CUDA 12) and MuJoCo MJX 3.17.0. See section 3 of the [Phase 1 report](docs/phase1/report/Phase1_Report.md) and [the training plan](docs/plans/2026-12-21_jax_sac_plan.md).

The final policy of every run is in the repository. The intermediate checkpoints (about 1.6 GB) are not.
