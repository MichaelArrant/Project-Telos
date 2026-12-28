# Reproducibility

[Project home](../README.md) | [Documentation center](README.md) | [Visual gallery](VISUALS.md)

Telos preserves the final policies, experiment configurations, numerical results, scripts and research protocols. Begin by reproducing a small CPU evaluation before attempting training. The reproduction scope is the simulation research in the reports, not a physical robot.

## Software and hardware

| Component | Documented environment |
|---|---|
| CPU evaluation | Windows, Python 3.11.2, Gymnasium Humanoid-v5, MuJoCo 4.2.0 |
| GPU training | WSL2 Ubuntu 22.04, RTX 2080 SUPER (8 GB), JAX 0.6.2 with CUDA 12, MuJoCo/MJX 3.17.0 |
| Baseline comparison | Stable-Baselines3 SAC on CPU |
| Later held-out evaluation | Linux cloud CPU (Phase 4 report details the cross-machine checks) |

- [Locked Windows requirements](../requirements-lock.txt)
- [Full environment freezes](../configs/environment_freeze/)
- [Phase 1 report](phase1/report/Phase1_Report.md) - setup, training parameters and verification history.
- [JAX SAC implementation plan](plans/2026-12-21_jax_sac_plan.md)

## Quick start: frozen CPU policy

From PowerShell on Windows, with Python 3.11 and Git installed:

```powershell
git clone https://github.com/MichaelArrant/Project-Telos.git
cd Project-Telos
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe experiments/evaluate.py --jax-actor runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl
```

The last command evaluates a saved reference policy on the script's default development seeds; it does not retrain. Installation may take several minutes or longer depending on the network and hardware. For a fresh evaluation, use the exact recorded command and environment from the associated experiment log. Do not use final reserved seeds to tune policies.

## Evidence by phase

### Phase 1

- [Frozen baseline configuration](../configs/phase1_frozen_baseline.json) and [run configuration notes](../configs/README.md)
- [SAC source](../src/telos_sac/) | [SAC math tests](../tests/test_sac_math.py) | [SB3 reference tests](../tests/reference/)
- [Training and evaluation scripts](../experiments/) | [MJX environment](../experiments/mjx/)
- [Raw data index](phase1/raw_data/README.md) | [Checkpoint evaluation results](../results/stage2/) | [Run folders](../runs/)
- [Report](phase1/report/Phase1_Report.md) | [Media manifest](phase1/media_manifest.json)

### Phase 2

- [Verified actuator model](../experiments/phase2/actuator.py) | [Actuator checks](../experiments/phase2/verify_actuator.py) | [Evaluation scripts](../experiments/phase2/)
- [Approved plan](phase2/PLAN_v2_approved.md) | [Frozen sweep protocol](phase2/STAGE2B_PROTOCOL.md)
- [Raw data index](phase2/raw_data/README.md) | [Results and verification](../results/phase2/) | [Report](phase2/report/Phase2_Report.md)

### Phase 3

- [Training plan and amendments](phase3/PLAN.md) | [Validation protocol](phase3/VALIDATION_P3.md)
- [MJX model](../experiments/mjx/telos_humanoid_mjx.py) | [Follow-up scripts](../experiments/followup/)
- [Frozen follow-up protocol](plans/2026-12-24_followup_protocol.md) | [Follow-up E1-E4](phase3/FOLLOWUP_2026-12-24.md)
- [Raw data index](phase3/raw_data/README.md) | [Phase 3 results](../results/phase3/) | [Follow-up results](../results/followup/)

### Phase 4

The [held-out protocol](phase4/HELD_OUT_PROTOCOL.md) was frozen before running. The [original-objectives audit](phase4/PHASE4_AUDIT.md) documents coverage and limits.

- [Every held-out episode and summary](../results/phase4/held_out/)
- [Phase 4 report](phase4/report/Phase4_Report.md)
- [Sweep, analysis, figure and media scripts](../experiments/phase5/) (Phase 4 task argument)

The report's reproduction sequence, using the appropriate environment, is:

```bash
python experiments/phase5/sweep.py phase4
python experiments/phase5/analyze.py phase4
python experiments/phase5/figures.py phase4
```

The original run took about 28 minutes on four cloud CPU cores; rerun time will vary. These scripts may write results: reproduce in a separate checkout and retain the frozen evidence.

### Phase 5 (evaluation complete)

- [Frozen protocol](phase5/PROTOCOL.md) | [Model and experimental scripts](../experiments/phase5/) | [Verification outputs](../results/phase5/verification/)

- [5A joint-group data](../results/phase5/5a/) | [5B knee data and invalidated cells](../results/phase5/5b/) | [5C held-out results](../results/phase5/5c/)
- [Time-step comparison](phase5/TIMESTEP_CHECK.md) | [Phase 5 report](phase5/report/Phase5_Report.md) | [Independent saved-results audit](../experiments/phase5/audit_saved_results.py)

To validate the saved episode records and regenerate the numerical checks without running simulations:

```bash
python experiments/phase5/audit_saved_results.py
```

Set F was used for the one-time 5C evaluation; Set R remains reserved. Preserve the frozen evidence and explicitly invalidated cells. Do not reuse reserved starts or launch retraining without separate approval.

## Data, seed hygiene and scope of reproduction

[Validation seeds](VALIDATION_SEEDS.md) documents the evaluation split and the restrictions on final reserved seeds. Training seeds are independent policy runs; evaluation start states characterize a fixed policy under a specific condition. Do not pool episodes as independent evidence about training variability.

| Record | Where |
|---|---|
| Configurations, progress, checkpoints and evaluations | [runs/](../runs/) |
| Evaluation records and summary statistics | [results/](../results/) |
| Dated experiment history and failures | [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |
| Compute time | [COMPUTE_LOG.md](COMPUTE_LOG.md) / [COMPUTE_SUMMARY.md](COMPUTE_SUMMARY.md) / [CSV ledger](compute_runs.csv) |
| Source versions and dependency environments | [configs/](../configs/) |
| Interim report generation | [reports/](../reports/) |
| Navigation media generation | [Asset builder](assets/readme/build_navigation_assets.py) |

Final policy checkpoints are tracked. Some intermediate training checkpoints, per-step trajectories and the third-party reference export are **not** in GitHub. The [local-only inventory](NOT_IN_GIT.md) describes these limits. Reported summaries can be inspected from saved data; reproducing every historical diagnostic at arbitrary intermediate checkpoints may require the local artifacts.

A numerical result, a visual example and a mathematical verification have different evidentiary roles. Match the claim to its source, use identical evaluation conditions and report negative or inconclusive outcomes.
