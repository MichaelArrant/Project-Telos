# Project Telos: review guide (for ChatGPT or any outside reviewer)

## Message to paste

> Hi. I want a critical review of my research project, Project Telos: training a simulated humanoid to walk with Soft Actor-Critic when its motors respond slowly. Everything is public at https://github.com/MichaelArrant/Project-Telos. Please follow `docs/REVIEW_GUIDE_FOR_CHATGPT.md` in that repository (attached, or linked here: https://github.com/MichaelArrant/Project-Telos/blob/main/docs/REVIEW_GUIDE_FOR_CHATGPT.md). Read the Phase 1-4 reports, the Phase 3 follow-up and the current Phase 5 protocol; check the code and raw data behind their claims. Tell me what is wrong, weak or missing, separating completed results from planned or ongoing experiments. Be blunt. If you cannot open a link, say so instead of guessing what it contains.

## Ground rules for the reviewer

- **Open the files.** Say which files you actually read. Separate what you checked from what you infer.
- If a `github.com` page will not load, replace `https://github.com/MichaelArrant/Project-Telos/blob/main/` with `https://raw.githubusercontent.com/MichaelArrant/Project-Telos/main/`. Each report has a Markdown version, which is easier to read than the PDF.
- **Roles.** Michael Arrant orchestrated the project: set the research question, directed the work and made the decisions. An AI coding agent (Claude) wrote the code and helped conduct the experiments, with Michael's explicit permission and under Michael's direction.
- Phase 3 and its follow-up included AI-assisted execution under Michael's direction. A critical review remains useful, particularly for the difference between survival and walking success. **Please check the evidence, not trust summaries.** Claude drafted this guide; ChatGPT updated the navigation and review scope.
- **Scope:** review only. Phases 1-4 are complete; Phase 5 is in progress. Do not assume unfinished Phase 5 sweeps have results. Simulation only, with no hardware claims.

## Where the project stands

| Phase | What it did | State |
|---|---|---|
| 0 | Mathematics study (separate) | in progress; not under review |
| 1 | A nominal SAC walking baseline | complete |
| 2 | Actuator bandwidth model, and how frozen policies fail | complete |
| 3 | Training with motor bandwidth limits, including five-seed follow-up | complete |
| 4 | Held-out evaluation with matched budgets | complete; transfer verdicts inconclusive |
| 5 | Mixed actuator bandwidth and mechanical knee constraints | in progress; see frozen protocol and verification |

## Known limitations and weak spots (check these first)

1. **Few training seeds.** E3 extends the ideal, 3-200 Hz and 25%-ideal designs to five training seeds; the narrow and fixed-bandwidth settings have fewer. Training-seed variability remains important.
2. **Phase 3 cost bar not met consistently.** A3 asks for at least 95% survival and 1.0 m/s with ideal motors. The E3 follow-up shows no method passed on every seed: ideal 3/5, 3-30 Hz 1/3, 3-200 Hz 2/5, 3-200 Hz plus 25% ideal 3/5.
3. **One 3D seed walks at only 0.60 m/s**; one ideal-motor reference seed walks at about 0.8 m/s. The cause was not investigated, and survival alone hides it.
4. **Choices made after seeing results.** The 3-200 Hz and 25%-ideal variants are follow-ups. Acceptance criterion A2 was first written with the sign reversed and was corrected after the first four runs (PLAN.md, Amendment 1).
5. **Development vs held-out seeds.** Distinguish Phase 2 development sweeps, Phase 3 fresh-start-state validation and E3 follow-up, and Phase 4 held-out fault types and start states. See the respective frozen protocols.
6. **Phase 1 speed criterion** (at least 1 m/s) is met by two of the three seeds, not all.
7. **A preset CPU vs GPU check failed** in Phase 2: 3 of 7 cells near the breaking point missed the 5-point bar. The explanation offered is noise sensitivity.
8. **Phase 2 failure mechanisms are correlational**, from six policies.
9. **Transfer is inconclusive.** Phase 4 tests all three five-seed designs under new pure delay and single slow joint-group faults; the primary transfer hypotheses are inconclusive.
10. **Simplified actuator model:** Phases 2-4 primarily use first-order lag and pure delay; Phase 5 extends the model with hardware-inspired knee limits and unequal group bandwidth. No physical hardware validation or controlled PPO comparison.
11. **Some files exist only on Michael's PC** (intermediate checkpoints, one raw trajectory set). See NOT_IN_GIT.

## 1. Goal and scope

- [README.md](https://github.com/MichaelArrant/Project-Telos/blob/main/README.md), [docs/Project_Telos_Outline_Rev_0.3.pdf](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/Project_Telos_Outline_Rev_0.3.pdf), [docs/PROJECT_STATE.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/PROJECT_STATE.md) (older entries are a historical log).
- **Feedback wanted:** Is the research question answerable with this design? What is the real contribution compared with known work on actuator dynamics and dynamics randomization? Please cite sources you have checked.

## 2. Phase 1: walking baseline

| Look at | Files | What to look for |
|---|---|---|
| Report | [docs/phase1/report/Phase1_Report.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase1/report/Phase1_Report.md) ([PDF](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase1/report/Phase1_Report.pdf)) | sections 2, 12, 16, 17 |
| SAC implementation | [src/telos_sac/sac.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/sac.py), [src/telos_sac/distributions.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/distributions.py), [src/telos_sac/nets.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/nets.py), [src/telos_sac/replay.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/replay.py), [src/telos_sac/train.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/train.py), [src/telos_sac/envs.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/envs.py) | math or bookkeeping bugs: log-probabilities, targets, termination vs truncation, temperature |
| Tests against SB3 | [tests/test_sac_math.py](https://github.com/MichaelArrant/Project-Telos/blob/main/tests/test_sac_math.py), [tests/reference](https://github.com/MichaelArrant/Project-Telos/tree/main/tests/reference) | what these tests would miss |
| GPU environment | [experiments/mjx/telos_humanoid_mjx.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/mjx/telos_humanoid_mjx.py), [experiments/mjx/validate_mjx_env.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/mjx/validate_mjx_env.py) | differences from Gymnasium Humanoid-v5 |
| Frozen settings | [configs/phase1_frozen_baseline.json](https://github.com/MichaelArrant/Project-Telos/blob/main/configs/phase1_frozen_baseline.json) | the std cap and pre-tanh penalty added to close the gap to SB3 |
| Evaluation and plots | [experiments/stage2_eval.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/stage2_eval.py), [experiments/eval50.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/eval50.py), [experiments/gait_analysis.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/gait_analysis.py), [reports/phase1_report.py](https://github.com/MichaelArrant/Project-Telos/blob/main/reports/phase1_report.py), [reports/stage2_figures.py](https://github.com/MichaelArrant/Project-Telos/blob/main/reports/stage2_figures.py), [experiments/phase1_media.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase1_media.py) | how survival and speed are measured |
| Raw data and seeds | [docs/phase1/raw_data](https://github.com/MichaelArrant/Project-Telos/tree/main/docs/phase1/raw_data), [docs/VALIDATION_SEEDS.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/VALIDATION_SEEDS.md), [results/stage2](https://github.com/MichaelArrant/Project-Telos/tree/main/results/stage2), [runs](https://github.com/MichaelArrant/Project-Telos/tree/main/runs) | do the tables match the report? |

- **Feedback wanted:** methodology, bugs, whether "99% survival" and the comparison with SB3 (including the 13x speed figure, GPU vs CPU) are fair.

## 3. Phase 2: actuator model and degradation

| Look at | Files |
|---|---|
| Report | [docs/phase2/report/Phase2_Report.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase2/report/Phase2_Report.md) ([PDF](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase2/report/Phase2_Report.pdf)) |
| Plan and fixed protocol | [docs/phase2/PLAN_v2_approved.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase2/PLAN_v2_approved.md), [docs/phase2/STAGE2B_PROTOCOL.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase2/STAGE2B_PROTOCOL.md) |
| **Actuator model** | [experiments/phase2/actuator.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/actuator.py) |
| **Its verification** | [experiments/phase2/verify_actuator.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/verify_actuator.py), [experiments/phase2/timing_vs_fine_reference.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/timing_vs_fine_reference.py), [experiments/phase2/mjx_filter_unit.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/mjx_filter_unit.py), [results/phase2/verification](https://github.com/MichaelArrant/Project-Telos/tree/main/results/phase2/verification) |
| Evaluation | [experiments/phase2/sweep.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/sweep.py), [experiments/phase2/extensions.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/extensions.py) (delay, joint groups) |
| Analysis and plots | [experiments/phase2/analyze_sweep.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/analyze_sweep.py), [experiments/phase2/fall_analysis.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/fall_analysis.py), [experiments/phase2/plot_extensions.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/plot_extensions.py), [experiments/phase2/export_csv.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/export_csv.py), [experiments/phase2/phase2_media.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/phase2_media.py) |
| CPU vs GPU and noise | [experiments/phase2/compare_cpu_mjx.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/compare_cpu_mjx.py), [experiments/phase2/noise_floor.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/noise_floor.py), [experiments/phase2/noise_floor_replicas.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/noise_floor_replicas.py), [experiments/phase2/mjx_100seed_table.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/mjx_100seed_table.py) |
| Raw data | [docs/phase2/raw_data](https://github.com/MichaelArrant/Project-Telos/tree/main/docs/phase2/raw_data), [results/phase2](https://github.com/MichaelArrant/Project-Telos/tree/main/results/phase2) |

- **Feedback wanted:** Is the "interval mean" actuator physically and numerically right? Are f_c50, the intervals and the 100-seed escalation rule statistically sound? Is the explanation for the failed CPU vs GPU check convincing? Do the mechanism claims go beyond the evidence?

## 4. Phase 3: training under motor limits

| Look at | Files |
|---|---|
| Report | [docs/phase3/report/Phase3_Report.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase3/report/Phase3_Report.md) ([PDF](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase3/report/Phase3_Report.pdf)) |
| Plan, criteria, amendments | [docs/phase3/PLAN.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase3/PLAN.md) |
| Fresh-seed protocol (committed before the run) | [docs/phase3/VALIDATION_P3.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/phase3/VALIDATION_P3.md) |
| Training | [src/telos_sac/train.py](https://github.com/MichaelArrant/Project-Telos/blob/main/src/telos_sac/train.py), [experiments/mjx/telos_humanoid_mjx.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/mjx/telos_humanoid_mjx.py) (`fc`, `fc_range`, `fc_ideal_frac`), [experiments/run_phase3_fixed.sh](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/run_phase3_fixed.sh), [experiments/run_phase3_round2.sh](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/run_phase3_round2.sh), [experiments/run_phase3_round3.sh](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/run_phase3_round3.sh) |
| Evaluation | [experiments/phase2/sweep.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/sweep.py), [experiments/phase2/extensions.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/phase2/extensions.py) |
| Analysis and plots | [experiments/analyze_phase3.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/analyze_phase3.py), [experiments/analyze_validation_p3.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/analyze_validation_p3.py), [experiments/plot_phase3.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/plot_phase3.py), [experiments/export_phase3_csv.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/export_phase3_csv.py) |
| Raw data | [docs/phase3/raw_data](https://github.com/MichaelArrant/Project-Telos/tree/main/docs/phase3/raw_data), [results/phase3](https://github.com/MichaelArrant/Project-Telos/tree/main/results/phase3), [runs](https://github.com/MichaelArrant/Project-Telos/tree/main/runs) (folders starting `p3`) |

- **Feedback wanted:** Is comparing each seed against one reference seed (A2) enough? How should training-seed spread be handled? Is anything leaking from development into validation? Is the policy given what it needs? It is not told the bandwidth; check what the observation (for example the actuator force terms) reveals about the motor state. What explains the slow gaits and the loss with ideal motors? Do the report's sentences match its tables?

## 5. Follow-up, held-out validation and Phase 5

| Look at | Files |
|---|---|
| Phase 3 E1-E4 and E3 five-seed replication | [Follow-up](phase3/FOLLOWUP_2026-12-24.md), [frozen follow-up protocol](plans/2026-12-24_followup_protocol.md), [raw results](../results/followup/) |
| Phase 4 | [Report](phase4/report/Phase4_Report.md) / [PDF](phase4/report/Phase4_Report.pdf), [audit](phase4/PHASE4_AUDIT.md), [frozen held-out protocol](phase4/HELD_OUT_PROTOCOL.md), [evaluation data](../results/phase4/held_out/) |
| Phase 5 (in progress) | [Frozen protocol](phase5/PROTOCOL.md), [model and checks](../experiments/phase5/), [verification](../results/phase5/verification/) |
| Updated roadmap | [Rev. 0.5](Project_Telos_Outline_Rev_0.5.pdf) |

- **Feedback wanted:** distinguish survival-based and combined-success metrics; examine matched seed pairs, selection of evaluable policies, sensitivity to the speed bar, and whether transfer claims match the preset verdicts. For Phase 5, review the signed linkage and force-speed model, numerical time-step sensitivity and protocol without treating planned work as a result.

## 6. Across all phases

| Item | File |
|---|---|
| Append-only experiment log (every failure) | [docs/EXPERIMENT_LOG.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/EXPERIMENT_LOG.md) |
| Compute log and summary | [docs/COMPUTE_LOG.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/COMPUTE_LOG.md), [docs/COMPUTE_SUMMARY.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/COMPUTE_SUMMARY.md), [experiments/compute_summary.py](https://github.com/MichaelArrant/Project-Telos/blob/main/experiments/compute_summary.py) |
| What is not on GitHub | [docs/NOT_IN_GIT.md](https://github.com/MichaelArrant/Project-Telos/blob/main/docs/NOT_IN_GIT.md) |
| Software versions | [configs/environment_freeze](https://github.com/MichaelArrant/Project-Telos/tree/main/configs/environment_freeze), [requirements-lock.txt](https://github.com/MichaelArrant/Project-Telos/blob/main/requirements-lock.txt) |
| Lessons learned | Phase 1 report section 16, Phase 2 report section 12, Phase 3 report section 6 |

## What to send back

1. **Files read**, and anything you could not open.
2. **Bugs or errors**, with file and line, most serious first.
3. **Claims the evidence does not support**, quoted, with what would support them.
4. **Statistics and methodology** problems.
5. **Gaps** (missing baselines, controls, ablations).
6. **Phase 5 and final-review advice:** the three most important remaining checks, what to drop, and which pass/fail criteria must be fixed in advance. Advice only.
