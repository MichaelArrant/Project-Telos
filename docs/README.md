# Telos documentation center

[Project home](../README.md) | [Research phases](RESEARCH_PHASES.md) | [Visual gallery](VISUALS.md) | [Reproducibility](REPRODUCIBILITY.md)

## Start here

[Project-wide technical report (PDF)](phase5/report/Telos_Technical_Report.pdf) / [Markdown](phase5/report/Telos_Technical_Report.md)

Use the phase overviews for the research progression, the study guides to learn the concepts, and the reports for full methods and results. Phase 0 is an ongoing study track rather than an experiment.

| Phase | Overview | Technical report | Study guide |
|---|---|---|---|
| 0 - Mathematics | [Overview](phase0/README.md) | - | [SAC mathematics (PDF)](phase0/Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf) |
| 1 - Nominal locomotion | [Overview](phase1/README.md) | [PDF](phase1/report/Phase1_Report.pdf) / [Markdown](phase1/report/Phase1_Report.md) | [97-slide guide](phase1/study_guide/Telos_Phase1_Study_Guide.pdf) |
| 2 - Actuator dynamics | [Overview](phase2/README.md) | [PDF](phase2/report/Phase2_Report.pdf) / [Markdown](phase2/report/Phase2_Report.md) | [Study guide](phase2/study_guide/Telos_Phase2_Study_Guide.pdf) |
| 3 - Robust learning | [Overview](phase3/README.md) | [PDF](phase3/report/Phase3_Report.pdf) / [Markdown](phase3/report/Phase3_Report.md) / [Follow-up E1-E4](phase3/FOLLOWUP_2026-12-24.md) | [Study guide](phase3/study_guide/Telos_Phase3_Study_Guide.pdf) |
| 4 - Held-out validation | [Overview](phase4/README.md) | [PDF](phase4/report/Phase4_Report.pdf) / [Markdown](phase4/report/Phase4_Report.md) | [26-slide guide](phase4/study_guide/Telos_Phase4_Study_Guide.pdf) |
| 5 - Mixed actuator dynamics | [Overview](phase5/README.md) | [PDF](phase5/report/Phase5_Report.pdf) / [Markdown](phase5/report/Phase5_Report.md) | [47-slide guide](phase5/study_guide/Telos_Phase5_Study_Guide.pdf) |

### Learning sequence

Start with Phase 0 for SAC mathematics and notation, then Phase 1 for the robot, observations, actions and training implementation. Phases 2-4 explain physical limits, robust training and held-out validation. Refer to [Phase 0 study progress](phase0/STUDY_PROGRESS.md) for the learning checkpoint and work still to complete. Phase 5 covers unequal joint bandwidths, knee mechanics, model verification and held-out tests.

## Research roadmap

- [Current project outline Rev. 0.5 (PDF)](Project_Telos_Outline_Rev_0.5.pdf): approved scope, final Phase 5, revision history.
- [Earlier project outline Rev. 0.3 (PDF)](Project_Telos_Outline_Rev_0.3.pdf): preserved historical outline (page headers use an earlier revision).
- [Project state and working rules](PROJECT_STATE.md): dated research status and decision history.
- [Literature and analysis notes](notes/) | [Implementation plans](plans/)

## Evidence and records

| Resource | Description |
|---|---|
| [Experiment log](EXPERIMENT_LOG.md) | Append-only experiment history, commands, outcomes and failures |
| [Compute log](COMPUTE_LOG.md) / [recorded-job summary through Phase 3](COMPUTE_SUMMARY.md) / [CSV](compute_runs.csv) | Training and evaluation compute ledger |
| [Validation seeds](VALIDATION_SEEDS.md) | Reserved start states and evaluation rules |
| [Reproducibility](REPRODUCIBILITY.md) | Code, software versions, checkpoints, data and rerun instructions |
| [What is not in Git](NOT_IN_GIT.md) | Local-only artifacts and limits to full reproduction |
| [Reviewer guide](REVIEW_GUIDE_FOR_CHATGPT.md) | Evidence map and questions for critical technical review |
| [Original Phase 1 figure directory](figures/) | Historical figure paths, retained for script compatibility |
| [Visual gallery](VISUALS.md) | Curated figures and recorded episodes |

No experiment files have been moved. Phases 1–5 are complete as approved evaluation investigations. Phase 0 remains an ongoing study track; no additional retraining is approved. Completion of an experiment does not mean its hypotheses were supported.
