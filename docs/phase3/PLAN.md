# Phase 3 plan: robust learning under actuator bandwidth

Decision D013 (2026-12-23), made by the thread under Michael's standing instruction to keep work running. It stays within the research question in `docs/PROJECT_STATE.md` and the outline's objectives O3 and O4. Stage 2D (training under a filter) was moved here by D012.

## Question and hypotheses

- **Question (unchanged):** how do non-ideal actuator dynamics affect the stability of RL-trained humanoid locomotion, and can training under those constraints improve robustness without a large nominal cost?
- **H2 (outline):** exposure to constrained dynamics during training improves robustness. The effect may depend on how severe the training distribution is.
- **H3 (outline):** robustness may cost nominal performance. That cost must be measured, not assumed to be zero.

## Starting point (Phase 2 results)

- The nominally trained reference (ours s0) has f_c50 = 10.4 Hz (CI 9.8–11.1, dev seeds 3000–3099). Nominal survival is 100%.
- Failure is mid-walk, and is preceded by command saturation.
- Between training seeds, f_c50 varies from 9.1 to 14.9 Hz, so single-seed comparisons are weak.

## Stages

**3A. Fixed-bandwidth training (Stage 2D).** The frozen Phase 1 configuration (`configs/phase1_frozen_baseline.json`), with the filter inside the training env (`--fc`), at 10, 6 and 3 Hz, one training seed each. Each run is 3M steps, about 1 GPU-hour. Only one GPU job runs at a time.

**3B. Randomized bandwidth (dynamics randomization).** Per episode, fc is drawn log-uniformly from 3–30 Hz, so the policy sees the whole band. It is one training seed first, and two more if the first is informative. This is the outline's stated first robustness method.

**3C. Evaluation.** Every Phase 3 policy goes through the same CPU sweep as Phase 2: 13 cutoffs, dev seeds 4000–4049 (new in Phase 3), with the predeclared 100-seed escalation rule from `docs/phase2/STAGE2B_PROTOCOL.md`. The comparison is against ours s0 on the same protocol, with the same seeds in both.

## Acceptance criteria (set before any Phase 3 training)

- **A1 (learnable):** at its training bandwidth, the policy's survival on dev seeds 4000–4049 is at least 80%. If not, the result is reported as a failure to learn at that bandwidth. It does not establish infeasibility (D012 condition 9).
- **A2 (H2, robustness):** the policy's f_c50 exceeds ours s0's f_c50 (10.4 Hz) by more than the two 95% intervals together, on the cutoffs it did not train on (for 3A, 5 Hz and below).
- **A3 (H3, cost):** nominal (∞) survival stays at or above 95%, and nominal survivor speed stays at or above 1.0 m/s. A breach is reported as a trade-off, not hidden.
- **A4 (reporting):** training-seed spread is reported. Per-cell evaluation intervals and training-seed spread are kept separate, as in Phase 2.

Nothing here is a claim unless it meets A2 with at least two training seeds. A single seed is a pilot.

## Monitoring

Saturation and tracking error (the Phase 2 precursors) are measured on saved checkpoints by the CPU sweep (`sweep.py` records both per episode). The training loop's evaluation CSV records return, survival and length under the training bandwidth.

## Compute and safety

- Each run is about 1 GPU-hour (3M steps, 256 MJX environments). No run exceeds 24 hours, so none needs prior approval.
- Each run gets a `run_summary.json` and a COMPUTE_LOG row.
- Failed runs are kept in `runs/` and reported in full.

## Deliverables

- Plan and criteria: this file.
- Code: `src/telos_sac/train.py` (`--fc`), `src/telos_sac/envs.py`, `experiments/mjx/telos_humanoid_mjx.py` (`fc=`), and the randomization option added in 3B.
- Raw data: `runs/p3_*`, `results/phase3/`, raw-data index in `docs/phase3/raw_data/README.md`.
- Report: `docs/phase3/report/Phase3_Report.md` and PDF.

## Amendment 1 (2026-12-23, after the first four runs; written before 3C-wide was launched)

**Seen:** all four policies trained under a filter lose most or all survival with ideal motors (A3 fails). They fit the lag they were trained with.

**Added run, 3C-wide:** bandwidth drawn log-uniformly from 3–200 Hz per episode, so near-ideal motors are part of training (at 200 Hz the filter passes 98% of a step within one physics step). Same configuration and acceptance criteria, training seeds 0, 1 and 2. This is a follow-up chosen after seeing results, and is reported as one.

**Seed replicates (A2 needs at least two):** 3B (3–30 Hz) seeds 1 and 2, and 3A at 6 Hz seed 1.

**Correction to A2 (same amendment).** A2 was worded backwards: "f_c50 exceeds ours s0's". A *lower* f_c50 means the policy survives slower motors, so the criterion is that the slow-side f_c50 is *below* ours s0's by more than the two intervals together. Because filter-trained policies also fail with fast motors, both edges of the working band are now reported.

## Amendment 2 (2026-12-23 22:15, after round 2; written before 3D was launched)

**Seen:** 3C-wide meets A2 with all three seeds, but ideal-motor survival is 98%, 86% and 93%, so A3 (at least 95%) passes for only one seed.

**Added run, 3D:** the 3C configuration, with 25% of episodes given ideal motors. Seeds 0, 1 and 2; same criteria. It is a follow-up chosen after seeing results.
