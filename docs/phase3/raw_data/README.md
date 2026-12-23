# Phase 3 raw data index

**Round 1** (one training seed each, finished 2026-12-23):

| What | Where |
|---|---|
| Excel-ready: survival and speed per policy and test bandwidth | [round1_by_cell.csv](round1_by_cell.csv) |
| Excel-ready: every evaluation episode | [round1_episodes.csv](round1_episodes.csv) |
| Evaluation results (JSON) and the summary with intervals | [results/phase3/](../../../results/phase3/) |
| Training runs: config, evaluation curve, progress, timing, final policy | [10 Hz](../../../runs/p3a_fc10_s0/), [6 Hz](../../../runs/p3a_fc6_s0/), [3 Hz](../../../runs/p3a_fc3_s0/), [random 3–30 Hz](../../../runs/p3b_rand3to30_s0/) |
| Training console log | [runs/logs/p3_train.log](../../../runs/logs/p3_train.log) |

**Not in git, kept on the PC** in `runs/p3*/`:
- the intermediate actor checkpoints (about 60 per run, about 38 MB per run);
- `final_state.pkl` (full learner state).

**Round 2** (in progress on 2026-12-23) is added when each run finishes.
