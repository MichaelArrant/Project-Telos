# Phase 3 raw data index

**Phase 3 is still running.** Rounds 1 and 2 (10 training runs) are here; round 3 (3D) is training.

| What | Where |
|---|---|
| Excel-ready: survival and speed per policy and test bandwidth | [by_cell.csv](by_cell.csv) |
| Excel-ready: every bandwidth evaluation episode | [episodes.csv](episodes.csv) |
| Excel-ready: pure-delay and joint-group tests | [delay_and_groups.csv](delay_and_groups.csv) |
| Evaluation results (JSON) and the summary with intervals | [results/phase3/](../../../results/phase3/) |
| Training runs: config, evaluation curve, progress, timing, final policy | `runs/p3*` in [runs/](../../../runs/) |
| Training console logs | [runs/logs/](../../../runs/logs/) |

| Script | Does |
|---|---|
| `experiments/run_phase3_*.sh` | training queues |
| `experiments/phase2/sweep.py`, `extensions.py` | evaluation |
| `experiments/analyze_phase3.py` | thresholds, intervals, round-1 figure |
| `experiments/plot_phase3.py` | round-2 figure |
| `experiments/export_phase3_csv.py` | the CSV tables above |

**Not in git, kept on the PC** in `runs/p3*/`: intermediate actor checkpoints (about 38 MB per run). See [NOT_IN_GIT](../../NOT_IN_GIT.md).
