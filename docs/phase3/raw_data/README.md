# Phase 3 raw data index

All 13 training runs and the one-time validation are here.

| What | Where |
|---|---|
| Excel-ready: survival and speed per policy and test bandwidth | [by_cell.csv](by_cell.csv) |
| Excel-ready: every bandwidth evaluation episode | [episodes.csv](episodes.csv) |
| Excel-ready: pure-delay and joint-group tests | [delay_and_groups.csv](delay_and_groups.csv) |
| Excel-ready: fresh-seed validation, every episode and the summary | [validation_episodes.csv](validation_episodes.csv), [validation_summary.csv](validation_summary.csv) |
| Evaluation results (JSON) and the summary with intervals | [results/phase3/](../../../results/phase3/) |
| Training runs: config, evaluation curve, progress, timing, final policy | `runs/p3*` in [runs/](../../../runs/) |
| Training console logs | [runs/logs/](../../../runs/logs/) |

| Script | Does |
|---|---|
| `experiments/run_phase3_*.sh` | training queues |
| `experiments/phase2/sweep.py`, `extensions.py` | evaluation |
| `experiments/analyze_phase3.py` | thresholds, intervals, round-1 figure |
| `experiments/plot_phase3.py` | final figure |
| `experiments/analyze_validation_p3.py` | one-time validation |
| `experiments/export_phase3_csv.py` | the CSV tables above |

**Not in git, kept on the PC** in `runs/p3*/`: intermediate actor checkpoints (about 38 MB per run). See [NOT_IN_GIT](../../NOT_IN_GIT.md).
