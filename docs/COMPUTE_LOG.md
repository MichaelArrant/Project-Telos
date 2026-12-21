# Compute log

Append-only ledger of compute time for every Telos job (one row per job, oldest first). Hardware: i7-9700K, RTX 2080 SUPER 8 GB, 32 GB RAM, Windows 10. Wall time is measured end to end; "eval" is checkpointing plus fixed-seed evaluation inside a training run. Training runs from E004 on write the exact figures to `runs/<run>/run_summary.json`. Earlier figures come from logs as noted.

| date | id | job | device | env steps | wall time | eval share | source |
|---|---|---|---|---|---|---|---|
| 2026-12-19 | pre | SAC device benchmark, 4 runs x 6k steps | cpu / cuda | 24k | not recorded (~5 min est. from 27–69 steps/s) | n/a | PROJECT_STATE benchmark table |
| 2026-12-20 | E001 | sanity evals: zero, random, pretrained ref x2 (10 seeds each) | cpu | ~21k | 15.5 s (0.3 + 0.2 + 7.5 + 7.5) | n/a | `results/sanity/*.json` wall_time_s |
| 2026-12-20 | E002 | training smoke test, 3k steps | cuda | 3k | ~26 s | not split | console log |
| 2026-12-20 | E003 | sac_nominal_s0, 1M steps | cuda | 1.0M | 3.53 h (12,725 s) | not split (≤ ~3 min: 20 evals x ~7.5 s + saves) | console log, `evals.csv` |
| 2026-12-20 | E004a | training smoke test 2 (compute-summary check), 2k steps | cuda | 2k | 20 s | ~0 | `run_summary.json` (gitignored smoke run) |
| 2026-12-20 | E004 | sac_nominal_s0_3m, 3M steps | cuda | 3.0M | running, started 21:51:58 | | `runs/sac_nominal_s0_3m/run_summary.json` |

**Cumulative Telos compute (finished jobs):** ~3.55 h of training plus ~1 min of evaluations.
