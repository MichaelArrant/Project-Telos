# Phase 2 raw data index

Everything below is in git. Phase 2 produced no checkpoints, because no training was run. Every episode is deterministic and can be re-run exactly with the scripts in `experiments/phase2/`.

| File | What it is | Produced by |
|---|---|---|
| `results/phase2/verification/verification_cpu.json` | Tests V1–V7 of the actuator model, with per-cutoff numbers (step, frequency, nominal identity, reward, native filterexact, delay, torque) | `verify_actuator.py` |
| `results/phase2/verification/timing_vs_fine_reference.json` | Interval-mean vs end/start-value timing against a 100x finer reference | `timing_vs_fine_reference.py` |
| `results/phase2/verification/mjx_filter_unit.json` | MJX filter state vs closed form | `mjx_filter_unit.py` (WSL) |
| `results/phase2/verification/cpu_ours_s0_check.json`, `mjx/ours_s0_fc_*.json`, `cpu_vs_mjx.json` | CPU vs MJX, reference policy, seeds 3000–3049, per episode | `sweep.py`, `evaluate_mjx.py --fc`, `compare_cpu_mjx.py` |
| `results/phase2/sweep/sweep_50.json` | 2B: 6 policies × 13 cutoffs × seeds 3000–3049. Per-episode metrics: survival, fall time, speed, distance, return, tracking error (overall, per group, last 1 s), command and activation saturation, cost of transport, command power above fc and above 5 Hz, jerk, foot contact, torso height | `sweep.py` |
| `results/phase2/sweep/rule_cells.json` | The 35 cells selected for 100 seeds by the predeclared rule | `analyze_sweep.py --rule` |
| `results/phase2/sweep/sweep_extra.json` | Seeds 3050–3099 in those cells | `sweep.py --cells` |
| `results/phase2/sweep/summary.json` | Per-cell survival with Wilson intervals, f_c50/f_c90 with bootstrap intervals, training-seed spread | `analyze_sweep.py` |
| `results/phase2/falls/fall_analysis.json` | 2C: fall times, fallers vs survivors per cell, fall-aligned curves, across-policy correlations | `fall_analysis.py` |
| `docs/phase2/media_manifest.json` | Seeds and outcomes of every video and still | `phase2_media.py` |
| `docs/phase2/raw_data/*.csv` | Excel-ready tables (below) | `export_csv.py` |
| `results/phase2/verification/mjx/*_extra.json`, `noise_floor.json`, `noise_floor_replicas_10hz.json` | E034: 100-seed MJX cells and the CPU noise floor | `run_p2a_mjx_extra.sh`, `noise_floor.py`, `noise_floor_replicas.py` |
| `results/phase2/extensions/extensions.json` | E035: delay and joint-group sweeps, per episode | `extensions.py`, `plot_extensions.py` |
| `results/phase2/edge_cases/edge_cases.json` | E036: due-diligence checks | `edge_cases.py` |

**CSV tables:**
- `degradation_by_cell.csv`: one row per policy × cutoff.
- `thresholds.csv`: f_c50 and f_c90 per policy.
- `episodes_all.csv`: every episode of the sweep.
- `fallers_vs_survivors.csv`: the 2C comparison per cell.
- `cpu_vs_mjx.csv`: the CPU vs MJX comparison.
