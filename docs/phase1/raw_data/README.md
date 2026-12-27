# Phase 1 raw data: what exists, where it is, and how to open it

All raw data from Phase 1 stays where the code wrote it, so every path in the experiment log still works. This folder is the **index** to it, plus spreadsheet-friendly summary tables computed directly from those raw files. Rebuild the tables with:

```
.venv/Scripts/python.exe experiments/build_raw_data_index.py
```

## Summary tables in this folder (CSV, open in Excel)

| File | What it holds |
|---|---|
| `runs_index.csv` | One row per training run (29): experiment id, description, seed, number of parallel envs, steps, wall time, the two fixes' settings, number of checkpoints, whether the final checkpoint is in git, and the list of raw files |
| `late_window_survival.csv` | Per humanoid run: mean survival and speed in the late training window (1.5–3M, or 0.5–1M for 1M runs), and the final evaluation |
| `final_validation_e030.csv` | E030: the one-time validation on the 100 reserved seeds, CPU and MJX |
| `heldout_e015_e021.csv` | E015 / E021: the first held-out check (seeds 5000–5049), CPU and MJX |
| `bandwidth_e028.csv` | E028: survival and speed of 5 policies at 8 actuator cutoff frequencies |
| `file_inventory.csv` | Every file under `runs/`, `results/` and `data/`, with its size and whether it is in git or on this PC only |

## Where the raw data lives

| Location | Contents | In git? |
|---|---|---|
| `runs/<run>/config.json` | Every setting of the run, code version, seeds | yes |
| `runs/<run>/progress.csv` | Training log every chunk: losses, temperature α, entropy, Q values, gradient norms, saturation, throughput | yes |
| `runs/<run>/evals.csv` | In-training evaluations every 50k steps (MJX for JAX runs, CPU for SB3): survival, return, speed, reward parts, Q vs Monte Carlo | yes |
| `runs/<run>/evals_cpu.csv` | CPU evaluations of every checkpoint, made alongside training (E025, E029) | yes |
| `runs/<run>/run_summary.json` | Wall time, compile time, evaluation time, throughput | yes |
| `runs/sac_nominal_*/evals/step_*.json` | SB3 per-episode evaluation records | yes |
| `runs/failed_*` | Configs and logs of the 4 failed launches, kept as evidence | yes |
| `runs/logs/` | Console output of every job, chain logs, heartbeats, GPU/CPU monitor CSVs | yes |
| `results/sanity`, `results/mjx`, `results/sac_validation` | E001 sanity evals; MJX benchmarks and env validation; SAC unit-test, SB3-comparison and Pendulum results | yes |
| `results/stage2/` | Every CPU checkpoint evaluation (`cpu_eval_*.json`, per-episode records), per-run summaries, `eval50/` (E020), `heldout/` (E015, E021), `falls/` and `gait/` (E024, E026), `bandwidth/` (E028), `validation/` (E030) | yes |
| `runs/<run>/checkpoints/<final>` | **Final policy of every run**, so every reported policy can be re-run from GitHub alone (about 0.6 MB each; SB3 `final_model.zip` about 7 MB) | yes |
| `runs/<run>/checkpoints/` (all others) | Every 50k-step checkpoint of every run, about 1.6 GB in total | **this PC only** |
| `runs/<run>/final_state.pkl` | Full final training state: actor, critics, optimizer, temperature | Tracked for some runs; check the specific run folder |
| `data/e026/` | Per-step trajectories of the fall and gait analysis (116 MB) | **this PC only** |
| `runs/reference/` | Numpy export of the pretrained expert from the earlier MuJoCo-Experiments project (E009). Third-party model, not ours | **this PC only** |
| `runs/smoke*/` | Smoke tests | **this PC only**, not needed |

**This PC** means `C:\Users\Michael\Project-Telos\`. Saved report figures and summary values can be inspected using the tracked data. Some historical diagnostics or new intermediate-checkpoint measurements may require the local-only trajectories or checkpoints. See [the local-only inventory](../../NOT_IN_GIT.md) and [reproducibility index](../../REPRODUCIBILITY.md).

## Naming

- Run folders: `sac_jax_hum_<setup>_s<seed>`:
  - `base`: SB3 settings;
  - `lsmax0`: std cap;
  - `mreg`: pre-tanh penalty;
  - `env32`: 32 envs;
  - `burst256`: 256-update bursts;
  - `pilot_p1/p2`: pilots.
- `sac_nominal_*` are the SB3 runs. `actor_<env steps>.pkl` is a JAX actor at that many environment steps.
- **Seeds:**
  - 1000–1009: dev evaluation;
  - 2000–2049 and 5000–5049: diagnosis;
  - 100 reserved seeds: see `docs/VALIDATION_SEEDS.md`.
