# Report figures, organized by phase

Every picture used in a report is saved here under its phase folder, so each report can be rebuilt and every figure traced to its source. Add new phases as `phase2/`, `phase3/`, and so on.

## phase1/ (baselines: SB3 SAC on CPU, MJX env, JAX SAC)

| File | What it shows | Source |
|---|---|---|
| `seed_runs_256_humanoids.png` (+ `.svg`) | Stage 2: 3 JAX SAC runs (seeds 0, 1, 2), one policy each shared by 256 humanoids, run one after another. Timeless version for the final report | The diagram posted in the project chat 2026-12-21 (its SVG source), with status labels and times removed and neutral per-seed colours at Michael's request; rendered to PNG with headless Edge at 2x |
| `parallel_two_kinds.png` | The two kinds of "parallel": A = one learner with many bodies, B = many independent runs | `reports/make_report.py` (fig_parallel) |
| `phases.png`, `sac_curves.png`, `cross_sim.png`, `mjx_scaling.png`, `throughput.png`, `time_to_quality.png`, `reward_components.png`, `gait_strip.png` | Figures from the 2026-12-21 progress report | `reports/make_report.py` |
| `stage2_curves_vs_steps.png`, `stage2_return_vs_wallclock.png`, `stage2_late_checkpoints.png` | Stage 2: JAX SAC vs SB3 learning curves, wall-clock, Phase 1 status of the late checkpoints | `reports/stage2_figures.py` |

Videos stay in `results/videos/` (large files, not duplicated here): `E013_jax_sac_s0_2.96M_seed1000.gif`, `E004_sb3_sac_s0_3M_seed1000.gif`, `E008_brax_ppo_50m_seed1000.gif`.

Copies here are snapshots. Re-run the source scripts and copy again when the underlying runs change; the Stage 2 plots will be refreshed when seeds 1 and 2 finish.

**Rule (Michael, 2026-12-21):** when a picture from the chat is to be saved, save *that exact picture* (its source or the image itself), never a redrawn version. Diagrams keep the dark chat look.
