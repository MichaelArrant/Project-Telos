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

### 2026-12-20 — Revised estimate for the "pre" row (SAC device benchmark)

The benchmark's wall time was never recorded. This estimate is rebuilt from its measured throughput and replaces the earlier "~5 min" guess. Each run was 6,000 steps: 1,000 random warm-up steps (well under 1 s at ~2,900 random steps/s) plus 5,000 training steps at the measured rate.

| config | device | training rate | 5,000 training steps |
|---|---|---|---|
| 256x256 / batch 256 | cpu | 60.6 steps/s | 82.5 s |
| 256x256 / batch 256 | cuda | 69.0 steps/s | 72.5 s |
| 512x512 / batch 512 | cpu | 27.4 steps/s | 182.5 s |
| 512x512 / batch 512 | cuda | 61.3 steps/s | 81.6 s |
| **sum** | | | **419 s (7.0 min)** |

Process startup (Python, torch and CUDA import and init, env creation) is about 5–10 s per run, roughly 20–40 s for four runs. **Revised estimate: ~7.5 min (range 7.3–7.7 min) for the four recorded runs.** That is a lower bound: if any configuration was run more than once (reruns aren't recorded), the true total is higher. Updated cumulative Telos compute (finished jobs): ~3.68 h.

| 2026-12-20 | E005 | sac_nominal_s1_3m, 3M steps (parallel with E004) | cuda | 3.0M | running, started 22:25:34 | | `runs/sac_nominal_s1_3m/run_summary.json` |

Note: from 22:25 on, E004 and E005 share the machine (combined ~132 steps/s, E004 ~19% slower than when it ran alone). Their wall times overlap, so don't add them to get machine time; the cumulative total will count overlapping wall time once.

| 2026-12-20 | E006 | MJX install (WSL, network-bound) | n/a | – | ~30 min | n/a | EXPERIMENT_LOG E006 |
| 2026-12-20 | E006 | MJX physics benchmarks + NaN diagnostics (5 sweeps) | cuda (WSL) | ~4.5M env steps | ~10 min | n/a | console output, `results/mjx/*.json` |
| 2026-12-20 | E007a | Brax PPO MJX smoke, attempt 1 (capped, no training eval logged) | cuda (WSL) | <1.3M | ~9.2 min (550 s cap) | n/a | EXPERIMENT_LOG E007 |
| 2026-12-20 | E007 | Brax PPO MJX smoke, 6.55M steps | cuda (WSL) | 6.55M | 322.5 s (incl. ~3.7 min compile) | n/a | `runs/smoke_mjx_ppo_5m/run_summary.json` (gitignored; numbers copied into EXPERIMENT_LOG) |
| 2026-12-21 | E008 | Brax PPO MJX humanoid, 52.4M steps, seed 0 | cuda (WSL) | 52.4M | 924.4 s (15.4 min) | n/a (11 evals inside) | EXPERIMENT_LOG E008 |
| 2026-12-21 | E009 | E008 rollouts (5 seeds) + GIF render | cuda (WSL) + cpu | 5k | ~5 min | n/a | EXPERIMENT_LOG E009 |
| 2026-12-21 | E009 | MJX env step-by-step validation vs Gymnasium | cuda (WSL) | 21 steps | ~3 min (compile) | n/a | `results/mjx/validate_env_rk4.json` |
| 2026-12-21 | E009 | MJX fixed-seed evals: zero + pretrained SAC | cuda (WSL) | ~10.4k | 440 s + 548 s (mostly compile) | n/a | `results/mjx/eval_mjx_*.json` |
| 2026-12-21 | R001 | Progress report PDF (figures + reportlab) | cpu | - | ~1 min | n/a | `reports/Telos_progress_report.pdf` |
| 2026-12-21 | E010 | JAX SAC unit tests (x3) + SB3 reference comparison (x3) | cpu (WSL + Windows) | - | ~8 min | n/a | `results/sac_validation/sb3_reference_comparison.json` |
| 2026-12-21 | E010 | JAX SAC Pendulum sanity: 3 seeds + 3 determinism repeats + smoke | cuda (WSL, shared with E004/E005) | 7 x 20k + 2k | ~5 min | n/a | `results/sac_validation/pendulum_sanity.json` |
| 2026-12-21 | E011 | Humanoid smoke (failed, NaN) + determinism A/B diagnostic + env timing benchmark | cuda (WSL, shared with E004/E005) | 16k + small | ~18 + 20 + 25 min (mostly compile) | n/a | EXPERIMENT_LOG E011 |
| 2026-12-21 | E004 (final) | SB3 SAC seed 0, 3M steps (parallel with E005) | cuda (net) + cpu (sim) | 3M | 13.41 h | 62.2 | `runs/sac_nominal_s0_3m/run_summary.json` |
| 2026-12-21 | E005 (final) | SB3 SAC seed 1, 3M steps (parallel with E004) | cuda (net) + cpu (sim) | 3M | 13.40 h | 62.2 | `runs/sac_nominal_s1_3m/run_summary.json` |
| 2026-12-21 | E012 | 3 failed Stage 2 launches (compile + OOM/donation errors) + 2 Pendulum checks | cuda (WSL) | ~0 | ~20 min | n/a | EXPERIMENT_LOG E012 |
| 2026-12-21 | E013 | JAX SAC humanoid seed 0, 3M steps, 256 envs (incl. 59 in-training evals) | cuda (WSL) | 1.71 | 1.71 h | 92-95% GPU, 4.8 GB | runs/sac_jax_hum_base_s0 |
| 2026-12-21 | E013 | CPU eval of last 10 checkpoints + 2 GIFs | cpu | 0 | ~6 min | n/a | results/stage2, results/videos |
| 2026-12-21 | E013 | JAX SAC humanoid seed 1, 3M steps, 256 envs (incl. 59 in-training evals) | cuda (WSL) | 1.59 | 1.59 h | ~93% GPU | runs/sac_jax_hum_base_s1 |
| 2026-12-21 | E015 | held-out CPU eval, 4 final checkpoints x 50 episodes | cpu | 0 | ~6 min | n/a | results/stage2/heldout |
| 2026-12-21 | E016 | stochastic vs deterministic CPU eval, 5 checkpoints x 2 modes x 10 eps | cpu | 0 | ~4 min | n/a | results/stage2/diag_stoch_vs_det.json |
| 2026-12-21 | E013 | JAX SAC humanoid seed 2, 3M steps, 256 envs (incl. 59 in-training evals) | cuda (WSL) | 1.59 | 1.59 h | ~93% GPU | runs/sac_jax_hum_base_s2 |
| 2026-12-21 | E015 | seed 2: CPU dev eval (10 ckpts) + held-out (50 eps) | cpu | 0 | ~5 min | n/a | results/stage2 |
| 2026-12-21/22 | E014 32-env A/B (sac_jax_hum_env32_s0, 1.5M) | RTX 2080 SUPER (WSL, MJX) | 1.38 h (compile 204 s, evals 1,279 s) | 302 env steps/s overall |
| 2026-12-22 | E020 eval-noise check: last 10 ckpts x 5 runs x 50 eps (seeds 2000-2049) | CPU (Windows) | ~31 min | n/a |
| 2026-12-22 | E017 JAX SAC on 1 CPU env (sac_jax_cpu1env_s0, 1M) | CPU sim + RTX 2080 SUPER (light) | 1.89 h | 147 env steps/s |
| 2026-12-22 | E019 exploration cap s0 (sac_jax_hum_lsmax0_s0, 3M, 256 envs) | RTX 2080 SUPER (WSL, MJX) | 1.68 h (compile 191 s, evals 2,546 s) | 497 env steps/s overall |
| 2026-12-22 | E019 exploration cap s1 (sac_jax_hum_lsmax0_s1, 3M, 256 envs) | RTX 2080 SUPER (WSL, MJX) | 1.59 h (compile 38 s, evals 2,500 s) | 526 env steps/s overall |
| 2026-12-22 | E021 MJX held-out (5 policies x 50 eps, seeds 5000-5049) | RTX 2080 SUPER (WSL, MJX) | 31 min | ~6.2 min per policy |
| 2026-12-22 | E024 gait + E024b saturation-vs-steps analysis (CPU) | CPU (Windows, MuJoCo) | 2.5 min | no GPU |
| 2026-12-22 | E026 fall + gait-quality analysis (7 policies x 50 dev seeds, 2 passes) | CPU (Windows, MuJoCo) | ~5 min | no GPU |
| 2026-12-22 | E022 std cap s2 (sac_jax_hum_lsmax0_s2, 3M, 256 envs) | RTX 2080 SUPER (WSL, MJX) | 1.58 h (evals 2,524 s) | 529 env steps/s overall |
| 2026-12-22 | E023 std cap + 32 envs s0 (sac_jax_hum_env32_lsmax0_s0, 3M) | RTX 2080 SUPER (WSL, MJX) | 2.70 h (compile 198 s, evals 2,607 s) | 308 env steps/s overall |
| 2026-12-22 | E025 cap + mean_reg 1e-3 s0 (sac_jax_hum_lsmax0_mreg_s0, 3M, 256 envs) | RTX 2080 SUPER (WSL, MJX) | 1.67 h (compile 193 s, evals 2,510 s) | 500 env steps/s overall |
| 2026-12-22 | E027 32 envs burst256 s0 (sac_jax_hum_env32_burst256_s0, 1.5M; relaunch after OOM fix) | RTX 2080 SUPER (WSL, MJX) | 1.24 h (+~0.1 h failed launch, compile 44 s, evals 1,230 s) | 339 env steps/s overall |
| 2026-12-22 | Pilot P2 exploration config (sac_jax_hum_pilot_p2_explore_s0, 1M) | RTX 2080 SUPER (WSL, MJX) | 0.66 h (compile 215 s, evals 867 s) | 427 env steps/s overall |
| 2026-12-22 | Pilot P1 obs-norm (sac_jax_hum_pilot_p1_obsnorm_s0, 1M) | RTX 2080 SUPER (WSL, MJX) | 0.68 h (compile 189 s, evals 957 s) | 416 env steps/s overall |
| 2026-12-22 | E028 actuator-bandwidth sweep (5 policies x 8 cutoffs x 20 seeds) | CPU, 4 workers | 41 s | – |
| 2026-12-22 | E029 frozen config s1 (sac_jax_hum_lsmax0_mreg_s1, 3M, async CPU evals) | RTX 2080 SUPER (WSL, MJX) + CPU watcher | 0.97 h (compile 38 s, GPU evals 281 s) | 860 env steps/s overall |
| 2026-12-22 | E029 frozen config s2 (sac_jax_hum_lsmax0_mreg_s2, 3M, async CPU evals) | RTX 2080 SUPER (WSL, MJX) + CPU watcher | 0.95 h (compile 36 s, GPU evals 271 s) | 882 env steps/s overall |
| 2026-12-22 | E030 final validation, 100 reserved seeds (5 policies, CPU + MJX) | CPU + RTX 2080 SUPER (WSL, MJX) | 0.61 h wall (MJX ~410 s per policy) | – |

Note (2026-12-22, documentation check): one row (E006 install) contained a Windows-1252 dash byte that GitHub showed as an invalid character; it was replaced by the same dash in UTF-8. No numbers changed.
| 2026-12-22 | E031 | Phase 2A actuator verification V1–V7 + figures; timing check vs 100x finer reference | CPU | – | 7 s + ~3 min | n/a | `results/phase2/verification/` |
| 2026-12-22 | E031 | Phase 2A MJX filter unit check + CPU vs MJX (7 cells × 50 seeds, reference policy) | RTX 2080 SUPER (WSL, MJX), one job at a time | 0.35M | 1662 s + 1125 s = 0.78 h | n/a | `runs/logs/p2a_mjx_*.log` |
| 2026-12-22 | E032 | Phase 2B sweep: 6 policies × 13 cutoffs × 50 seeds, then 35 cells × 50 seeds | CPU, 4 workers | ~4.4M | 346 s + 206 s | n/a | `results/phase2/sweep/*.json` wall_s |
| 2026-12-22 | E033 | Phase 2C traced re-runs of 3,300 episodes + analysis; media | CPU, 4 workers | ~2.6M | 376 s + ~1 min | n/a | `results/phase2/falls/fall_analysis.json` wall_s |
| 2026-12-23 | E034 | CPU vs MJX 100-seed follow-up (3 cells × 50 seeds) | RTX 2080 SUPER (WSL, MJX) | ~0.1M | ~16 min | n/a | `runs/logs/p2a_mjx_extra.log` |
| 2026-12-23 | E034 | Noise floor (600 episodes) + 10 Hz replicas (600 episodes) | CPU, 4 workers | ~0.8M | ~4 min | n/a | `results/phase2/verification/noise_floor*.json` |
| 2026-12-23 | E035 | Delay + joint-group sweeps (4,800 episodes) | CPU, 4 workers | ~3M | 485 s | n/a | `results/phase2/extensions/extensions.json` |
| 2026-12-23 | E036 | Due-diligence checks (warm start, saturation thresholds, seed halves, reset) | CPU, 3 workers | ~0.6M | ~4 min | n/a | `results/phase2/edge_cases/edge_cases.json` |
| 2026-12-23 | E037 | Phase 3 round 1: 4 training runs × 3.008M steps | RTX 2080 SUPER (WSL, MJX) | 12.0M | 24,460 s = 6.8 h | n/a | `runs/p3*/run_summary.json` |
| 2026-12-23 | E037 | Phase 3 evaluation sweeps + baseline on seeds 4000–4099 | CPU, 3–4 workers | ~5M | ~12 min | n/a | `results/phase3/` |

**Backfill, 2026-12-23** (jobs that had no row; the per-job table generated from recorded timings is `docs/COMPUTE_SUMMARY.md` and `docs/compute_runs.csv`):

| date | id | job | device | env steps | wall time | eval share | source |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | E034 | MJX filter unit check, re-run after the randomization change | cuda (WSL) | small | ~8–10 min (mostly compile) | n/a | file timestamp, `mjx_filter_unit.json` |
| 2026-12-23 | E037 | Phase 3 randomized-env smoke test | cuda (WSL) | ~4k | 328 s | n/a | `results/phase3/smoke_env.json` |
| 2026-12-23 | E037 | MJX ideal-motor check of the 6 Hz policy (50 episodes) | cuda (WSL) | ~8k | 407 s | n/a | `runs/logs/p3_round2.log` |
| 2026-12-23 | E038 | Phase 3 round 2: 6 training runs, launched 11:24 | RTX 2080 SUPER (WSL, MJX) | 18M planned | running (~10 h expected) | | `runs/p3*/run_summary.json` |
| 2026-12-23 | E039 | Round-1 delay + joint-group tests (5,600 episodes), alongside round-2 training | CPU, 6 workers | ~4M | 294 s | n/a | `results/phase3/extensions/` |
| 2026-12-23 | E038 | Phase 3 round 2: 6 training runs × 3.008M steps, 11:30–20:48 | RTX 2080 SUPER (WSL, MJX) | 18.0M | ~9.3 h | n/a | `runs/p3*/run_summary.json` |
| 2026-12-23 | E038 | Round-2 CPU evaluation sweeps | CPU, 3–6 workers | ~3M | ~10 min | n/a | `results/phase3/sweep/` |
| 2026-12-23 | E040 | Round-2 delay + joint-group tests (4,800 episodes), alongside round-3 training | CPU, 6 workers | ~4M | 342 s | n/a | `results/phase3/extensions/` |
| 2026-12-24 | E041 | Phase 3 round 3: 3 training runs × 3.008M steps, 22:14–02:57 | RTX 2080 SUPER (WSL, MJX) | 9.0M | 4.7 h | n/a | `runs/p3d*/run_summary.json` |
| 2026-12-24 | E042 | Fresh-seed validation, 15,600 episodes (plus round-3 sweeps, a few minutes) | CPU, 8 workers | ~13M | 1,023 s | n/a | `results/phase3/validation/` |
| 2026-12-24 | E1 | Follow-up statistics and performance map from saved episodes | CPU | 0 | under 1 min | n/a | `results/followup/e1/` |
| 2026-12-24 | E2 | Motor-sensor counterfactual, 14,400 episodes (plus one aborted attempt, a few minutes) | CPU, 8 workers | ~14M | 924 s | n/a | `results/followup/e2/` |
| 2026-12-24 | E4 | Saturation before instability, 2,500 episodes | CPU, 8 workers | ~2M | 166 s | n/a | `results/followup/e4/` |
| 2026-12-24/25 | E3 | 6 training runs × 3.008M steps, one at a time, 22:03–07:14 | RTX 2080 SUPER (WSL, MJX) | 18.0M | ~9.2 h | n/a | `runs/p3e*/run_summary.json` |
| 2026-12-25 | E3 | One-time evaluation, 39,600 episodes | CPU, 8 workers | ~33M | 2,518 s | n/a | `results/followup/e3/` |
| 2026-12-27 | E043 | Phase 5 model checks and V9 diagnosis (900 episodes, 600 of them at 0.3 ms); 400 E3 episodes repeated to compare machines | Cloud CPU, 4 workers | up to 1.3M | about 10 min | n/a | `results/phase5/verification/` |
| 2026-12-27 | E044 | Phase 4 held-out test, 18,000 episodes | Cloud CPU, 4 workers | up to 18M | 1,690 s | n/a | `results/phase4/held_out/` |
| 2026-12-27 | E045 | Phase 5 time-step check, 20,800 episodes, half at 0.3 ms physics | Cloud CPU, 4 workers | up to 20.8M | 8788 s | n/a | `results/phase5/timestep_check/` |
| 2026-12-27 | E046 | Phase 5A bandwidth sweep, 54,750 episodes | Cloud CPU, 4 workers | up to 54.8M | 5896 s | n/a | `results/phase5/5a/` |
| 2026-12-27 | E047 | Phase 5B knee sweep, 60,000 episodes (3,000 of them invalid, see E047) | Cloud CPU, 4 workers | up to 60M | 8462 s | n/a | `results/phase5/5b/` |
| 2026-12-28 | E047b | Repeat of the four invalid 5B conditions, 3,000 episodes | Cloud CPU, 4 workers | up to 3M | 490 s | n/a | `results/phase5/5b/*_v2.json` |
| 2026-12-28 | E048 | Phase 5C one-time final test, 18,600 episodes | Cloud CPU, 4 workers | up to 18.6M | 2171 s + about 1 min | n/a | `results/phase5/5c/` |
