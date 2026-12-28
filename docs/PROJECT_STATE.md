# Project state

Short running log of where Telos stands. Newest first.

## Standing working rules (from Michael)

- **Search before rabbit holes (2026-12-21):** when stuck or debugging something unexpected, first search the web and literature to see whether others have hit and solved it. Record what was found, with links, in `docs/notes/`.
- **Pictures:** save the exact picture when asked (never a redrawn one); report pictures go in `docs/figures/phaseN/`. See `docs/figures/README.md`.
- **Logs:** dated, append-only experiment log; failure analysis for every failure or odd result; log compute time for everything.
- **HOLD (Michael, 2026-12-22 13:26 CT):** no new experiments after E027 until Michael has aligned with his other advisor. Analysis and reporting of finished runs is fine.
- **Long runs (2026-12-22, replaces the "25 GPU-hour cap"):** no GPU-hour budget. Ask Michael before launching a very long run (many hours, e.g. ~24 h).
- **Validation seeds (D008, 2026-12-22):** 5000-5049 are now development seeds (already looked at). Final validation uses the untouched set in `docs/VALIDATION_SEEDS.md`, only after Michael reviews the frozen baseline.
- **Scope (Michael, 2026-12-22):** stay in Phase 1. Fixing parallel SAC is only a means to a reliable baseline; no FastSAC modifications until the three D007/E025 runs are compared; no Phase 2 until Michael reviews the baseline. Report failed experiments too; preserve checkpoints, raw data, configs and plots.
- **Scope:** SAC is primary (PPO secondary). Fix and verify the setup before tuning; no FastSAC (Stage 3) without Michael's review.

## 2026-12-28: Phase 5 evaluation reviewed and complete

- All 5A–5C evaluation stages are complete; the original 15 frozen policies were reused, with no new training. H1 supported; H2 at 10 Hz, H3 and H4 at the primary walking threshold inconclusive. H2 at 6 Hz supported as a secondary result.
- Independent audit recomputed all 495 sweep summary rows from saved episodes, including explicit exclusion of four invalidated 5B conditions. The original V9 time-step check failed; the amended targeted check passed. V11 documents the corrected contact-force issue.
- The prespecified retraining trigger is met for unequal joint groups, not combined systems. No retraining is authorized by this publication. See [Phase 5 overview](phase5/README.md) and [report](phase5/report/Phase5_Report.md).

## 2026-12-22 (06:00): overnight setup checks done (D005); Stage 2 report final, awaiting Michael

- E014 (32 envs): survival halfway to SB3 (one seed). E017 (our SAC on 1 CPU env): matches SB3, so no code bug.
- E019 (std cap <= 1): +11-14 points of late survival on 2 seeds; no speed gain.
- E020: the gap is real, not eval noise (78% vs ~95% late survival on 50 fresh seeds).
- E021: held-out results agree on MJX and CPU; SB3 policies walk as well on MJX.
- Unexplained: the JAX policies' slower gait (1.0-1.1 vs 1.3-1.5 m/s).
- Proposed (needs Michael): adopt the std cap; run the cap on seed 2 plus cap+32 envs (~4.5 GPU-h). GPU-hours used ~16 (cap cancelled, D006). D007 follow-up E022/E023 running since 07:20.
- Report: `reports/Telos_stage2_report.pdf`. Figures: `docs/figures/phase1/`.

## 2026-12-21 (late): Stage 2 done; investigating the gap to SB3

- JAX SAC on MJX (256 envs, SB3 settings): all 3 seeds walk, at ~1.6-1.7 h per 3M steps vs 13.4 h for SB3. Late checkpoints passing Phase 1: 2, 5 and 4 of 10 (SB3: 8 and 9). Held-out final survival: 36/98/90% (SB3: 96/100%). See E013-E016.
- Running overnight: E014 (32 envs) and an automatic follow-up per D004. Literature check: `docs/notes/2026-12-21_literature_parallel_sac.md`.
- Report draft: `reports/make_stage2_report.py` -> `reports/Telos_stage2_report.pdf`.

## 2026-12-21 (00:40): MJX decision, GPU training works

- Decision D001 (Michael): move training to MuJoCo MJX (GPU-batched) in WSL2 Ubuntu-22.04 (`~/telos-mjx`: jax 0.6.2 CUDA 12, mujoco/mjx 3.17.0, brax 0.14.1).
- Stock Humanoid-v5 model on MJX: 18.4k env steps/s at 8,192 copies (needs solver iterations 4; 1 iteration NaNs, see E006).
- Brax PPO on MJX humanoid: ~54k env steps/s; 52M steps in 15.4 min reached return 9,714, length 930, ~4.4 m/s (Brax model and metric; unverified, see E008).
- SB3 SAC E004 (seed 0) and E005 (seed 1), 3M steps, still running: CPU reference, ETA around 11:00-12:00.
- Next: build the real MJX baseline on the stock Humanoid-v5 model with our evaluation protocol; render policies; confirm the acceptance bar.

## 2026-12-20 (evening): baseline seed 0 done, below bar

- `sac_nominal_s0` finished: 1M steps in 3.53 h. Final eval: 90% survival, return 5132, 0.63 m/s (900k checkpoint: 100%, 0.61 m/s). It stands and shuffles, it doesn't walk; the gap is all forward reward. Failure analysis is in `docs/EXPERIMENT_LOG.md` (E003 results).
- Proposed bar (100% survival, >= 1 m/s) not met. Next step awaiting Michael: longer run (3M, ~10.5 h) or more seeds at 1M.

## 2026-12-20: eval script done, nominal baseline training

**Phase status**
- Phase 1: fixed-seed evaluation script done and verified deterministic (`experiments/evaluate.py`, seeds 1000-1009). Nominal SAC baseline `sac_nominal_s0` (seed 0, 1M steps, GPU) started 16:53, ~80 steps/s, expected to finish around 20:30-21:00.
- Phase 2: not started.

**Reference numbers** (10 eval seeds): zero commands 0% survival / return 197; random 0% / 91; pretrained SAC reference 100% / 8122, 2.86 m/s.

**Proposed baseline acceptance** (Gate 1, needs Michael's OK): 100% survival on the 10 eval seeds and mean forward speed >= 1 m/s.

Details, commands and results: `docs/EXPERIMENT_LOG.md` (append-only).

## 2026-12-19: environment ready, Phase 0/1 starting

**Phase status**
- Phase 0 (SAC math / study): in progress, parallel to Phase 1.
- Phase 1 (nominal baseline): environment verified; no Telos training run yet.
- Phase 2 (actuator dynamics): not started. Do not add actuator limits until a competent nominal walking policy is trained and validated.

**Environment** (`.venv` in this repo, Python 3.11.2, Windows 10)
- torch 2.16.0+cu132 (CUDA OK on RTX 2080 SUPER 8 GB, sm_75), mujoco 4.2.0, gymnasium 1.4.0, stable-baselines3 2.9.2, numpy 2.4.6. Full list: `requirements-lock.txt`.
- Install CUDA torch with `pip install torch --index-url https://download.pytorch.org/whl/cu132`.
- Norton intercepts HTTPS: a fresh venv's bundled pip 22 fails with CERTIFICATE_VERIFY_FAILED. Upgrade pip first (pip >= 24.2 uses the Windows cert store), e.g. via another venv's pip: `python -m pip --python <new-venv-python> install -U pip`.
- Older experiments stay in `C:\Users\Michael\MuJoCo-Experiments` (separate CPU-only venv, Ant/PPO work, `humanoid-v5-sac-expert.zip`). Read only from Telos; never write there.

**Humanoid-v5**: obs (348,), action Box(-0.4, 0.4, (17,)), ~2,900 random env steps/sec on CPU.

**SAC device benchmark** (`experiments/bench_sac_device.py`, seed 0, 1k learning_starts, i7-9700K 8 threads)

| net / batch | CPU steps/s | GPU steps/s | GPU speedup |
|---|---|---|---|
| 256x256 / 256 (SB3 default) | 60.6 | 69.0 | 1.14x |
| 512x512 / 512 | 27.4 | 61.3 | 2.2x |

Takeaway: with SB3 defaults the GPU is only slightly faster (one gradient step per env step, so per-step overhead dominates). Its advantage grows with network/batch size. Use `device="cuda"` for training; ~1M steps at default settings is roughly 4 h.

**Tools**
- `experiments/watch_policy.py`: live viewer with the camera tracking the torso. `--model PATH --algo sac|ppo` or `--random`.
- `experiments/bench_sac_device.py`: CPU vs GPU SAC throughput.

**Next**: fixed-seed evaluation script, then the nominal SB3 SAC baseline run.
