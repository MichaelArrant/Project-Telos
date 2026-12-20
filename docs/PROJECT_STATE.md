# Project state

Short running log of where Telos stands. Newest first.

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
