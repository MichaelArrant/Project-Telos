# Experiments

Training, evaluation, analysis and media scripts. Every run is recorded in [`../docs/EXPERIMENT_LOG.md`](../docs/EXPERIMENT_LOG.md), which names the script and the exact command.

**Evaluation**
- `evaluate.py`: fixed-seed deterministic evaluation on CPU Gymnasium Humanoid-v5 (dev seeds 1000–1009 by default). Works with SB3 models and JAX actors.
- `stage2_eval.py`, `eval50.py`: CPU evaluation of checkpoints (last 10; 50-seed version for E020).
- `cpu_eval_watcher.py`: evaluates each new checkpoint on the CPU while training runs on the GPU.
- `validation_seeds.py`: prints the 100 reserved validation seeds and checks them against their generator.
- `mjx/evaluate_mjx.py`: the same evaluation on the MJX simulator.

**Simulator (MJX)**
- `mjx/telos_humanoid_mjx.py`: Humanoid-v5 re-implemented on MJX.
- `mjx/validate_mjx_env.py`: step-by-step check of that environment against Gymnasium.
- `mjx/bench_*.py`, `mjx/diag_*.py`: benchmarks and NaN diagnostics (E006, E011).

**Training**
- `train_sac.py`: SB3 SAC on the CPU (the reference runs).
- `run_stage2_*.sh`: detached WSL run chains for each experiment.
- `wsl_keepalive*.sh`: keep WSL alive during them.
- The JAX SAC trainer itself is in `../src/telos_sac/`.

**Analysis**
- `gait_analysis.py`, `fall_gait_analysis.py`, `saturation_vs_steps.py`: gait, falls and saturation (E024, E026).
- `diag_stoch_vs_det.py`: deterministic vs stochastic evaluation (E016).
- `*_decide.py`: decision rules written before each experiment.
- `actuator_bandwidth_prelim.py`: the first actuator-bandwidth test (E028).
- `build_raw_data_index.py`: builds `docs/phase1/raw_data/`.

**Media**
- `phase1_media.py`, `record_grid_video.py`: the Phase 1 videos and stills.
- `record_video.py`, `render_trajectory.py`: single-episode GIFs.
- `watch_policy.py`: live viewer.
- `export_sb3_actor.py`: SB3 actor to numpy.
- `bench_sac_device.py`: CPU vs GPU throughput.
