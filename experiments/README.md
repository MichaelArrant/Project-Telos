# Experiments

Training, diagnostics and evaluation workflows. Every run is recorded in `../docs/EXPERIMENT_LOG.md`.

- `evaluate.py`: fixed-seed deterministic evaluation (seeds 1000-1009): survival, distance, speed, return, reward components.
- `train_sac.py`: nominal SB3 SAC training with periodic fixed-seed evaluation; writes `runs/<run-name>/`.
- `bench_sac_device.py`: CPU vs GPU SAC throughput.
- `watch_policy.py`: live viewer tracking the torso.
