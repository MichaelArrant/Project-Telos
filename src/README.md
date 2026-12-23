# Source code

`telos_sac/` is Project Telos's own Soft Actor-Critic in JAX. It follows Stable-Baselines3's SAC equation for equation, and is verified against it update by update (Phase 1 report §7).

| File | Contents |
|---|---|
| `nets.py` | Actor and twin critics (MLPs, PyTorch-default init, SB3 layout) |
| `distributions.py` | Tanh-Gaussian policy with reparameterization and the log-probability correction |
| `replay.py` | GPU replay buffer; stores termination and time-limit truncation separately |
| `sac.py` | Losses and one update (critic, actor, temperature, Polyak), with the std cap and pre-tanh penalty options |
| `envs.py` | Pendulum in JAX; Humanoid adapter for MJX (±0.4 action scaling, auto-reset keeping the true next observation) |
| `train.py` | Training loop on MJX (jitted chunks, many parallel envs), logging, evaluation, checkpoints, optional observation normalization |
| `train_cpu_env.py` | The same learner fed by one CPU Gymnasium env (E017 control experiment) |

Run with `PYTHONPATH=src python -m telos_sac.train --help` (inside WSL with the JAX environment).
