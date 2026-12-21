"""Smoke test: Brax PPO on the MJX humanoid (GPU-batched), run inside WSL.

Uses Brax's built-in `humanoid` env with backend='mjx'. Its model and reward
are close to, but not identical to, Gymnasium Humanoid-v5 (healthy bonus 5,
forward weight 1.25, 1000-step episodes). Hyperparameters follow the
Brax humanoid PPO example; only the timestep budget is reduced.

Usage (inside WSL):
    ~/telos-mjx/bin/python experiments/mjx/train_brax_ppo_smoke.py --steps 20000000 --out runs/mjx_ppo_smoke
"""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import jax
from brax import envs
from brax.io import model as brax_model
from brax.training.agents.ppo import train as ppo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--num-evals", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    env = envs.get_environment("humanoid", backend="mjx")
    cfg = dict(num_timesteps=a.steps, num_evals=a.num_evals, reward_scaling=0.1,
               episode_length=1000, normalize_observations=True, action_repeat=1,
               unroll_length=10, num_minibatches=32, num_updates_per_batch=8,
               discounting=0.97, learning_rate=3e-4, entropy_cost=1e-3,
               num_envs=a.num_envs, batch_size=1024, seed=a.seed)
    meta = {"args": vars(a), "ppo_config": cfg, "env": "brax humanoid, backend=mjx",
            "dt": float(env.dt), "obs_size": int(env.observation_size), "action_size": int(env.action_size),
            "jax": jax.__version__, "device": str(jax.devices()[0]),
            "xla_mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)

    t0 = time.perf_counter()
    log = []

    def progress(step, metrics):
        row = {"step": int(step), "wall_s": round(time.perf_counter() - t0, 1),
               "eval_reward": float(metrics["eval/episode_reward"]),
               "eval_reward_std": float(metrics.get("eval/episode_reward_std", float("nan"))),
               "eval_len": float(metrics.get("eval/avg_episode_length", float("nan")))}
        for k in ("eval/episode_forward_reward", "eval/episode_reward_linvel", "eval/episode_reward_alive",
                  "eval/episode_x_velocity"):
            if k in metrics:
                row[k.split("/")[-1]] = float(metrics[k])
        log.append(row)
        print(json.dumps(row), flush=True)
        (out / "progress.json").write_text(json.dumps(log, indent=2))

    make_policy, params, _ = ppo.train(environment=env, progress_fn=progress, **cfg)
    wall = time.perf_counter() - t0
    brax_model.save_params(str(out / "params.pkl"), params)
    summary = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_time_s": round(wall, 1),
               "steps": a.steps, "env_steps_per_s_overall": round(a.steps / wall)}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
