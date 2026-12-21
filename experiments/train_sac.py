"""Nominal SB3 SAC training on Humanoid-v5 (Telos Phase 1 baseline).

Ideal actuation only: no actuator model, no wrappers beyond Monitor.

Writes into runs/<run-name>/:
    config.json        arguments, SAC hyperparameters, library versions, git commit
    progress.csv       SB3 training log (episode return/length, losses, entropy coef)
    evals.csv          fixed-seed evaluation every --eval-every steps
    evals/step_N.json  full per-episode evaluation at each checkpoint
    checkpoints/       model .zip at each evaluation (gitignored)
    final_model.zip    (gitignored)

Usage:
    python experiments/train_sac.py --run-name sac_nominal_s0 --seed 0 --steps 1000000
"""
import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from evaluate import DEFAULT_EVAL_SEEDS, environment_info, evaluate, policy_act_fn

REPO = Path(__file__).resolve().parents[1]


class FixedSeedEval(BaseCallback):
    """Every `every` env steps: save a checkpoint and run the fixed-seed evaluation."""

    def __init__(self, run_dir, every, seeds):
        super().__init__()
        self.run_dir, self.every, self.seeds = run_dir, every, seeds
        self.t_start = time.perf_counter()
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "evals").mkdir(exist_ok=True)
        self.csv_path = run_dir / "evals.csv"
        self.eval_time_s = 0.0

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            self.run_eval()
        return True

    def run_eval(self):
        step = self.num_timesteps
        t_eval = time.perf_counter()
        self.model.save(self.run_dir / "checkpoints" / f"step_{step}.zip")
        res = evaluate(policy_act_fn(self.model), self.seeds)
        (self.run_dir / "evals" / f"step_{step}.json").write_text(json.dumps(res, indent=2))
        s = res["summary"]
        row = {
            "step": step, "wall_time_s": round(time.perf_counter() - self.t_start, 1),
            "survival_rate": s["survival_rate"],
            "return_mean": round(s["return"]["mean"], 2), "return_std": round(s["return"]["std"], 2),
            "length_mean": s["length"]["mean"],
            "x_distance_mean": round(s["x_distance_m"]["mean"], 3),
            "x_speed_mean": round(s["mean_x_speed_mps"]["mean"], 3),
        }
        new = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.eval_time_s += time.perf_counter() - t_eval
        print(f"[eval] step {step}: survival {row['survival_rate']:.0%} return {row['return_mean']} "
              f"len {row['length_mean']:.0f} x {row['x_distance_mean']} m "
              f"({row['wall_time_s']:.0f}s elapsed)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    a = p.parse_args()

    run_dir = REPO / "runs" / a.run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; pick a new --run-name (runs are never overwritten)")
    run_dir.mkdir(parents=True)

    env = Monitor(gym.make("Humanoid-v5"))
    # SB3 SAC defaults except learning_starts (10k, as in rl-baselines3-zoo for MuJoCo).
    model = SAC("MlpPolicy", env, seed=a.seed, device=a.device, verbose=0,
                learning_starts=a.learning_starts)
    model.set_logger(configure(str(run_dir), ["csv", "stdout"]))

    hp = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
          for k, v in {
              "learning_rate": model.learning_rate, "buffer_size": model.buffer_size,
              "learning_starts": model.learning_starts, "batch_size": model.batch_size,
              "tau": model.tau, "gamma": model.gamma, "train_freq": model.train_freq,
              "gradient_steps": model.gradient_steps, "ent_coef": model.ent_coef,
              "target_entropy": model.target_entropy, "use_sde": model.use_sde,
              "net_arch": model.policy.net_arch if hasattr(model.policy, "net_arch") else None,
          }.items()}
    config = {"args": vars(a), "env_id": "Humanoid-v5", "actuation": "nominal (ideal)",
              "sac_hyperparameters": hp, "eval_seeds": DEFAULT_EVAL_SEEDS,
              "cuda_device": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
              "env": environment_info(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2), flush=True)

    cb = FixedSeedEval(run_dir, a.eval_every, DEFAULT_EVAL_SEEDS)
    t0 = time.perf_counter()
    model.learn(total_timesteps=a.steps, callback=cb, log_interval=10)
    if a.steps % a.eval_every:
        cb.run_eval()
    model.save(run_dir / "final_model.zip")
    wall = time.perf_counter() - t0
    summary = {"started": config["started"], "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "steps": a.steps, "wall_time_h": round(wall / 3600, 3),
               "eval_and_checkpoint_time_h": round(cb.eval_time_s / 3600, 3),
               "training_time_h": round((wall - cb.eval_time_s) / 3600, 3),
               "env_steps_per_s_overall": round(a.steps / wall, 1),
               "device": a.device, "cuda_device": config["cuda_device"]}
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done: {a.steps} steps in {wall / 3600:.2f} h", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
