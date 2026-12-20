"""Benchmark SB3 SAC training throughput on Humanoid-v5, CPU vs GPU.

Same hyperparameters and seed on each device; reports env steps/sec
during the gradient-update phase (after learning_starts).

Usage:
    python experiments/bench_sac_device.py --device cpu
    python experiments/bench_sac_device.py --device cuda
"""
import argparse
import time

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback


class Timer(BaseCallback):
    def __init__(self, start_at):
        super().__init__()
        self.start_at, self.t0 = start_at, None

    def _on_step(self):
        if self.t0 is None and self.num_timesteps >= self.start_at:
            self.t0 = time.perf_counter()
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True, choices=["cpu", "cuda"])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--learning-starts", type=int, default=1000)
    p.add_argument("--net", type=int, nargs="+", default=[256, 256])
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    env = gym.make("Humanoid-v5")
    model = SAC(
        "MlpPolicy", env, seed=a.seed, device=a.device, verbose=0,
        learning_starts=a.learning_starts, batch_size=a.batch,
        policy_kwargs={"net_arch": a.net},
    )
    cb = Timer(a.learning_starts)
    model.learn(total_timesteps=a.steps, callback=cb)
    if a.device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - cb.t0
    n = a.steps - a.learning_starts
    print(f"device={a.device} net={a.net} batch={a.batch} torch_threads={torch.get_num_threads()} "
          f"train_steps={n} time={dt:.1f}s steps_per_sec={n / dt:.1f}", flush=True)


if __name__ == "__main__":
    main()
