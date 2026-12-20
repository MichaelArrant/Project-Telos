"""Watch a trained SB3 policy on Humanoid-v5 in a live MuJoCo viewer.

The camera tracks the torso so the walker stays on screen.

Usage:
    python experiments/watch_policy.py --model PATH [--algo sac|ppo] [--episodes N] [--seed S]
    python experiments/watch_policy.py --random      # random actions, no model
"""
import argparse

import gymnasium as gym
import mujoco


def track_torso(env, distance=4.0, elevation=-15.0, azimuth=90.0):
    """Point the human viewer's free camera at the torso and follow it."""
    viewer = env.unwrapped.mujoco_renderer._get_viewer("human")
    model = env.unwrapped.model
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cam.distance = distance
    cam.elevation = elevation
    cam.azimuth = azimuth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="path to an SB3 .zip model")
    p.add_argument("--algo", default="sac", choices=["sac", "ppo"])
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--random", action="store_true", help="random actions instead of a model")
    args = p.parse_args()

    policy = None
    if not args.random:
        if not args.model:
            p.error("--model is required unless --random is given")
        from stable_baselines3 import PPO, SAC
        policy = {"sac": SAC, "ppo": PPO}[args.algo].load(args.model, device="cpu")

    env = gym.make("Humanoid-v5", render_mode="human")
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            env.render()
            track_torso(env)
            total, steps = 0.0, 0
            while True:
                if policy is None:
                    action = env.action_space.sample()
                else:
                    action, _ = policy.predict(obs, deterministic=True)
                obs, r, term, trunc, _ = env.step(action)
                total += float(r)
                steps += 1
                env.render()
                if term or trunc:
                    break
            print(f"Episode {ep + 1}: steps={steps}, reward={total:.1f}", flush=True)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
