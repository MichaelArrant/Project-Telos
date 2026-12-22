"""Fixed-seed evaluation of a policy on Humanoid-v5.

Runs one deterministic episode per evaluation seed and records survival,
forward progress, return and reward components. The same seed list must be
used for every policy that is compared (Telos evaluation protocol).

Usage:
    python experiments/evaluate.py --model PATH [--algo sac] [--out FILE.json]
    python experiments/evaluate.py --random --out FILE.json
    python experiments/evaluate.py --zero   --out FILE.json   # all-zero commands

Seeds default to 1000..1009, disjoint from training seeds (which are small
integers), so evaluation starts are never training starts.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

DEFAULT_EVAL_SEEDS = list(range(1000, 1010))
REWARD_KEYS = ("reward_survive", "reward_forward", "reward_ctrl", "reward_contact")


def run_episode(env, act_fn, seed):
    """One episode from env.reset(seed=seed). Returns a dict of metrics."""
    obs, info = env.reset(seed=seed)
    x0 = float(info["x_position"])
    ret, steps = 0.0, 0
    comps = {k: 0.0 for k in REWARD_KEYS}
    terminated = truncated = False
    while not (terminated or truncated):
        obs, r, terminated, truncated, info = env.step(act_fn(obs))
        ret += float(r)
        steps += 1
        for k in REWARD_KEYS:
            comps[k] += float(info[k])
    dt = env.unwrapped.dt
    dist = float(info["x_position"]) - x0
    return {
        "seed": seed,
        "return": ret,
        "length": steps,
        # survived = reached the time limit without the unhealthy termination
        "survived": bool(truncated and not terminated),
        "terminated": bool(terminated),
        "fall_time_s": steps * dt if terminated else None,
        "x_distance_m": dist,
        "mean_x_speed_mps": dist / (steps * dt),
        **comps,
    }


def summarize(episodes):
    def stats(key):
        v = np.array([e[key] for e in episodes], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max())}
    return {
        "n_episodes": len(episodes),
        "survival_rate": float(np.mean([e["survived"] for e in episodes])),
        **{k: stats(k) for k in ("return", "length", "x_distance_m", "mean_x_speed_mps", *REWARD_KEYS)},
    }


def environment_info():
    import gymnasium, mujoco, stable_baselines3, torch
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=Path(__file__).resolve().parent,
                                         text=True).strip()
    except Exception:
        commit = None
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__,
        "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__,
        "numpy": np.__version__, "git_commit": commit,
    }


def evaluate(act_fn, seeds=DEFAULT_EVAL_SEEDS, env_id="Humanoid-v5"):
    env = gym.make(env_id)
    try:
        episodes = [run_episode(env, act_fn, s) for s in seeds]
    finally:
        env.close()
    return {"episodes": episodes, "summary": summarize(episodes)}


def policy_act_fn(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def jax_actor_act_fn(pkl_path, action_scale=0.4):
    """Deterministic action of a Telos JAX SAC actor checkpoint (src/telos_sac), in plain numpy:
    0.4 * tanh(mean). Same as telos_sac.sac.act(deterministic=True) followed by the env's scaling."""
    import pickle
    with open(pkl_path, "rb") as f:
        p = pickle.load(f)
    layers = [(np.asarray(l["W"], np.float64), np.asarray(l["b"], np.float64)) for l in p["trunk"]]
    w_mu, b_mu = np.asarray(p["mu"]["W"], np.float64), np.asarray(p["mu"]["b"], np.float64)

    nrm = p.get("obs_norm")  # D010: frozen observation-normalization stats saved with the checkpoint

    def act(obs):
        h = np.asarray(obs, np.float64)
        if nrm is not None:
            h = np.clip((h - nrm["mean"]) / np.sqrt(nrm["var"] + 1e-8), -nrm["clip"], nrm["clip"])
        for w, b in layers:
            h = np.maximum(h @ w + b, 0.0)
        return (action_scale * np.tanh(h @ w_mu + b_mu)).astype(np.float32)
    return act


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="path to an SB3 .zip model")
    g.add_argument("--random", action="store_true", help="uniform random actions (seeded)")
    g.add_argument("--zero", action="store_true", help="all-zero commands")
    g.add_argument("--jax-actor", help="path to a Telos JAX SAC actor checkpoint (.pkl)")
    p.add_argument("--algo", default="sac", choices=["sac", "ppo"])
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    p.add_argument("--out", help="write full results JSON here")
    a = p.parse_args()

    if a.model:
        from stable_baselines3 import PPO, SAC
        model = {"sac": SAC, "ppo": PPO}[a.algo].load(a.model, device="cpu")
        act_fn, policy = policy_act_fn(model), {"type": a.algo, "model": str(Path(a.model).resolve())}
    elif a.jax_actor:
        act_fn, policy = jax_actor_act_fn(a.jax_actor), {"type": "telos_jax_sac",
                                                         "actor": str(Path(a.jax_actor).resolve())}
    elif a.random:
        rng = np.random.default_rng(0)
        act_fn = lambda obs: rng.uniform(-0.4, 0.4, size=17).astype(np.float32)
        policy = {"type": "random", "rng_seed": 0}
    else:
        act_fn, policy = (lambda obs: np.zeros(17, dtype=np.float32)), {"type": "zero"}

    t0 = time.perf_counter()
    res = evaluate(act_fn, a.seeds)
    res = {"policy": policy, "eval_seeds": a.seeds, "deterministic": True,
           "wall_time_s": time.perf_counter() - t0, "env": environment_info(), **res}

    s = res["summary"]
    print(f"{policy['type']}: survival {s['survival_rate']:.0%}  "
          f"return {s['return']['mean']:.1f} +/- {s['return']['std']:.1f}  "
          f"length {s['length']['mean']:.0f}  "
          f"x_dist {s['x_distance_m']['mean']:.2f} m  "
          f"speed {s['mean_x_speed_mps']['mean']:.2f} m/s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
