"""Fixed-seed evaluation on the MJX Humanoid-v5 (TelosHumanoidV5), matching experiments/evaluate.py.

The 10 evaluation start states are taken from Gymnasium Humanoid-v5 reset(seed=s) for
s in 1000..1009, then copied into MJX, so CPU and GPU evaluations start from
identical states. Episodes run deterministically for up to 1000 steps (time limit),
all 10 in parallel on the GPU. Metrics match evaluate.py.

Policies:
    --sb3-npz FILE      SB3 SAC actor exported to .npz (deterministic: 0.4 * tanh(mu))
    --random / --zero   baselines

Usage (inside WSL):
    ~/telos-mjx/bin/python experiments/mjx/evaluate_mjx.py --sb3-npz runs/reference/sac_expert_actor.npz --out FILE.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

sys.path.insert(0, str(Path(__file__).parent))
from telos_humanoid_mjx import TelosHumanoidV5  # noqa: E402

jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "jax_telos"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)

DEFAULT_EVAL_SEEDS = list(range(1000, 1010))
REWARD_KEYS = ("reward_survive", "reward_forward", "reward_ctrl", "reward_contact")
MAX_STEPS = 1000


def gym_start_states(seeds):
    g = gym.make("Humanoid-v5").unwrapped
    qs, vs = [], []
    for s in seeds:
        g.reset(seed=s)
        qs.append(g.data.qpos.copy())
        vs.append(g.data.qvel.copy())
    return np.array(qs), np.array(vs)


def sb3_policy(npz):
    w = {k: jnp.array(v) for k, v in np.load(npz).items()}

    def act(obs):
        h = jax.nn.relu(w["latent_pi.0.weight"] @ obs + w["latent_pi.0.bias"])
        h = jax.nn.relu(w["latent_pi.2.weight"] @ h + w["latent_pi.2.bias"])
        return 0.4 * jnp.tanh(w["mu.weight"] @ h + w["mu.bias"])
    return act


def jax_actor_policy(pkl):
    """Telos JAX SAC actor checkpoint (src/telos_sac): deterministic 0.4 * tanh(mean)."""
    import pickle
    with open(pkl, "rb") as f:
        p = jax.tree.map(jnp.asarray, pickle.load(f))

    def act(obs):
        h = obs
        for layer in p["trunk"]:
            h = jax.nn.relu(h @ layer["W"] + layer["b"])
        return 0.4 * jnp.tanh(h @ p["mu"]["W"] + p["mu"]["b"])
    return act


def evaluate(env, act_fn, seeds=DEFAULT_EVAL_SEEDS):
    q0, v0 = gym_start_states(seeds)

    def start(q, v):
        d = mjx.make_data(env.sys).replace(qpos=q, qvel=v)
        d = mjx.forward(env.sys, d)
        s = env.reset(jax.random.PRNGKey(0))  # template; replace with the exact start state
        return s.replace(pipeline_state=d, obs=env._obs(d, env._cfrc_ext(d)))

    states = jax.vmap(start)(jnp.array(q0, dtype=jnp.float32), jnp.array(v0, dtype=jnp.float32))
    step = jax.jit(jax.vmap(lambda s: env.step(s, act_fn(s.obs))))

    n = len(seeds)
    alive = np.ones(n, bool)
    length = np.zeros(n, int)
    ret = np.zeros(n)
    comps = {k: np.zeros(n) for k in REWARD_KEYS}
    terminated = np.zeros(n, bool)
    x0 = np.asarray(states.pipeline_state.qpos[:, 0])
    x_last = x0.copy()
    for t in range(MAX_STEPS):
        states = step(states)
        r = np.asarray(states.reward)
        done = np.asarray(states.done) > 0
        x = np.asarray(states.metrics["x_position"])
        ret[alive] += r[alive]
        for k in REWARD_KEYS:
            comps[k][alive] += np.asarray(states.metrics[k])[alive]
        length[alive] += 1
        x_last[alive] = x[alive]
        newly = alive & done
        terminated |= newly
        alive &= ~done
        if not alive.any():
            break
    dt = env.dt
    episodes = []
    for i, s in enumerate(seeds):
        dist = float(x_last[i] - x0[i])
        episodes.append({"seed": s, "return": float(ret[i]), "length": int(length[i]),
                         "survived": bool(not terminated[i] and length[i] == MAX_STEPS),
                         "terminated": bool(terminated[i]),
                         "fall_time_s": float(length[i] * dt) if terminated[i] else None,
                         "x_distance_m": dist, "mean_x_speed_mps": dist / (length[i] * dt),
                         **{k: float(comps[k][i]) for k in REWARD_KEYS}})
    return episodes


def summarize(episodes):
    def st(k):
        v = np.array([e[k] for e in episodes], float)
        return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
    return {"n_episodes": len(episodes), "survival_rate": float(np.mean([e["survived"] for e in episodes])),
            **{k: st(k) for k in ("return", "length", "x_distance_m", "mean_x_speed_mps", *REWARD_KEYS)}}


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sb3-npz")
    g.add_argument("--random", action="store_true")
    g.add_argument("--zero", action="store_true")
    g.add_argument("--jax-actor", help="Telos JAX SAC actor checkpoint (.pkl)")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS,
                   help="Gymnasium reset seeds for start states (held-out validation: 5000-5049, see D003)")
    p.add_argument("--integrator", default="rk4", choices=["rk4", "euler"])
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--fc", type=float, default=None, help="Phase 2 actuator bandwidth (Hz); omit for nominal")
    p.add_argument("--out")
    a = p.parse_args()

    env = TelosHumanoidV5(integrator=a.integrator, iterations=a.iterations, ls_iterations=2 * a.iterations, fc=a.fc)
    if a.jax_actor:
        act_fn, policy = jax_actor_policy(a.jax_actor), {"type": "telos_jax_sac", "file": a.jax_actor}
    elif a.sb3_npz:
        act_fn, policy = sb3_policy(a.sb3_npz), {"type": "sb3_sac_npz", "file": a.sb3_npz}
    elif a.random:
        # per-step random actions via a hash of the observation is overkill; use a fixed
        # random walk of keys is not possible inside vmap without state, so use obs-seeded noise
        def act_fn(obs):
            k = jax.random.PRNGKey(jnp.int32(jnp.abs(obs[0] * 1e6)))
            return jax.random.uniform(k, (17,), minval=-0.4, maxval=0.4)
        policy = {"type": "random (obs-seeded)"}
    else:
        act_fn, policy = (lambda obs: jnp.zeros(17)), {"type": "zero"}

    t0 = time.perf_counter()
    eps = evaluate(env, act_fn, a.seeds)
    res = {"policy": policy, "simulator": "MJX", "env_config": env.config, "eval_seeds": a.seeds,
           "start_states": "Gymnasium Humanoid-v5 reset(seed)", "deterministic": True,
           "wall_time_s": time.perf_counter() - t0, "jax": jax.__version__, "mujoco": mujoco.__version__,
           "episodes": eps, "summary": summarize(eps)}
    s = res["summary"]
    print(f"{policy['type']} [MJX {env.config}]: survival {s['survival_rate']:.0%}  "
          f"return {s['return']['mean']:.1f} +/- {s['return']['std']:.1f}  length {s['length']['mean']:.0f}  "
          f"x_dist {s['x_distance_m']['mean']:.2f} m  speed {s['mean_x_speed_mps']['mean']:.2f} m/s  "
          f"({res['wall_time_s']:.0f}s)")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
