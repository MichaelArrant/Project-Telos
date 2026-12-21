"""Roll out a trained Brax PPO policy (Brax humanoid, MJX backend) and save the trajectory.

Runs in WSL. Saves qpos per env step plus per-step reward terms so the
trajectory can be rendered on Windows (render_trajectory.py) and the
speed checked independently of Brax's own metrics.

Usage (inside WSL):
    ~/telos-mjx/bin/python experiments/mjx/rollout_brax_policy.py --run runs/mjx_ppo_brax_50m_s0 --seeds 1000 1001 1002
"""
import argparse
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from brax import envs
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    p.add_argument("--steps", type=int, default=1000)
    a = p.parse_args()
    run = Path(a.run)

    env = envs.get_environment("humanoid", backend="mjx")
    params = brax_model.load_params(str(run / "params.pkl"))
    net = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                         preprocess_observations_fn=running_statistics.normalize)
    policy = ppo_networks.make_inference_fn(net)(params[:2], deterministic=True)
    reset, step, act = jax.jit(env.reset), jax.jit(env.step), jax.jit(policy)

    # copy the model file so the trajectory can be rendered without WSL
    import brax as _b
    xml = Path(_b.__file__).parent / "envs" / "assets" / "humanoid.xml"
    shutil.copy(xml, run / "brax_humanoid.xml")

    summary = []
    for seed in a.seeds:
        state = reset(jax.random.PRNGKey(seed))
        qpos, rew, xvel, z = [np.asarray(state.pipeline_state.q)], [], [], []
        done_at = None
        for t in range(a.steps):
            action, _ = act(state.obs, jax.random.PRNGKey(0))
            state = step(state, action)
            qpos.append(np.asarray(state.pipeline_state.q))
            rew.append(float(state.reward))
            xvel.append(float(state.metrics["x_velocity"]))
            z.append(float(state.pipeline_state.x.pos[0, 2]))
            if float(state.done) > 0:
                done_at = t + 1
                break
        qpos = np.array(qpos)
        dt = float(env.dt)
        root_dx = float(qpos[-1, 0] - qpos[0, 0])
        n = len(rew)
        row = {"seed": seed, "length": n, "fell": done_at is not None, "return": round(sum(rew), 1),
               "root_x_distance_m": round(root_dx, 2), "root_x_speed_mps": round(root_dx / (n * dt), 2),
               "brax_com_speed_mps": round(float(np.mean(xvel)), 2),
               "torso_z_min": round(min(z), 2), "torso_z_max": round(max(z), 2)}
        summary.append(row)
        print(json.dumps(row), flush=True)
        np.savez(run / f"traj_seed{seed}.npz", qpos=qpos, dt=dt)
    (run / "rollout_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
