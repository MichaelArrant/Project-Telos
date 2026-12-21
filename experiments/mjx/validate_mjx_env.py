"""Validate TelosHumanoidV5 (MJX) against Gymnasium Humanoid-v5 (CPU MuJoCo), step by step.

Both sides use the same MuJoCo version (3.17.0 in WSL) and the same solver options
(Gymnasium's model is switched to Newton/RK4 with the MJX iteration counts), so any
difference beyond float noise is an implementation bug in obs/reward/termination.
The MJX reset state is copied into Gymnasium, then both get the same random actions.

Usage (inside WSL):
    ~/telos-mjx/bin/python experiments/mjx/validate_mjx_env.py --steps 30
"""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from telos_humanoid_mjx import TelosHumanoidV5  # noqa: E402

# obs blocks: name -> slice
BLOCKS = {"qpos[2:]": slice(0, 22), "qvel": slice(22, 45), "cinert": slice(45, 175),
          "cvel": slice(175, 253), "qfrc_actuator": slice(253, 270), "cfrc_ext": slice(270, 348)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--integrator", default="rk4")
    p.add_argument("--out")
    a = p.parse_args()

    env = TelosHumanoidV5(integrator=a.integrator)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    g = gym.make("Humanoid-v5").unwrapped
    g.reset(seed=a.seed)
    gm = g.model
    gm.opt.solver = env.mj_model.opt.solver
    gm.opt.iterations = env.mj_model.opt.iterations
    gm.opt.ls_iterations = env.mj_model.opt.ls_iterations
    gm.opt.integrator = env.mj_model.opt.integrator

    s = reset(jax.random.PRNGKey(a.seed))
    g.set_state(np.asarray(s.pipeline_state.qpos), np.asarray(s.pipeline_state.qvel))
    mujoco.mj_rnePostConstraint(gm, g.data)
    obs0_diff = float(np.max(np.abs(np.asarray(s.obs) - g._get_obs())))

    rng = np.random.default_rng(a.seed)
    rows = []
    for t in range(a.steps):
        act = rng.uniform(-0.4, 0.4, 17).astype(np.float32)
        s = step(s, jnp.array(act))
        go, gr, gterm, _, ginfo = g.step(act)
        mo = np.asarray(s.obs)
        row = {"t": t + 1, "reward_mjx": round(float(s.reward), 5), "reward_gym": round(float(gr), 5),
               "done_mjx": bool(s.done), "term_gym": bool(gterm),
               "qpos_maxdiff": float(np.max(np.abs(np.asarray(s.pipeline_state.qpos) - g.data.qpos)))}
        for name, sl in BLOCKS.items():
            scale = max(1e-6, float(np.max(np.abs(go[sl]))))
            row[f"{name}_reldiff"] = float(np.max(np.abs(mo[sl] - go[sl])) / scale)
        for k in ("reward_forward", "reward_ctrl", "reward_contact", "reward_survive"):
            row[f"{k}_diff"] = float(abs(float(s.metrics[k]) - ginfo[k]))
        rows.append(row)
        if gterm:
            break

    print(f"obs at reset, max abs diff: {obs0_diff:.2e}")
    for r in rows:
        if r["t"] in (1, 2, 5, 10, 20, 30) or r is rows[-1]:
            print(json.dumps({k: (f"{v:.1e}" if isinstance(v, float) and "diff" in k else v) for k, v in r.items()}))
    if a.out:
        Path(a.out).write_text(json.dumps({"obs_reset_maxdiff": obs0_diff, "rows": rows,
                                           "config": env.config, "mujoco": mujoco.__version__}, indent=2))


if __name__ == "__main__":
    main()
