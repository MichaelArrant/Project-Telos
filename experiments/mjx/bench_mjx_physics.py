"""Benchmark batched MJX physics for the Gymnasium Humanoid-v5 model on the GPU.

Runs in WSL2 (JAX GPU is Linux-only). Loads the exact humanoid.xml that
Gymnasium's Humanoid-v5 uses, applies only the solver settings MJX needs,
then steps N copies in parallel with random controls.

One "env step" = 5 physics steps (Humanoid-v5 frame_skip), i.e. 15 ms.

Usage (inside WSL):
    ~/telos-mjx/bin/python experiments/mjx/bench_mjx_physics.py --xml PATH --batch 256 1024 4096
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

FRAME_SKIP = 5


def load_model(xml, solver, iterations, ls_iterations):
    m = mujoco.MjModel.from_xml_path(xml)
    orig = {"integrator": int(m.opt.integrator), "solver": int(m.opt.solver),
            "iterations": int(m.opt.iterations)}
    # MJX does not support PGS; Euler is the MJX-recommended integrator.
    m.opt.solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG}[solver]
    m.opt.iterations = iterations
    m.opt.ls_iterations = ls_iterations
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return m, orig


def bench(m, batch, env_steps, seed=0, a_perturb_quat=True):
    mx = mjx.put_model(m)
    d0 = mjx.put_data(m, mujoco.MjData(m))
    key = jax.random.PRNGKey(seed)
    # small random perturbation of initial qpos, as Humanoid-v5 does (scale 1e-2).
    # Re-normalize the free-joint quaternion (qpos[3:7]): CPU MuJoCo does this
    # internally, MJX does not.
    qpos = d0.qpos + 0.01 * jax.random.uniform(key, (batch, m.nq), minval=-1, maxval=1)
    if not a_perturb_quat:
        qpos = qpos.at[:, 3:7].set(d0.qpos[3:7])
    quat = qpos[:, 3:7]
    qpos = qpos.at[:, 3:7].set(quat / jnp.linalg.norm(quat, axis=1, keepdims=True))
    dx = jax.vmap(lambda q: d0.replace(qpos=q))(qpos)

    def env_step(dx, ctrl):
        dx = dx.replace(ctrl=ctrl)
        def phys(d, _):
            return mjx.step(mx, d), None
        dx, _ = jax.lax.scan(phys, dx, None, length=FRAME_SKIP)
        return dx

    step = jax.jit(jax.vmap(env_step))
    ctrl_key = jax.random.PRNGKey(seed + 1)
    ctrl = 0.4 * jax.random.uniform(ctrl_key, (batch, m.nu), minval=-1, maxval=1)

    t0 = time.perf_counter()
    dx = step(dx, ctrl)
    jax.block_until_ready(dx.qpos)
    compile_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(env_steps):
        dx = step(dx, ctrl)
    jax.block_until_ready(dx.qpos)
    dt = time.perf_counter() - t0
    finite_per_copy = jnp.all(jnp.isfinite(dx.qpos), axis=1)
    finite = bool(jnp.all(finite_per_copy))
    n_nonfinite = int(batch - jnp.sum(finite_per_copy))
    return {"batch": batch, "env_steps_per_copy": env_steps, "compile_s": round(compile_s, 1),
            "run_s": round(dt, 2), "env_steps_per_s": round(batch * env_steps / dt),
            "physics_steps_per_s": round(batch * env_steps * FRAME_SKIP / dt),
            "state_finite": finite, "n_nonfinite_copies": n_nonfinite}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", required=True)
    p.add_argument("--batch", type=int, nargs="+", default=[256, 1024, 4096])
    p.add_argument("--env-steps", type=int, default=200)
    p.add_argument("--solver", default="newton", choices=["newton", "cg"])
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--ls-iterations", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()

    m, orig = load_model(a.xml, a.solver, a.iterations, a.ls_iterations)
    info = {"jax": jax.__version__, "mujoco": mujoco.__version__, "device": str(jax.devices()[0]),
            "nq": m.nq, "nu": m.nu, "ngeom": m.ngeom, "timestep": m.opt.timestep,
            "original_opt": orig, "mjx_opt": {"solver": a.solver, "iterations": a.iterations,
                                             "ls_iterations": a.ls_iterations, "integrator": "euler"}}
    print(json.dumps(info), flush=True)
    results = []
    for b in a.batch:
        try:
            r = bench(m, b, a.env_steps)
        except Exception as e:  # record OOM etc. instead of aborting the sweep
            r = {"batch": b, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        print(json.dumps(r), flush=True)
        results.append(r)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"info": info, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
