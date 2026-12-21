"""Diagnose NaNs in the MJX humanoid benchmark: compare CPU MuJoCo and MJX with the same options."""
import sys, numpy as np, mujoco, jax, jax.numpy as jnp
from mujoco import mjx
xml = sys.argv[1]
def model(iters, ls, solver=mujoco.mjtSolver.mjSOL_NEWTON):
    m = mujoco.MjModel.from_xml_path(xml)
    m.opt.solver = solver; m.opt.iterations = iters; m.opt.ls_iterations = ls
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return m
rng = np.random.default_rng(1)
ctrl = 0.4 * rng.uniform(-1, 1, 17)
for iters, ls in [(1, 4), (4, 8), (50, 50)]:
    m = model(iters, ls)
    d = mujoco.MjData(m); d.ctrl[:] = ctrl
    cpu_bad = None
    for k in range(500):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)): cpu_bad = k; break
    mx = mjx.put_model(m); dx = mjx.put_data(m, mujoco.MjData(m)).replace(ctrl=jnp.array(ctrl))
    step = jax.jit(mjx.step); mjx_bad = None
    for k in range(500):
        dx = step(mx, dx)
        if not bool(jnp.all(jnp.isfinite(dx.qpos))): mjx_bad = k; break
    print(f"iters={iters} ls={ls}: CPU first NaN step={cpu_bad}  MJX first NaN step={mjx_bad}  mjx final z={float(dx.qpos[2]):.3f} cpu final z={d.qpos[2]:.3f}", flush=True)
