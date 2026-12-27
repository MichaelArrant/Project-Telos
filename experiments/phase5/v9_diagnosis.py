"""Diagnosis of the failed check V9 (not a performance result): does holding the knee limit for 3 ms change who walks?

Three versions of each knee at 100% torque and 25 rad/s, ideal bandwidth, on old Phase 2 development start states:
  model      3 ms physics, limit refreshed every 3 ms   (the frozen Phase 5 model)
  fine_held  0.3 ms physics, limit refreshed every 3 ms
  fine_fresh 0.3 ms physics, limit refreshed every 0.3 ms (reference)
fine_held against fine_fresh isolates the force hold. model against fine_held is MuJoCo's own time step.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import cells
import model as M
import policies

STARTS, POL = range(3000, 3025), [f"ideal_s{i}" for i in policies.EVALUABLE["ideal"]]


def episode(job):
    geo, version, policy, seed = job
    env, act = M.make_env(cells.knee(geo, 1.0, 25.0))
    u = env.unwrapped
    if version != "model":
        u.model.opt.timestep /= 10
        u.frame_skip *= 10
        refresh = 10 if version == "fine_held" else 1

        def step(ctrl, n):
            c = np.clip(np.asarray(ctrl, float), -M.A.CTRL_MAX, M.A.CTRL_MAX)
            for i in range(n):
                if i % refresh == 0:
                    x = c.copy()
                    x[M.KNEES] = act.knee.apply(c[M.KNEES] * M.KNEE_GEAR, u.data.qpos[act.qadr], u.data.qvel[act.vadr])[0] / M.KNEE_GEAR
                u.data.ctrl[:] = x
                mujoco.mj_step(u.model, u.data)
            mujoco.mj_rnePostConstraint(u.model, u.data)
        u._step_mujoco_simulation = step
    assert abs(u.dt - 0.015) < 1e-12
    pi, v, done = policies.load(policy), [], False
    obs, _ = M.reset(env, act, seed)
    while not done:
        obs, _, term, trunc, info = env.step(pi(obs)[0].astype(np.float32))
        v.append(info["x_velocity"]); done = term or trunc
    return [int(trunc and not term), float(np.mean(v))]


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for geo in M.GEOMETRIES:
            for ver in ("model", "fine_held", "fine_fresh"):
                r = np.array(list(ex.map(episode, [(geo, ver, p, s) for p in POL for s in STARTS], chunksize=5))).reshape(len(POL), len(STARTS), 2)
                ok = (r[..., 0] == 1) & (r[..., 1] >= 1)
                out[f"{geo} {ver}"] = {"success_by_seed_%": (100 * ok.mean(1)).round().tolist(), "success_%": 100 * ok.mean(),
                                       "survival_%": 100 * r[..., 0].mean(), "episodes": r.tolist()}
                print(geo, ver, {k: v for k, v in out[f"{geo} {ver}"].items() if k != "episodes"}, flush=True)
    (M.ROOT / "results/phase5/verification/v9_diagnosis.json").write_text(json.dumps({"policies": POL, "start_states": list(STARTS), "results": out}))
