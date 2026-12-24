"""Collect the worked examples used in the Phase 1 study guide. Teaching data only: no training.

Loads the frozen reference policy (seed 0) and plays ONE deterministic episode on the CPU simulator
(development seed 1000). Writes example numbers (examples.json) and two robot pictures.

Run from the repo root:  .venv/Scripts/python.exe docs/phase1/study_guide/extract_examples.py
"""
import json
import pickle
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
CKPT = REPO / "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"

GROUPS = [("qpos[2:]", 22), ("qvel", 23), ("cinert", 130), ("cvel", 78), ("qfrc_actuator", 17), ("cfrc_ext", 78)]


def actor(p, obs):
    h = obs.astype(np.float32)
    for layer in p["trunk"]:
        h = np.maximum(h @ np.asarray(layer["W"]) + np.asarray(layer["b"]), 0)
    mean = h @ np.asarray(p["mu"]["W"]) + np.asarray(p["mu"]["b"])
    log_std = np.clip(h @ np.asarray(p["log_std"]["W"]) + np.asarray(p["log_std"]["b"]), -20, 0.0)
    return mean, log_std


def render(env_model, data, path, azimuth, label_joints):
    m = env_model
    m.vis.global_.offwidth, m.vis.global_.offheight = 900, 900
    r = mujoco.Renderer(m, 900, 900)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.8]
    cam.distance, cam.azimuth, cam.elevation = 3.0, azimuth, -8
    r.update_scene(data, camera=cam)
    Image.fromarray(r.render()).save(path)
    r.close()
    if not label_joints:
        return {}
    # project joint anchors into the picture (same pinhole camera as the renderer)
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = cam.lookat - cam.distance * f
    right = np.array([np.sin(az), -np.cos(az), 0.0])
    up = np.cross(right, f)
    t = np.tan(np.radians(m.vis.global_.fovy) / 2)
    out = {}
    for j in range(1, m.njnt):
        d = data.xanchor[j] - pos
        z = d @ f
        out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = [
            float(0.5 + 0.5 * (d @ right) / (z * t)), float(0.5 - 0.5 * (d @ up) / (z * t))]
    return out


def main():
    params = pickle.load(open(CKPT, "rb"))
    env = gym.make("Humanoid-v5")
    u = env.unwrapped
    obs, _ = env.reset(seed=1000)
    joints = render(u.model, u.data, FIG / "robot_front.png", 180, True)
    rows, obs_log, ex = [], [], None
    gait = {"qpos": [], "contact": [], "knee": [], "hip": []}
    feet = [mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_foot", "left_foot")]
    jadr = lambda n: u.model.joint(n).qposadr[0]
    for t in range(1000):
        mean, log_std = actor(params, obs)
        a = np.tanh(mean)
        ctrl = 0.4 * a
        obs_log.append(obs.copy())
        obs2, r, term, trunc, info = env.step(ctrl)
        rows.append({k: float(info[k]) for k in ("reward_survive", "reward_forward", "reward_ctrl",
                                                  "reward_contact", "x_velocity", "x_position")})
        rows[-1]["z"] = float(u.data.qpos[2])
        rows[-1]["ctrl"] = [float(c) for c in ctrl]
        if t == 300:
            ex = {"t": t, "obs_head": [float(v) for v in obs[:8]], "mean": [float(v) for v in mean],
                  "std": [float(v) for v in np.exp(log_std)], "a": [float(v) for v in a],
                  "ctrl": [float(v) for v in ctrl], "reward": float(r), **rows[-1], "terminated": bool(term)}
            render(u.model, u.data, FIG / "robot_walking.png", 90, False)
        touching = [False, False]
        for c in range(u.data.ncon):
            for k, g in enumerate(feet):
                touching[k] = touching[k] or g in (u.data.contact[c].geom1, u.data.contact[c].geom2)
        gait["qpos"].append(u.data.qpos.copy())
        gait["contact"].append([int(v) for v in touching])
        gait["knee"].append([float(np.degrees(u.data.qpos[jadr(n)])) for n in ("right_knee", "left_knee")])
        gait["hip"].append([float(np.degrees(u.data.qpos[jadr(n)])) for n in ("right_hip_y", "left_hip_y")])
        obs = obs2
        if term or trunc:
            break
    o = np.array(obs_log)
    stats, i = [], 0
    for name, n in GROUPS:
        g = o[:, i:i + n]
        stats.append({"name": name, "n": n, "typical_std": float(np.median(g.std(0))),
                      "max_std": float(g.std(0).max()), "max_abs": float(np.abs(g).max()),
                      "constant": int((g.std(0) < 1e-3).sum())})
        i += n
    # one stretch of walking for the gait lesson: a side view of 8 moments
    hip = np.array(gait["hip"])[200:900, 0]
    hip = hip - hip.mean()
    ac = [float(np.dot(hip[:-k], hip[k:]) / np.dot(hip, hip)) for k in range(20, 120)]
    period = 20 + int(np.argmax(ac))
    start = 300
    frames = [start + round(i * period / 8) for i in range(8)]
    d = mujoco.MjData(u.model)
    u.model.vis.global_.offwidth = u.model.vis.global_.offheight = 900
    r = mujoco.Renderer(u.model, 700, 420)
    cam = mujoco.MjvCamera()
    for i, t in enumerate(frames):
        d.qpos[:] = gait["qpos"][t]
        mujoco.mj_forward(u.model, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]
        cam.distance, cam.azimuth, cam.elevation = 3.1, 90, -5
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(FIG / f"gait_{i}.png")
    r.close()
    gait_out = {"period_steps": period, "autocorr": max(ac), "frames": frames,
                "contact": gait["contact"], "knee": gait["knee"], "hip": gait["hip"]}
    (HERE / "gait.json").write_text(json.dumps(gait_out))
    print("gait period", period, max(ac))
    (HERE / "examples.json").write_text(json.dumps(
        {"checkpoint": str(CKPT.relative_to(REPO)).replace("\\", "/"), "seed": 1000, "steps": len(rows),
         "example": ex, "trace": rows, "obs_stats": stats, "joints_px": joints}, indent=1))
    print(len(rows), "steps; reward at t=300:", ex["reward"], [s["typical_std"] for s in stats])


if __name__ == "__main__":
    main()
