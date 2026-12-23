"""Phase 1 media: videos and still pictures of the frozen baseline (CPU MuJoCo, deterministic, dev seeds only).

Writes into docs/phase1/videos and docs/phase1/figures:
  videos/seed0_closeup.mp4          reference policy (seed 0), 15 s real time, close tracking camera
  videos/bandwidth_20hz_vs_6hz.mp4  seed 0 with actuators low-passed at 20 Hz (keeps walking) vs 6 Hz (falls)
  figures/gait_filmstrip_seed0.png  seed 0, 8 frames 0.15 s apart
  figures/four_policies_snapshot.png ours s0/s1/s2 and SB3 s1 at t = 9 s, same start
  figures/seed0_front_side.png      seed 0 mid-stride from the side, front and above

    .venv/Scripts/python.exe experiments/phase1_media.py
"""
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
os.chdir(ROOT)
from gait_analysis import load_actor  # noqa: E402

VID = ROOT / "docs/phase1/videos"
FIG = ROOT / "docs/phase1/figures"
DT = 0.015
S0 = ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl")
POL4 = [("Ours, seed 0 (reference)", "jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"),
        ("Ours, seed 1", "jax", "runs/sac_jax_hum_lsmax0_mreg_s1/checkpoints/actor_3008000.pkl"),
        ("Ours, seed 2", "jax", "runs/sac_jax_hum_lsmax0_mreg_s2/checkpoints/actor_3008000.pkl"),
        ("SB3 SAC, seed 1", "sb3", "runs/sac_nominal_s1_3m/final_actor.npz")]
try:
    FONT = ImageFont.truetype("arial.ttf", 22)
    FONT_S = ImageFont.truetype("arial.ttf", 16)
except OSError:
    FONT = FONT_S = ImageFont.load_default()


def rollout(kind, path, seed, fc=float("inf")):
    act = load_actor(kind, path)
    env = gym.make("Humanoid-v5")
    k = 1.0 if not np.isfinite(fc) else DT / (1.0 / (2 * np.pi * fc) + DT)
    obs, _ = env.reset(seed=seed)
    a_app = np.zeros(env.action_space.shape, np.float32)
    qpos, v, term = [env.unwrapped.data.qpos.copy()], [], False
    while True:
        a_cmd, _ = act(obs)
        a_app = a_app + k * (a_cmd - a_app)
        obs, _, term, trunc, info = env.step(a_app.astype(np.float32))
        qpos.append(env.unwrapped.data.qpos.copy())
        v.append(info["x_velocity"])
        if term or trunc:
            break
    env.close()
    return qpos, {"survived": not term, "steps": len(v), "speed": float(np.mean(v))}


def scene():
    m = gym.make("Humanoid-v5").unwrapped.model
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_size[gi, :2] = 200.0
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    return m, mujoco.MjData(m)


def camera(m, dist=4.5, elev=-12.0, azim=90.0):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    c.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
    c.distance, c.elevation, c.azimuth = dist, elev, azim
    return c


def frame(r, m, d, q, cam):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam)
    return Image.fromarray(r.render())


def label(img, text, right=None, foot=None, foot_color=(255, 90, 90)):
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
    dr.text((12, 5), text, fill=(255, 255, 255), font=FONT)
    if right:
        dr.text((img.width - 110, 7), right, fill=(200, 200, 200), font=FONT_S)
    if foot:
        dr.text((12, img.height - 34), foot, fill=foot_color, font=FONT)
    return img


def writer(path):
    return imageio.get_writer(str(path), fps=1 / (2 * DT), codec="libx264", quality=8, macro_block_size=16)


def main():
    VID.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    m, d = scene()
    out = {}

    # 1. seed 0 close-up
    q0, out["seed0_closeup"] = rollout(*S0, 1000)
    cam = camera(m, dist=3.0, elev=-10.0)
    with mujoco.Renderer(m, 720, 1280) as r:
        w = writer(VID / "seed0_closeup.mp4")
        for i in range(0, len(q0), 2):
            w.append_data(np.asarray(label(frame(r, m, d, q0[i], cam), "Phase 1 reference policy (ours, seed 0)",
                                           f"t = {i * DT:4.1f} s")))
        w.close()

    # 2. bandwidth: 20 Hz vs 6 Hz
    runs = []
    for fc in (20.0, 6.0):
        q, info = rollout(*S0, 2000, fc)
        runs.append((fc, q, info)); out[f"bandwidth_{fc:g}hz"] = info
    cam = camera(m, dist=4.0)
    n = max(len(q) for _, q, _ in runs)
    n = min(n, max(len(runs[1][1]) + 200, 400))  # stop ~3 s after the 6 Hz fall
    with mujoco.Renderer(m, 400, 640) as r:
        w = writer(VID / "bandwidth_20hz_vs_6hz.mp4")
        for i in range(0, n, 2):
            tiles = []
            for fc, q, info in runs:
                j = min(i, len(q) - 1)
                img = label(frame(r, m, d, q[j], cam), f"Seed 0, actuators limited to {fc:g} Hz", f"t = {j * DT:4.1f} s",
                            "FELL" if i >= len(q) - 1 and not info["survived"] else None)
                tiles.append(np.asarray(img))
            w.append_data(np.hstack(tiles))
        w.close()

    # 3. gait filmstrip: one stride of seed 0 starting at t = 6 s (stride period from the left-foot height)
    with mujoco.Renderer(m, 480, 360) as r:
        # The foot-height signal is dominated by ~8 Hz command jitter, so a "stride period" from zero crossings
        # is meaningless; show a fixed 1.05 s window instead (8 frames, 0.15 s apart, from t = 6 s).
        start, period = 400, 80
        idx = [start + 10 * k for k in range(8)]
        cam = camera(m, dist=2.6, elev=-8.0)
        tiles = [np.asarray(label(frame(r, m, d, q0[i], cam), f"{(i - start) * DT * 1000:.0f} ms")) for i in idx]
        strip = Image.fromarray(np.hstack(tiles))
        canvas = Image.new("RGB", (strip.width, strip.height + 44), "white")
        canvas.paste(strip, (0, 44))
        ImageDraw.Draw(canvas).text((12, 10), "Reference policy (ours, seed 0) walking: 8 frames 0.15 s apart "
                                    "(t = 6.00-7.05 s), side view, dev seed 1000", fill=(25, 25, 25), font=FONT)
        canvas.save(FIG / "gait_filmstrip_seed0.png")

        # 4. seed 0 from three angles, mid-stride
        i = idx[2]
        views = [("Side", camera(m, 3.0, -8.0, 90.0)), ("Front", camera(m, 3.0, -8.0, 180.0)),
                 ("Above", camera(m, 3.5, -50.0, 135.0))]
        tiles = [np.asarray(label(frame(r, m, d, q0[i], c), n)) for n, c in views]
        Image.fromarray(np.hstack(tiles)).save(FIG / "seed0_front_side.png")

    # 5. four policies at t = 9 s
    with mujoco.Renderer(m, 400, 640) as r:
        cam = camera(m, dist=4.0)
        tiles = []
        for lab, k, p in POL4:
            q, info = rollout(k, p, 1000)
            out[lab] = info
            tiles.append(np.asarray(label(frame(r, m, d, q[min(600, len(q) - 1)], cam), lab,
                                          f"{info['speed']:.2f} m/s")))
        Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(FIG / "four_policies_snapshot.png")

    (ROOT / "docs/phase1/media_manifest.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
