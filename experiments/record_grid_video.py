"""Record several policies on the same start state and tile them into one labelled MP4 (CPU MuJoCo, real time).

Each tile uses a torso-tracking side camera. Deterministic policies, dev seed (not a reserved seed).

    python experiments/record_grid_video.py --seed 1000 --out results/videos/phase1_grid_seed1000.mp4
"""
import argparse
import json
import os
import sys

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import jax_actor_act_fn  # noqa: E402

POLICIES = [
    ("Ours, seed 0 (reference)", "jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"),
    ("Ours, seed 1", "jax", "runs/sac_jax_hum_lsmax0_mreg_s1/checkpoints/actor_3008000.pkl"),
    ("Ours, seed 2", "jax", "runs/sac_jax_hum_lsmax0_mreg_s2/checkpoints/actor_3008000.pkl"),
    ("SB3 SAC, seed 1 (reference)", "sb3", "runs/sac_nominal_s1_3m/final_model.zip"),
]


def rollout(kind, path, seed):
    if kind == "jax":
        act = jax_actor_act_fn(path)
    else:
        from stable_baselines3 import SAC
        model = SAC.load(path, device="cpu")
        act = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    env = gym.make("Humanoid-v5")
    obs, _ = env.reset(seed=seed)
    qpos, speeds, term = [env.unwrapped.data.qpos.copy()], [], False
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        qpos.append(env.unwrapped.data.qpos.copy())
        speeds.append(info["x_velocity"])
        if term or trunc:
            break
    env.close()
    return qpos, {"survived": not term, "steps": len(speeds), "speed": float(np.mean(speeds))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=2, help="frame stride (dt 0.015 -> every 2 = 33 fps, real time)")
    p.add_argument("--w", type=int, default=640)
    p.add_argument("--h", type=int, default=400)
    a = p.parse_args()

    runs = [(lab, *rollout(k, pth, a.seed)) for lab, k, pth in POLICIES]
    m = gym.make("Humanoid-v5").unwrapped.model
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_size[gi, :2] = 200.0
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cam.distance, cam.elevation, cam.azimuth = 4.5, -12.0, 90.0
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    n = max(len(q) for _, q, _ in runs)
    fps = 1.0 / (0.015 * a.every)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    wr = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=8, macro_block_size=16)
    with mujoco.Renderer(m, a.h, a.w) as r:
        for i in range(0, n, a.every):
            tiles = []
            for lab, q, info in runs:
                fell = i >= len(q)
                d.qpos[:] = q[min(i, len(q) - 1)]
                mujoco.mj_forward(m, d)
                r.update_scene(d, camera=cam)
                img = Image.fromarray(r.render())
                dr = ImageDraw.Draw(img)
                dr.rectangle([0, 0, a.w, 30], fill=(0, 0, 0))
                dr.text((10, 4), lab, fill=(255, 255, 255), font=font)
                dr.text((a.w - 90, 4), f"t={min(i, len(q) - 1) * 0.015:4.1f}s", fill=(200, 200, 200), font=font)
                if fell:
                    dr.text((10, a.h - 30), "FELL", fill=(255, 80, 80), font=font)
                tiles.append(np.asarray(img))
            grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
            wr.append_data(grid)
    wr.close()
    print(json.dumps({"seed": a.seed, "out": a.out, "runs": {lab: info for lab, _, info in runs}}))


if __name__ == "__main__":
    main()
