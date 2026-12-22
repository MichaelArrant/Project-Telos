"""Record a deterministic Humanoid-v5 episode (CPU Gymnasium/MuJoCo) to a GIF, torso-tracking camera.

Works for a Telos JAX SAC actor (.pkl) or an SB3 model (.zip). Prints survival, length, return and
mean forward speed of the recorded episode so the video can be matched to the numbers.

Usage:
    python experiments/record_video.py --jax-actor runs/X/checkpoints/actor_final.pkl --seed 1000 --out results/videos/X.gif
    python experiments/record_video.py --model runs/Y/model.zip --seed 1000 --out results/videos/Y.gif
"""
import argparse
import json
import os
import sys

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import jax_actor_act_fn  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--jax-actor")
    g.add_argument("--model")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=3, help="keep every Nth frame (dt 0.015 -> ~22 fps)")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=320)
    a = p.parse_args()

    if a.jax_actor:
        act = jax_actor_act_fn(a.jax_actor)
    else:
        from stable_baselines3 import SAC
        model = SAC.load(a.model, device="cpu")
        act = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731

    env = gym.make("Humanoid-v5")
    m = env.unwrapped.model
    obs, _ = env.reset(seed=a.seed)
    qpos, ret, speeds, t, term = [], 0.0, [], 0, False
    while True:
        qpos.append(env.unwrapped.data.qpos.copy())
        obs, rew, term, trunc, info = env.step(act(obs))
        ret += rew
        speeds.append(info["x_velocity"])
        t += 1
        if term or trunc:
            break
    qpos.append(env.unwrapped.data.qpos.copy())

    # Render the recorded states with our own renderer + tracking camera (Gymnasium's renderer
    # re-applies its default camera each frame, so the walker left the shot).
    for gi in range(m.ngeom):  # draw the (infinite) floor large enough for a fast walker; visual only
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_size[gi, :2] = 200.0
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cam.distance, cam.elevation, cam.azimuth = 4.0, -15.0, 90.0
    frames = []
    with mujoco.Renderer(m, a.height, a.width) as r:
        for q in qpos[:: a.every]:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            frames.append(r.render())
    env.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    imageio.mimsave(a.out, frames, duration=1000 * 0.015 * a.every, loop=0)
    summ = {"policy": a.jax_actor or a.model, "seed": a.seed, "survived": not term, "length": t,
            "return": ret, "mean_x_speed_mps": float(np.mean(speeds)), "gif": a.out}
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
