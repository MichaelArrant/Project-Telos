"""Render a saved qpos trajectory (.npz with qpos, dt) to a GIF with a torso-tracking camera.

Usage:
    python experiments/render_trajectory.py --xml MODEL.xml --traj traj.npz --out video.gif [--every 3]
"""
import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", required=True)
    p.add_argument("--traj", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=3, help="render every Nth env step")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=320)
    a = p.parse_args()

    m = mujoco.MjModel.from_xml_path(a.xml)
    d = mujoco.MjData(m)
    # Planes are infinite for physics but drawn with their finite size; enlarge them so a
    # fast walker doesn't appear to leave the floor in the video (visual only).
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_size[g, :2] = 200.0
    t = np.load(a.traj)
    qpos, dt = t["qpos"], float(t["dt"])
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
    imageio.mimsave(a.out, frames, duration=dt * a.every * 1000, loop=0)
    print(f"wrote {a.out}: {len(frames)} frames, real-time playback")


if __name__ == "__main__":
    main()
