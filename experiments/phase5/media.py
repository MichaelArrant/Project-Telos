"""Side-by-side clips of saved policies on old development start states (illustrations, not results).

    MUJOCO_GL=egl python experiments/phase5/media.py phase4 | 6hz | phase5
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cells
import model as M
import policies

FD = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans"
F1, F2 = ImageFont.truetype(FD + "-Bold.ttf", 21), ImageFont.truetype(FD + ".ttf", 17)
FPS = 1 / 0.03


def rollout(cond, policy, seed):
    env, act = M.make_env(cond)
    pi, q, v, done = policies.load(policy), [], [], False
    obs, _ = M.reset(env, act, seed)
    while not done:
        obs, _, term, trunc, info = env.step(pi(obs)[0].astype(np.float32))
        q.append(env.unwrapped.data.qpos.copy()); v.append(info["x_velocity"]); done = term or trunc
    return q, v, bool(term)


def clip(path, title, runs, seconds=15.0, width=640, height=600, banner=None):
    """runs: [(heading, second line, condition, policy, seed)]. A fallen robot freezes on its last frame."""
    m = mujoco.MjModel.from_xml_path(M.humanoid_xml())
    m.geom_size[m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE, :2] = 200
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    d, r = mujoco.MjData(m), mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = m.body("torso").id
    cam.distance, cam.elevation, cam.azimuth = 4.2, -10, 90
    data = [rollout(*x[2:]) for x in runs]
    for x, (q, v, fell) in zip(runs, data):
        print(f"  {x[0]} | {x[1]}: {'fell at' if fell else 'walked'} {len(v) * .015:.1f} s, {np.mean(v):.2f} m/s")
    path.parent.mkdir(parents=True, exist_ok=True)
    head, last = 56, [None] * len(runs)
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=None, output_params=["-crf", "23", "-pix_fmt", "yuv420p"], macro_block_size=2) as w:
        for k in range(0, int(seconds / .015), 2):
            f = Image.new("RGB", (width * len(runs), height + head + 74), "#17263a"); dr = ImageDraw.Draw(f)
            dr.text((16, 15), title, font=F1, fill="white"); dr.text((f.width - 90, 17), f"{k * .015:4.1f} s", font=F2, fill="#c9d2dc")
            if banner:
                dr.text((f.width - 110 - dr.textlength(banner, font=F2), 17), banner, font=F2, fill="#ffd166")
            for i, (x, (q, v, fell)) in enumerate(zip(runs, data)):
                if k < len(q) or last[i] is None:
                    d.qpos[:] = q[min(k, len(q) - 1)]; mujoco.mj_forward(m, d); r.update_scene(d, cam); last[i] = Image.fromarray(r.render())
                f.paste(last[i], (i * width, head))
                y = head + height + 8
                dr.text((i * width + 16, y), x[0], font=F1, fill="white"); dr.text((i * width + 16, y + 30), x[1], font=F2, fill="#c9d2dc")
                if fell and k >= len(q):
                    dr.rectangle([i * width + 16, head + 14, i * width + 190, head + 46], fill="#b3372f"); dr.text((i * width + 26, head + 19), f"fell at {len(q) * .015:.1f} s", font=F2, fill="white")
                if i: dr.line([i * width, head, i * width, f.height], fill="white", width=2)
            w.append_data(np.asarray(f))
    print("wrote", path.relative_to(M.ROOT))


def phase4():
    d15 = M.Condition("delay_15ms", delay_ms=15.0)
    v = M.ROOT / "docs/phase4/videos"
    clip(v / "delay_15ms.mp4", "Every motor command arrives 15 ms late", [
        ("Trained with ideal motors", "training seed 4, start state 3000", d15, "ideal_s4", 3000),
        ("Trained with random 3–200 Hz motors", "training seed 4, start state 3000", d15, "wide_s4", 3000)])
    clip(v / "one_slow_group_6hz.mp4", "Same policy (random 3–200 Hz, training seed 4): which joints are slow matters", [
        ("Only the arms at 6 Hz", "start state 3000", cells.slow(("arms",), 6.), "wide_s4", 3000),
        ("Only the knees at 6 Hz", "start state 3000", cells.slow(("knees",), 6.), "wide_s4", 3000)])


def compare_6hz():
    """All joints at 6 Hz. Training seed 0 and the first development start state, chosen before rendering."""
    c = cells.slow(tuple(cells.GROUPS), 6.0)
    clip(M.ROOT / "docs/phase4/videos/locomotion_6hz_comparison.mp4", "All motors at 6 Hz bandwidth", [
        ("Trained with ideal motors", "training seed 0, start state 3000", c, "ideal_s0", 3000),
        ("Trained with random 3–200 Hz motors", "training seed 0, start state 3000", c, "wide_s0", 3000)],
        banner="Representative example (one episode each), not an aggregate result")


def phase5():
    """Training seeds and conditions as in the report; start state 3000 fixed before rendering."""
    v, note = M.ROOT / "docs/phase5/videos", "Representative example, not an aggregate result"
    G = tuple(cells.GROUPS)
    clip(v / "hips_slow_vs_hips_fast_10hz.mp4", "Trained with ideal motors, seed 0", [
        ("Only the hips at 10 Hz", "start state 3000", cells.slow(("hips",), 10.), "ideal_s0", 3000),
        ("Everything except the hips at 10 Hz", "start state 3000", cells.slow(tuple(g for g in G if g != "hips"), 10.), "ideal_s0", 3000)], banner=note)
    clip(v / "one_group_vs_all_slow_6hz.mp4", "Random 3–200 Hz training, seed 4", [
        ("Only the knees at 6 Hz", "start state 3000", cells.slow(("knees",), 6.), "wide_s4", 3000),
        ("All joints at 6 Hz", "start state 3000", cells.slow(G, 6.), "wide_s4", 3000)], banner=note)
    clip(v / "linear_knees_half_torque.mp4", "Random 3–200 Hz training, seed 0", [
        ("Linear knee matched at peak torque", "50% torque, 25 rad/s, start state 3000", cells.knee("peak", .5, 25.), "wide_s0", 3000),
        ("Linear knee matched at walking angle", "50% torque, 25 rad/s, start state 3000", cells.knee("walking", .5, 25.), "wide_s0", 3000)], banner=note)


if __name__ == "__main__":
    {"phase4": phase4, "6hz": compare_6hz, "phase5": phase5}[sys.argv[1]]()
