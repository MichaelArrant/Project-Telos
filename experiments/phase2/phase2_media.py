"""Phase 2 media: representative successful and failed episodes under limited actuator bandwidth
(D012 condition 11). Uses the verified filter (experiments/phase2/actuator.py, mode "mean"), CPU sim.
Outputs: docs/phase2/videos/*.mp4, docs/phase2/figures/p2_fall_filmstrip_10hz.png, docs/phase2/media_manifest.json
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A  # noqa: E402
from gait_analysis import load_actor  # noqa: E402
from phase1_media import DT, camera, frame, label, scene, writer  # noqa: E402

VID, FIG = ROOT / "docs/phase2/videos", ROOT / "docs/phase2/figures"
S0 = ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl")


def rollout(pol, seed, fc):
    act = load_actor(*pol)
    env = gym.make("Humanoid-v5")
    filt = A.FilteredActuators(env, fc)
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    q, v = [env.unwrapped.data.qpos.copy()], []
    while True:
        a, _ = act(obs)
        obs, _, term, trunc, info = env.step(a.astype(np.float32))
        q.append(env.unwrapped.data.qpos.copy()); v.append(info["x_velocity"])
        if term or trunc:
            break
    env.close()
    return q, {"seed": seed, "fc": fc, "survived": bool(not term), "steps": len(v), "fall_time_s": len(v) * DT if term else None,
               "speed": float(np.mean(v))}


def grid_video(path, runs, titles, m, d, size=(360, 640), extra_s=2.0):
    cam = camera(m, dist=4.0)
    longest_fall = max((len(q) for q, i in runs if not i["survived"]), default=0)
    n = max(len(q) for q, _ in runs)
    with mujoco.Renderer(m, *size) as r:
        w = writer(path)
        for k in range(0, n, 2):
            tiles = []
            for (q, info), t in zip(runs, titles):
                j = min(k, len(q) - 1)
                fell = (not info["survived"]) and k >= len(q) - 1
                tiles.append(np.asarray(label(frame(r, m, d, q[j], cam), t, f"t = {j * DT:4.1f} s",
                                              f"FELL at {info['fall_time_s']:.1f} s" if fell else None)))
            if len(tiles) == 4:
                img = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            else:
                img = np.hstack(tiles)
            w.append_data(img)
        w.close()


def main():
    VID.mkdir(parents=True, exist_ok=True)
    m, d = scene()
    man = {}
    sw = json.loads((ROOT / "results/phase2/sweep/sweep_50.json").read_text())["episodes"]

    # 1. bandwidth ladder, same start state
    seed = 3000
    runs = [rollout(S0, seed, fc) for fc in (float("inf"), 20.0, 10.0, 6.0)]
    titles = ["Nominal actuators", "Actuators limited to 20 Hz", "10 Hz", "6 Hz"]
    grid_video(VID / "ladder_ref_policy_seed3000.mp4", runs, titles, m, d)
    man["ladder_ref_policy_seed3000.mp4"] = [i for _, i in runs]

    # 2. same cutoff (10 Hz), one success and one mid-walk failure, from the sweep
    c10 = [e for e in sw if e["policy"] == "ours_s0" and float(e["fc"]) == 10.0]
    ok = next(e for e in c10 if e["survived"])
    falls = sorted([e for e in c10 if not e["survived"]], key=lambda e: abs(e["fall_time_s"] - 5.4))
    bad = falls[0]
    runs = [rollout(S0, ok["seed"], 10.0), rollout(S0, bad["seed"], 10.0)]
    grid_video(VID / "same_10hz_success_vs_failure.mp4", runs,
               [f"10 Hz, start state {ok['seed']}: walks", f"10 Hz, start state {bad['seed']}: falls"], m, d)
    man["same_10hz_success_vs_failure.mp4"] = [i for _, i in runs]

    # 3. filmstrip of that failure: 8 frames over the last 1.4 s
    q, info = runs[1]
    cam = camera(m, dist=3.6)
    idx = np.linspace(len(q) - 1 - int(1.4 / DT), len(q) - 1, 8).astype(int)
    with mujoco.Renderer(m, 360, 260) as r:
        tiles = [np.asarray(label(frame(r, m, d, q[i], cam), f"{(i - len(q) + 1) * DT:+.2f} s")) for i in idx]
    Image.fromarray(np.hstack(tiles)).save(FIG / "p2_fall_filmstrip_10hz.png")
    man["p2_fall_filmstrip_10hz.png"] = {"seed": bad["seed"], "fc": 10.0, "frames_s_before_fall": [round((i - len(q) + 1) * DT, 3) for i in idx]}
    (ROOT / "docs/phase2/media_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
