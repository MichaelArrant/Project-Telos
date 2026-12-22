"""E028 (D010): preliminary actuator-bandwidth sweep on EXISTING trained policies, CPU only, no training.

The commanded action a_cmd (policy output, env units) passes through a first-order low-pass filter before it
reaches MuJoCo, a simple model of limited actuator bandwidth:
    a_applied[t] = a_applied[t-1] + k * (a_cmd[t] - a_applied[t-1]),   k = dt / (tau + dt),  tau = 1 / (2*pi*fc)
with control step dt = 0.015 s (Humanoid-v5: frame_skip 5 x 0.003 s); a_applied starts at 0 every episode.
fc = inf means no filter (nominal). The policy observes the true state (which includes qfrc_actuator,
i.e. the APPLIED torque), but was trained without any lag.

Dev seeds 2000-2019 only (E026 dev set). The 100 reserved validation seeds are not used.
Output: results/stage2/bandwidth/e028_bandwidth.json

    .venv/Scripts/python.exe experiments/actuator_bandwidth_prelim.py --workers 4
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

POLS = {  # name -> (kind, path) final checkpoints, same files as E026 / gait_analysis
    "jax_base_s0": ("jax", "runs/sac_jax_hum_base_s0/checkpoints/actor_3008000.pkl"),
    "jax_capreg_s0": ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"),
    "jax_cap32_s0": ("jax", "runs/sac_jax_hum_env32_lsmax0_s0/checkpoints/actor_3000000.pkl"),
    "sb3_s0": ("sb3", "runs/sac_nominal_s0_3m/final_actor.npz"),
    "sb3_s1": ("sb3", "runs/sac_nominal_s1_3m/final_actor.npz"),
}
FCS = [float("inf"), 20.0, 10.0, 6.0, 4.0, 3.0, 2.0, 1.0]
SEEDS = list(range(2000, 2020))
DT = 0.015


def episode(args):
    name, fc, seed = args
    import gymnasium as gym
    from gait_analysis import load_actor
    kind, path = POLS[name]
    act = load_actor(kind, path)
    env = gym.make("Humanoid-v5")
    k = 1.0 if not np.isfinite(fc) else DT / (1.0 / (2 * np.pi * fc) + DT)
    obs, _ = env.reset(seed=seed)
    a_app = np.zeros(env.action_space.shape, np.float32)
    xs, sat, lag_err, steps = [], [], [], 0
    term = trunc = False
    while not (term or trunc):
        a_cmd, _ = act(obs)
        a_app = a_app + k * (a_cmd - a_app)
        obs, r, term, trunc, info = env.step(a_app.astype(np.float32))
        xs.append(info["x_velocity"]); sat.append(np.mean(np.abs(a_cmd) > 0.95 * 0.4))
        lag_err.append(np.mean(np.abs(a_cmd - a_app)) / 0.4)
        steps += 1
    env.close()
    return {"policy": name, "fc": fc, "seed": seed, "survived": bool(not term), "steps": steps,
            "speed": float(np.mean(xs)), "sat": float(np.mean(sat)), "lag_err": float(np.mean(lag_err))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs = [(n, fc, s) for n in POLS for fc in FCS for s in SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(episode, jobs, chunksize=4))
    summ = {}
    for n in POLS:
        for fc in FCS:
            r = [x for x in res if x["policy"] == n and x["fc"] == fc]
            summ.setdefault(n, {})[str(fc)] = {
                "survival": float(np.mean([x["survived"] for x in r])),
                "speed": float(np.mean([x["speed"] for x in r])),
                "sat": float(np.mean([x["sat"] for x in r])),
                "lag_err": float(np.mean([x["lag_err"] for x in r])),
                "mean_len": float(np.mean([x["steps"] for x in r]))}
            s = summ[n][str(fc)]
            print(f"{n:14s} fc {fc:>5} Hz  surv {s['survival']:4.0%}  speed {s['speed']:5.2f}  sat {s['sat']:.2f}  "
                  f"lag {s['lag_err']:.3f}  len {s['mean_len']:6.0f}", flush=True)
    out = ROOT / "results/stage2/bandwidth/e028_bandwidth.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"fcs": FCS, "seeds": SEEDS, "dt": DT, "summary": summ, "episodes": res,
               "wall_s": round(time.time() - t0, 1), "workers": a.workers}, open(out, "w"), indent=1)
    print("wrote", out, "wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
