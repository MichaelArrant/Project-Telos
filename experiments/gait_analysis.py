"""E024: why do our JAX SAC policies walk slower than SB3's? CPU-only gait and reward breakdown.

Runs each final checkpoint deterministically on the 10 dev seeds (1000-1009) on CPU MuJoCo
Humanoid-v5 and logs, per step:
  * reward components (survive, forward, ctrl, contact)
  * actions: mean |a|, fraction near the bound (|a| > 0.95 * 0.4), per actuator
  * gait: foot-floor contacts -> step frequency, stride length, double-support / flight fraction
  * posture: torso height, torso pitch, lateral drift, heading
  * speed profile: mean, std, fraction of time below 0.5 m/s

Hypotheses this separates (from the literature, see docs/notes/2026-12-22_gait_speed_research.md):
  H1 reward trade-off: slower policies pay less ctrl cost (forward vs ctrl balance)
  H2 action saturation / bang-bang actions from a wide tanh-Gaussian (std growth)
  H3 a different, more conservative gait (shorter strides, more double support)
  H4 unsteady speed (stop-and-go, recoveries), not a uniformly slower walk

Usage: .venv/Scripts/python.exe experiments/gait_analysis.py [--seeds ...] [--out results/stage2/gait/e024.json]
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCALE = 0.4

POLICIES = {
    "jax_base_s0": ("jax", "runs/sac_jax_hum_base_s0/checkpoints/actor_3008000.pkl"),
    "jax_base_s1": ("jax", "runs/sac_jax_hum_base_s1/checkpoints/actor_3008000.pkl"),
    "jax_base_s2": ("jax", "runs/sac_jax_hum_base_s2/checkpoints/actor_3008000.pkl"),
    "jax_cap_s0": ("jax", "runs/sac_jax_hum_lsmax0_s0/checkpoints/actor_3008000.pkl"),
    "jax_cap_s1": ("jax", "runs/sac_jax_hum_lsmax0_s1/checkpoints/actor_3008000.pkl"),
    "jax_cap_s2": ("jax", "runs/sac_jax_hum_lsmax0_s2/checkpoints/actor_3008000.pkl"),          # E022
    "jax_cap32_s0": ("jax", "runs/sac_jax_hum_env32_lsmax0_s0/checkpoints/actor_3000000.pkl"),  # E023
    "jax_capreg_s0": ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"),  # E025
    "sb3_s0": ("sb3", "runs/sac_nominal_s0_3m/final_actor.npz"),
    "sb3_s1": ("sb3", "runs/sac_nominal_s1_3m/final_actor.npz"),
}


def load_actor(kind, path):
    """Returns act(obs) -> (action in env units, pre-tanh mean)."""
    if kind == "jax":
        with open(ROOT / path, "rb") as f:
            p = pickle.load(f)
        layers = [(np.asarray(l["W"], np.float64), np.asarray(l["b"], np.float64)) for l in p["trunk"]]
        wm, bm = np.asarray(p["mu"]["W"], np.float64), np.asarray(p["mu"]["b"], np.float64)
    else:
        d = np.load(ROOT / path)
        layers = [(d["latent_pi.0.weight"].T.astype(np.float64), d["latent_pi.0.bias"].astype(np.float64)),
                  (d["latent_pi.2.weight"].T.astype(np.float64), d["latent_pi.2.bias"].astype(np.float64))]
        wm, bm = d["mu.weight"].T.astype(np.float64), d["mu.bias"].astype(np.float64)

    nrm = p.get("obs_norm") if kind == "jax" else None  # D010 frozen obs-norm stats

    def act(obs):
        h = np.asarray(obs, np.float64)
        if nrm is not None:
            h = np.clip((h - nrm["mean"]) / np.sqrt(nrm["var"] + 1e-8), -nrm["clip"], nrm["clip"])
        for w, b in layers:
            h = np.maximum(h @ w + b, 0.0)
        mu = h @ wm + bm
        return (SCALE * np.tanh(mu)).astype(np.float32), mu
    return act


def quat_pitch_yaw(q):
    w, x, y, z = q
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return pitch, yaw


def run(env, act, seed):
    m, d = env.unwrapped.model, env.unwrapped.data
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n): n for n in ("right_foot", "left_foot")}
    dt = env.unwrapped.dt
    obs, info = env.reset(seed=seed)
    rec = {k: [] for k in ("a", "mu", "vx", "z", "pitch", "yaw", "y", "cR", "cL", "tilt",
                           "r_survive", "r_forward", "r_ctrl", "r_contact")}
    term = trunc = False
    while not (term or trunc):
        a, mu = act(obs)
        obs, r, term, trunc, info = env.step(a)
        rec["a"].append(a); rec["mu"].append(mu)
        rec["vx"].append(info["x_velocity"]); rec["y"].append(info["y_position"])
        rec["z"].append(d.qpos[2]); p, yw = quat_pitch_yaw(d.qpos[3:7]); rec["pitch"].append(p); rec["yaw"].append(yw)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[3:7]); rec["tilt"].append(np.degrees(np.arccos(np.clip(R[8], -1, 1))))
        c = {n: 0 for n in feet.values()}
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for ga, gb in ((g1, g2), (g2, g1)):
                if ga == floor and m.geom_bodyid[gb] in feet:
                    c[feet[m.geom_bodyid[gb]]] = 1
        rec["cR"].append(c["right_foot"]); rec["cL"].append(c["left_foot"])
        for k in ("survive", "forward", "ctrl", "contact"):
            rec["r_" + k].append(info["reward_" + k])
    rec = {k: np.asarray(v) for k, v in rec.items()}
    T = len(rec["vx"])
    a = rec["a"]
    # debounce contact flicker: a foot state counts only after it holds for >= 3 steps (45 ms)
    for f in ("cR", "cL"):
        raw, st, out_, run_ = rec[f], rec[f][0], [], 0
        for i, v in enumerate(raw):
            run_ = run_ + 1 if (i and v == raw[i - 1]) else 1
            if run_ >= 3:
                st = v
            out_.append(st)
        rec[f] = np.asarray(out_)
    td = sum(int(np.sum(np.diff(rec[f]) == 1)) for f in ("cR", "cL"))
    both = rec["cR"] & rec["cL"]
    none_ = (1 - rec["cR"]) & (1 - rec["cL"])
    dist = float(np.sum(rec["vx"]) * dt)
    return {
        "seed": seed, "steps": T, "survived": bool(trunc and not term),
        "speed": float(np.mean(rec["vx"])), "speed_std": float(np.std(rec["vx"])),
        "frac_slow": float(np.mean(rec["vx"] < 0.5)),
        "r_per_step": {k: float(np.mean(rec["r_" + k])) for k in ("survive", "forward", "ctrl", "contact")},
        "abs_a": float(np.mean(np.abs(a))) / SCALE,
        "sat_frac": float(np.mean(np.abs(a) > 0.95 * SCALE)),
        "sat_per_act": (np.mean(np.abs(a) > 0.95 * SCALE, axis=0)).tolist(),
        "abs_a_per_act": (np.mean(np.abs(a), axis=0) / SCALE).tolist(),
        "abs_mu": float(np.mean(np.abs(rec["mu"]))),
        "action_jerk": float(np.mean(np.abs(np.diff(a, axis=0)))) / SCALE if T > 1 else 0.0,
        "step_freq_hz": td / (T * dt),
        "stride_m": dist / td if td else float("nan"),
        "double_support": float(np.mean(both)), "flight": float(np.mean(none_)),
        "torso_z": float(np.mean(rec["z"])), "tilt_deg": float(np.mean(rec["tilt"])), "pitch_deg": float(np.degrees(np.mean(rec["pitch"]))),
        "abs_yaw_deg": float(np.degrees(np.mean(np.abs(rec["yaw"])))),
        "y_drift_m": float(abs(rec["y"][-1] - rec["y"][0])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1000, 1010)))
    ap.add_argument("--out", default="results/stage2/gait/e024_gait.json")
    a = ap.parse_args()
    env = gym.make("Humanoid-v5")
    names = [env.unwrapped.model.actuator(i).name for i in range(env.unwrapped.model.nu)]
    out = {"actuators": names, "seeds": a.seeds, "policies": {}}
    t0 = time.time()
    for name, (kind, path) in POLICIES.items():
        act = load_actor(kind, path)
        eps = [run(env, act, s) for s in a.seeds]
        keys = [k for k in eps[0] if isinstance(eps[0][k], (int, float)) and k not in ("seed",)]
        summ = {k: float(np.nanmean([e[k] for e in eps])) for k in keys}
        summ["survival"] = float(np.mean([e["survived"] for e in eps]))
        summ["r_per_step"] = {k: float(np.mean([e["r_per_step"][k] for e in eps])) for k in eps[0]["r_per_step"]}
        summ["sat_per_act"] = np.mean([e["sat_per_act"] for e in eps], axis=0).tolist()
        summ["abs_a_per_act"] = np.mean([e["abs_a_per_act"] for e in eps], axis=0).tolist()
        out["policies"][name] = {"path": path, "summary": summ, "episodes": eps}
        s = summ
        print(f"{name:12s} surv {s['survival']:.0%} v {s['speed']:.2f}±{s['speed_std']:.2f} slow {s['frac_slow']:.0%} "
              f"|a| {s['abs_a']:.2f} sat {s['sat_frac']:.0%} |mu| {s['abs_mu']:.2f} jerk {s['action_jerk']:.3f} "
              f"f {s['step_freq_hz']:.2f}Hz stride {s['stride_m']:.2f}m dbl {s['double_support']:.0%} fly {s['flight']:.0%} "
              f"z {s['torso_z']:.2f} tilt {s['tilt_deg']:.0f} "
              f"r: fwd {s['r_per_step']['forward']:.2f} ctrl {s['r_per_step']['ctrl']:.3f}", flush=True)
    out["wall_time_s"] = time.time() - t0
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p, f"({out['wall_time_s']:.0f}s)")


if __name__ == "__main__":
    main()
