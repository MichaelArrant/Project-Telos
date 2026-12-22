"""E026: is actuator saturation a cause of falls or a recovery response? And gait-quality metrics.

CPU only. Plays each final policy deterministically on development seeds 2000-2049 (CPU MuJoCo
Humanoid-v5) and records the full per-step trajectory:
  actions (17), joint positions qpos[7:] (17), joint velocities qvel[6:] (17), raw foot contacts,
  torso height, torso tilt, forward velocity.
Raw trajectories -> data/e026/<policy>.npz (not in git; on local disk). Summary -> results/stage2/falls/.

Cause vs consequence (Michael, D008 item 2). For every fall we find the *instability onset*: the last
time before termination that the torso was still in its normal band (height and tilt within the
policy's own 5-95th percentile from surviving episodes). Then compare saturation:
  (a) in the 1 s before onset          (would be elevated if saturation causes the fall)
  (b) between onset and termination    (would be elevated if saturation is a recovery response)
  (c) in time-matched windows of surviving episodes of the same policy (baseline)
Also the cross-correlation lag between saturation and tilt.

Gait quality (D008 item 5): stiff legs and vibration, quantified.
  - knee flexion range and mean knee angle (stiff-legged = small range, near-straight)
  - action high-frequency power: fraction of action spectral power above 5 Hz (control at 66.7 Hz)
  - action sign-flip rate and big-jump rate (|da| > 50% of range in one step)
  - joint velocity RMS (legs), raw foot-contact toggles per second (chatter)
  - left/right symmetry of touchdown counts; mechanical cost of transport
"""
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_analysis import POLICIES, ROOT, SCALE, load_actor  # noqa: E402

SEEDS = list(range(2000, 2050))
SAT = 0.95 * SCALE
LEG = ["right_hip_x", "right_hip_z", "right_hip_y", "right_knee",
       "left_hip_x", "left_hip_z", "left_hip_y", "left_knee"]


def rollout(env, act, seed):
    m, d = env.unwrapped.model, env.unwrapped.data
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    rf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
    lf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    obs, _ = env.reset(seed=seed)
    A, Q, V, C, Z, TILT, VX, F = [], [], [], [], [], [], [], []
    term = trunc = False
    while not (term or trunc):
        a, _ = act(obs)
        obs, r, term, trunc, info = env.step(a)
        cr = cl = 0
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for ga, gb in ((g1, g2), (g2, g1)):
                if ga == floor:
                    b = m.geom_bodyid[gb]
                    cr |= b == rf
                    cl |= b == lf
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        A.append(a); Q.append(d.qpos[7:].copy()); V.append(d.qvel[6:].copy()); C.append((cr, cl))
        Z.append(d.qpos[2]); TILT.append(np.degrees(np.arccos(np.clip(R[8], -1, 1)))); VX.append(info["x_velocity"])
        F.append(d.qfrc_actuator[6:].copy())  # joint-space actuator torque (gear applied), joint order
    f32 = lambda x: np.asarray(x, np.float32)
    return {"a": f32(A), "q": f32(Q), "v": f32(V), "c": np.asarray(C, np.int8), "z": f32(Z),
            "tilt": f32(TILT), "vx": f32(VX), "force": f32(F), "fell": bool(term)}


def fall_windows(eps, dt):
    """Onset = last time the torso was inside the band of surviving episodes before termination."""
    surv = [e for e in eps if not e["fell"]]
    falls = [e for e in eps if e["fell"]]
    if not surv:
        return None
    zs = np.concatenate([e["z"] for e in surv]); ts = np.concatenate([e["tilt"] for e in surv])
    zlo, thi = np.percentile(zs, 5), np.percentile(ts, 95)
    w1 = int(round(1.0 / dt))
    out = []
    for e in falls:
        T = len(e["z"])
        inband = (e["z"] >= zlo) & (e["tilt"] <= thi)
        idx = np.where(inband)[0]
        onset = int(idx[-1]) + 1 if len(idx) else 0
        onset = min(onset, T - 1)
        sat = (np.abs(e["a"]) > SAT).mean(1)
        pre = sat[max(0, onset - w1):onset]
        post = sat[onset:]
        # time-matched baseline: same step window in surviving episodes
        base = [((np.abs(s["a"][max(0, onset - w1):onset]) > SAT).mean()) for s in surv if len(s["a"]) > onset]
        early = sat[:max(1, onset - w1)]  # the episode's own earlier, stable part
        out.append({"T": T, "onset": onset, "fall_s": (T - onset) * dt,
                    "sat_pre1s": float(pre.mean()) if len(pre) else float("nan"),
                    "sat_post": float(post.mean()) if len(post) else float("nan"),
                    "sat_own_early": float(early.mean()),
                    "sat_matched_survivors": float(np.mean(base)) if base else float("nan")})
    return {"z_band_lo": float(zlo), "tilt_band_hi": float(thi), "falls": out}


def gait_quality(eps, jnames, dt, mass):
    surv = [e for e in eps if not e["fell"]] or eps
    ki = [jnames.index("right_knee"), jnames.index("left_knee")]
    li = [jnames.index(n) for n in LEG]
    knee = np.concatenate([np.degrees(e["q"][:, ki]) for e in surv])
    a = [e["a"] / SCALE for e in surv]
    hf = []
    for x in a:
        if len(x) < 64:
            continue
        P = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2
        f = np.fft.rfftfreq(len(x), dt)
        hf.append(P[f > 5].sum() / P.sum())
    flips = np.mean([np.mean(np.sign(x[1:]) != np.sign(x[:-1])) for x in a])
    jumps = np.mean([np.mean(np.abs(np.diff(x, axis=0)) > 1.0) for x in a])  # >50% of the [-1,1] range
    vrms = np.sqrt(np.mean(np.concatenate([e["v"][:, li] for e in surv]) ** 2))
    toggles = np.mean([np.abs(np.diff(e["c"], axis=0)).sum() / (len(e["c"]) * dt) for e in surv])
    tdR = np.mean([np.sum(np.diff(e["c"][:, 0]) == 1) for e in surv])
    tdL = np.mean([np.sum(np.diff(e["c"][:, 1]) == 1) for e in surv])
    # mechanical cost of transport: sum |tau * qdot| / (m g v)
    cot = np.mean([np.mean(np.abs(e["force"] * e["v"]).sum(1)) / (mass * 9.81 * max(np.mean(e["vx"]), 1e-3))
                   for e in surv])
    return {"knee_flex_mean_deg": float(np.mean(-knee)), "knee_range_deg": float(np.percentile(knee, 95) - np.percentile(knee, 5)),
            "action_hf_power_frac": float(np.mean(hf)), "action_sign_flip_rate": float(flips),
            "action_big_jump_rate": float(jumps), "leg_joint_vel_rms": float(vrms),
            "raw_contact_toggles_per_s": float(toggles), "touchdown_LR_ratio": float(tdL / tdR) if tdR else float("nan"),
            "mech_cost_of_transport": float(cot), "speed": float(np.mean([np.mean(e["vx"]) for e in surv])),
            "sat_frac": float(np.mean([np.mean(np.abs(e["a"]) > SAT) for e in surv]))}


def main():
    env = gym.make("Humanoid-v5")
    m = env.unwrapped.model
    names = [m.actuator(i).name for i in range(m.nu)]
    jnames = [m.joint(i).name for i in range(1, m.njnt)]
    # note: joint order differs from actuator order (abdomen_z/abdomen_y swapped), so q/v use joint names
    dt, mass = env.unwrapped.dt, float(m.body_subtreemass[1])
    raw = ROOT / "data/e026"; raw.mkdir(parents=True, exist_ok=True)
    out = {"seeds": SEEDS, "actuators": names, "joints": jnames, "dt": dt, "policies": {}}
    t0 = time.time()
    for name, (kind, path) in POLICIES.items():
        act = load_actor(kind, path)
        eps = [rollout(env, act, s) for s in SEEDS]
        np.savez_compressed(raw / f"{name}.npz", **{f"{k}_{i}": e[k] for i, e in enumerate(eps) for k in e if k != "fell"},
                            fell=np.array([e["fell"] for e in eps]))
        fw = fall_windows(eps, dt)
        gq = gait_quality(eps, jnames, dt, mass)
        out["policies"][name] = {"survival": float(np.mean([not e["fell"] for e in eps])), "gait": gq, "falls": fw}
        fl = fw["falls"] if fw else []
        g = lambda k: np.nanmean([f[k] for f in fl]) if fl else float("nan")
        print(f"{name:12s} surv {out['policies'][name]['survival']:.0%} falls {len(fl):2d} | sat pre1s {g('sat_pre1s'):.2f} "
              f"post {g('sat_post'):.2f} own-early {g('sat_own_early'):.2f} matched-surv {g('sat_matched_survivors'):.2f} "
              f"fall {g('fall_s'):.2f}s | knee {gq['knee_flex_mean_deg']:.0f}deg rng {gq['knee_range_deg']:.0f} "
              f"hf {gq['action_hf_power_frac']:.2f} flip {gq['action_sign_flip_rate']:.2f} jump {gq['action_big_jump_rate']:.3f} "
              f"vrms {gq['leg_joint_vel_rms']:.1f} tog {gq['raw_contact_toggles_per_s']:.1f} CoT {gq['mech_cost_of_transport']:.2f}",
              flush=True)
    out["wall_s"] = time.time() - t0
    p = ROOT / "results/stage2/falls/e026_summary.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p, f"({out['wall_s']:.0f}s)")


if __name__ == "__main__":
    main()
