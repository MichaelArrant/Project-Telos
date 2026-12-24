"""Phase 2, Stage 2B: zero-shot bandwidth sweep of the six frozen policies on CPU Gymnasium Humanoid-v5.

Each episode: deterministic policy, actuator filter at cutoff fc (experiments/phase2/actuator.py, mode "mean"),
activation starts at 0, original reward. Metrics per episode are written to JSON; traces are not stored
(every episode is deterministic and can be re-run exactly for Stage 2C).

Seeds: Phase 2 development seeds 3000-3099 (3000-3049 first; 3050-3099 added by the predeclared rule
in docs/phase2/STAGE2B_PROTOCOL.md). These seeds were never used in Phase 1.

    .venv/Scripts/python.exe experiments/phase2/sweep.py --policies all --fcs all --seeds 3000-3049 --out FILE
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/phase2"))

POLICIES = {  # frozen final checkpoints (D012 condition 6)
    "ours_s0": ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl"),
    "ours_s1": ("jax", "runs/sac_jax_hum_lsmax0_mreg_s1/checkpoints/actor_3008000.pkl"),
    "ours_s2": ("jax", "runs/sac_jax_hum_lsmax0_mreg_s2/checkpoints/actor_3008000.pkl"),
    "sb3_s0": ("sb3", "runs/sac_nominal_s0_3m/final_actor.npz"),
    "sb3_s1": ("sb3", "runs/sac_nominal_s1_3m/final_actor.npz"),
    "base_s0": ("jax", "runs/sac_jax_hum_base_s0/checkpoints/actor_3008000.pkl"),  # Phase 1 run without the fixes
}
# Phase 3 (D013) policies, final checkpoints. Kept out of "all", which stays the six Phase 2 policies.
P3_POLICIES = {n: ("jax", f"runs/{r}/checkpoints/actor_3008000.pkl") for n, r in (
    ("p3_fc10_s0", "p3a_fc10_s0"), ("p3_fc6_s0", "p3a_fc6_s0"), ("p3_fc3_s0", "p3a_fc3_s0"), ("p3_rand_s0", "p3b_rand3to30_s0"),
    ("p3_wide_s0", "p3c_wide3to200_s0"), ("p3_rand_s1", "p3b_rand3to30_s1"), ("p3_wide_s1", "p3c_wide3to200_s1"),
    ("p3_fc6_s1", "p3a_fc6_s1"), ("p3_wide_s2", "p3c_wide3to200_s2"), ("p3_rand_s2", "p3b_rand3to30_s2"),
    ("p3_ideal_s0", "p3d_wideideal_s0"), ("p3_ideal_s1", "p3d_wideideal_s1"), ("p3_ideal_s2", "p3d_wideideal_s2"))}

FCS = [float("inf"), 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2]
MASS_G = None
_ACT_CACHE = {}


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def hf_share(x, f_cut, dt):
    """Share of the signal power (mean removed) above f_cut, per actuator, averaged. x: (T, 17)."""
    if x.shape[0] < 32 or f_cut >= 0.5 / dt:
        return None
    X = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(x.shape[0], dt)
    tot = X[1:].sum(0)
    ok = tot > 0
    if not ok.any():
        return None
    return float(np.mean(X[f > f_cut].sum(0)[ok] / tot[ok]))


def episode(job):
    import gymnasium as gym
    import mujoco
    import actuator as A
    from gait_analysis import load_actor
    name, fc, seed = job
    if name not in _ACT_CACHE:
        _ACT_CACHE[name] = load_actor(*{**POLICIES, **P3_POLICIES}[name])
    act = _ACT_CACHE[name]
    env = gym.make("Humanoid-v5")
    filt = A.FilteredActuators(env, fc, log=True)
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    m, d = env.unwrapped.model, env.unwrapped.data
    mass = float(m.body_mass.sum())
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("right_foot", "left_foot")}
    U, VX, Z, POW, RET, CTRL, CONTACT = [], [], [], [], 0.0, 0.0, []
    term = trunc = False
    while not (term or trunc):
        a_cmd, _ = act(obs)
        a_cmd = a_cmd.astype(np.float32)
        obs, r, term, trunc, info = env.step(a_cmd)
        U.append(a_cmd); VX.append(info["x_velocity"]); Z.append(d.qpos[2])
        POW.append(float(np.sum(np.abs(d.qfrc_actuator[6:] * d.qvel[6:]))))
        RET += r; CTRL += info["reward_ctrl"]
        nc = 0
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 == floor and m.geom_bodyid[g2] in feet) or (g2 == floor and m.geom_bodyid[g1] in feet):
                nc += 1
        CONTACT.append(nc > 0)
    u_sub, a_sub, f_sub = filt.traces()
    env.close()
    U, VX = np.array(U, np.float64), np.array(VX)
    T, dt = len(VX), 0.015
    err = np.abs(u_sub - a_sub) / A.CTRL_MAX
    grp_err = {g: float(err[:, idx].mean()) for g, idx in A.GROUPS.items()}
    sat_cmd = float(np.mean(np.abs(u_sub) > 0.95 * A.CTRL_MAX))
    sat_act = float(np.mean(np.abs(a_sub) > 0.95 * A.CTRL_MAX))
    speed = float(VX.mean())
    cot = float(np.mean(POW) / (mass * 9.81 * speed)) if speed > 0.1 else None
    fcut = fc if math.isfinite(fc) else None
    return {
        "policy": name, "fc": fc, "seed": seed, "steps": T, "survived": bool(trunc and not term),
        "fall_time_s": T * dt if term else None, "speed": speed, "distance_m": float(VX.sum() * dt),
        "return": float(RET), "reward_ctrl": float(CTRL),
        "track_err": float(err.mean()), "track_err_group": grp_err,
        "track_err_last1s": float(err[-int(1 / 0.003):].mean()),
        "sat_cmd": sat_cmd, "sat_act": sat_act,
        "sat_cmd_last1s": float(np.mean(np.abs(u_sub[-333:]) > 0.95 * A.CTRL_MAX)),
        "cot": cot, "mech_power_w": float(np.mean(POW)),
        "cmd_hf_share_above_fc": hf_share(U, fcut, dt) if fcut else None,
        "cmd_hf_share_above_5hz": hf_share(U, 5.0, dt),
        "cmd_jerk": float(np.mean(np.abs(np.diff(U, axis=0)))) / A.CTRL_MAX if T > 1 else 0.0,
        "foot_contact_frac": float(np.mean(CONTACT)),
        "torso_z_mean": float(np.mean(Z)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="all")
    p.add_argument("--fcs", default="all")
    p.add_argument("--seeds", default="3000-3049")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cells", help="JSON list of [policy, fc] cells (from analyze_sweep.py --rule); overrides --policies/--fcs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pols = list(POLICIES) if a.policies == "all" else a.policies.split(",")
    POLICIES.update(P3_POLICIES)
    fcs = FCS if a.fcs == "all" else [float(x) for x in a.fcs.split(",")]
    seeds = parse_seeds(a.seeds)
    if a.cells:
        cells = [(c[0], float(c[1])) for c in json.loads(Path(a.cells).read_text())]
        jobs = [(n, fc, s) for n, fc in cells for s in seeds]
        pols = sorted({c[0] for c in cells}, key=list({**POLICIES, **P3_POLICIES}).index)
        POLICIES.update(P3_POLICIES)
        fcs = [f for f in FCS if any(c[1] == f for c in cells)]
    else:
        jobs = [(n, fc, s) for n in pols for fc in fcs for s in seeds]
    t0 = time.time()
    print(f"{len(jobs)} episodes on {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(episode, jobs, chunksize=8))
    wall = time.time() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"policies": {n: POLICIES[n] for n in pols}, "fcs": fcs, "seeds": seeds,
                               "mode": "mean", "activation_init": 0.0, "simulator": "CPU Gymnasium Humanoid-v5",
                               "wall_s": round(wall, 1), "workers": a.workers, "episodes": res}, indent=0))
    for n in pols:
        for fc in fcs:
            r = [x for x in res if x["policy"] == n and x["fc"] == fc]
            if not r:
                continue
            print(f"{n:8s} fc {fc:>5} surv {np.mean([x['survived'] for x in r]):4.0%} "
                  f"speed {np.mean([x['speed'] for x in r]):5.2f}", flush=True)
    print(f"wrote {out}  wall {wall:.0f} s")


if __name__ == "__main__":
    main()
