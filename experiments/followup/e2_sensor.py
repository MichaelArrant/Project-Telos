"""E2 (docs/plans/2026-12-24_followup_protocol.md): motor-sensor counterfactual. Frozen policies, physics
unchanged. Condition "true": normal observation. Condition "ideal_sensor": observation entries 253-269
(actuator force) replaced by gear x command, which is what an ideal motor would report.

    .venv/Scripts/python.exe experiments/followup/e2_sensor.py --workers 8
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
for p in ("experiments", "experiments/phase2"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "results/followup/e2"

POLICIES = [f"{g}{i}" for g in ("ours_s", "p3_rand_s", "p3_wide_s", "p3_ideal_s") for i in range(3)]
FCS = [float("inf"), 15.0, 10.0, 6.0, 4.0, 3.0]
SEEDS = list(range(4000, 4100))
FIRST = 253  # qpos[2:] 22 + qvel 23 + cinert 130 + cvel 78
_CACHE = {}


def episode(job):
    import gymnasium as gym
    import actuator as A
    import sweep
    from gait_analysis import load_actor
    name, fc, seed, cond = job
    if name not in _CACHE:
        _CACHE[name] = load_actor(*{**sweep.POLICIES, **sweep.P3_POLICIES}[name])
    act = _CACHE[name]
    env = gym.make("Humanoid-v5")
    filt = A.FilteredActuators(env, fc, log=True)
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    m, d = env.unwrapped.model, env.unwrapped.data
    slot = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]) - 6  # joint order in the block
    gear = m.actuator_gear[:, 0].copy()
    assert sorted(slot.tolist()) == list(range(17)) and np.array_equal(gear, A.GEAR)
    u = None
    speeds, max_err, changed = [], 0.0, 0.0
    term = trunc = False
    while not (term or trunc):
        if u is not None:
            # the true block must be gear x the torque applied in the latest substep (index, scale, timing)
            expect = np.zeros(17)
            # MuJoCo clips ctrl to its range; a saturated float32 command (0.4000000059...) is just outside it
            expect[slot] = gear * np.clip(filt.trace_a[-1], -A.CTRL_MAX, A.CTRL_MAX)
            max_err = max(max_err, float(np.abs(obs[FIRST:FIRST + 17] - expect).max()))
            ideal = np.zeros(17)
            ideal[slot] = gear * np.clip(u, -A.CTRL_MAX, A.CTRL_MAX)
            changed = max(changed, float(np.abs(obs[FIRST:FIRST + 17] - ideal).max()))
            if cond == "ideal_sensor":
                obs = obs.copy()
                obs[FIRST:FIRST + 17] = ideal
        a, _ = act(obs)
        a = a.astype(np.float32)
        u = a.astype(np.float64)
        obs, _, term, trunc, info = env.step(a)
        speeds.append(info["x_velocity"])
    env.close()
    assert max_err < 1e-9, (job, max_err)
    return {"policy": name, "fc": fc, "seed": seed, "condition": cond, "steps": len(speeds),
            "survived": bool(trunc and not term), "speed": float(np.mean(speeds)),
            "block_check_max_err": max_err, "max_true_vs_ideal_nm": changed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(p, f, s, c) for p in POLICIES for f in FCS for s in SEEDS for c in ("true", "ideal_sensor")]
    t0 = time.time()
    print(len(jobs), "episodes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(episode, jobs, chunksize=8))
    (OUT / "episodes.json").write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "episodes": res}))

    cell = {}
    for e in res:
        cell.setdefault((e["policy"], e["fc"], e["condition"]), []).append(e)
    surv = lambda c: float(np.mean([e["survived"] for e in c]))
    comb = lambda c: float(np.mean([e["survived"] and e["speed"] >= 1.0 for e in c]))
    speed = lambda c: float(np.mean([e["speed"] for e in c if e["survived"]])) if any(e["survived"] for e in c) else None
    table = []
    for p in POLICIES:
        for f in FCS:
            t, i = cell[(p, f, "true")], cell[(p, f, "ideal_sensor")]
            table.append({"policy": p, "fc": "inf" if math.isinf(f) else f"{f:g}", "survival_true": surv(t),
                          "survival_ideal_sensor": surv(i), "combined_true": comb(t), "combined_ideal_sensor": comb(i),
                          "speed_true": speed(t), "speed_ideal_sensor": speed(i)})
    identical = all(x["steps"] == y["steps"] and x["speed"] == y["speed"]
                    for p in POLICIES for x, y in zip(cell[(p, math.inf, "true")], cell[(p, math.inf, "ideal_sensor")]))
    # the "true" condition must reproduce the earlier development sweep
    dev = {}
    for path in sorted((ROOT / "results/phase3/sweep").glob("p3_*.json")) + sorted((ROOT / "results/phase3/baseline").glob("*.json")):
        for e in json.loads(path.read_text())["episodes"]:
            dev[(e["policy"], float(e["fc"]), e["seed"])] = e["survived"]
    both = [(e["survived"], dev[(e["policy"], e["fc"], e["seed"])]) for e in res
            if e["condition"] == "true" and (e["policy"], e["fc"], e["seed"]) in dev]
    checks = {"block_check_max_err": max(e["block_check_max_err"] for e in res),
              "ideal_motor_conditions_identical": identical,
              "true_condition_matches_earlier_sweep": f"{sum(a_ == b for a_, b in both)} of {len(both)}"}
    (OUT / "summary.json").write_text(json.dumps({"checks": checks, "table": table}, indent=1))
    print(json.dumps(checks, indent=1))
    for r in table:
        print(f"{r['policy']:12s} {r['fc']:>4} surv {r['survival_true']:.0%} -> {r['survival_ideal_sensor']:.0%}   "
              f"combined {r['combined_true']:.0%} -> {r['combined_ideal_sensor']:.0%}")


if __name__ == "__main__":
    main()
