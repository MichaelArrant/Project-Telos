"""E4 (docs/plans/2026-12-24_followup_protocol.md): command saturation before instability onset, fallers vs
survivors inside the same policy and bandwidth, same elapsed-time windows. CPU re-runs with per-step traces.

    .venv/Scripts/python.exe experiments/followup/e4_saturation.py --workers 8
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
OUT = ROOT / "results/followup/e4"
GROUPS = {"ideal motors": "ours_s", "random 3-200 Hz": "p3_wide_s", "3-200 Hz + 25% ideal": "p3_ideal_s"}
SEEDS = list(range(4000, 4100))
W = 67  # 1 s of 15 ms policy steps
_CACHE = {}


def episode(job):
    import gymnasium as gym
    import actuator as A
    import sweep
    from gait_analysis import load_actor
    name, fc, seed = job
    if name not in _CACHE:
        _CACHE[name] = load_actor(*{**sweep.POLICIES, **sweep.P3_POLICIES}[name])
    act = _CACHE[name]
    env = gym.make("Humanoid-v5")
    filt = A.FilteredActuators(env, fc, log=False)
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    d = env.unwrapped.data
    sat, z, tilt = [], [], []
    term = trunc = False
    while not (term or trunc):
        a, _ = act(obs)
        a = a.astype(np.float32)
        obs, _, term, trunc, _ = env.step(a)
        sat.append(np.mean(np.abs(a) > 0.95 * A.CTRL_MAX))
        z.append(d.qpos[2])
        x, y = d.qpos[4], d.qpos[5]
        tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))))
    env.close()
    return name, fc, seed, bool(trunc and not term), np.array(sat), np.array(z), np.array(tilt)


def analyse(cell):
    """cell: list of episodes of one policy at one bandwidth."""
    surv = [e for e in cell if e[3]]
    fall = [e for e in cell if not e[3]]
    if not surv or not fall:
        return None
    zlo = np.percentile(np.concatenate([e[5] for e in surv]), 1)
    thi = np.percentile(np.concatenate([e[6] for e in surv]), 99)
    SS = np.stack([e[4] for e in surv])  # all survivors have the full length
    res = {"n_fallers": len(fall), "n_survivors": len(surv), "z_lo_m": float(zlo), "tilt_hi_deg": float(thi)}
    pairs = {"pre_1_to_2s": [], "pre_0_to_1s": [], "last_1s": []}
    lead = []
    for e in fall:
        sat, z, tilt = e[4], e[5], e[6]
        T = len(sat)
        bad = (z < zlo) | (tilt > thi)
        good = np.flatnonzero(~bad)
        onset = int(good[-1]) + 1 if len(good) else 0
        lead.append((T - onset) * 0.015)
        for key, lo, hi in (("pre_1_to_2s", onset - 2 * W, onset - W), ("pre_0_to_1s", onset - W, onset),
                            ("last_1s", T - W, T)):
            if lo >= 0 and hi <= SS.shape[1]:
                pairs[key].append((float(sat[lo:hi].mean()), float(SS[:, lo:hi].mean())))
    res["median_onset_before_termination_s"] = float(np.median(lead))
    for key, v in pairs.items():
        res[key] = {"n": len(v), "fallers": float(np.mean([a for a, _ in v])) if v else None,
                    "survivors_same_time": float(np.mean([b for _, b in v])) if v else None}
    res["qualifies"] = len(surv) >= 10 and res["pre_0_to_1s"]["n"] >= 10
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    val = json.loads((ROOT / "results/phase3/validation/summary.json").read_text())
    cells = [(f"{pre}{i}", float(f)) for pre in GROUPS.values() for i in range(3)
             for f, s in val[f"{pre}{i}"]["survival_by_fc"].items() if 0.10 <= s <= 0.90]
    jobs = [(p, f, s) for p, f in cells for s in SEEDS]
    t0 = time.time()
    print(len(cells), "cells,", len(jobs), "episodes", flush=True)
    by = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(episode, jobs, chunksize=8):
            by.setdefault((r[0], r[1]), []).append(r)
    rows = []
    for (p, f) in cells:
        r = analyse(by[(p, f)])
        rows.append({"policy": p, "fc": f, **(r or {"qualifies": False})})
    verdict = {}
    for g, pre in GROUPS.items():
        q = [r for r in rows if r["policy"].startswith(pre) and r["qualifies"]]
        higher = [r["pre_0_to_1s"]["fallers"] > r["pre_0_to_1s"]["survivors_same_time"] for r in q]
        diff = [r["pre_0_to_1s"]["fallers"] - r["pre_0_to_1s"]["survivors_same_time"] for r in q]
        verdict[g] = {"qualifying_cells": len(q), "fallers_higher": int(sum(higher)),
                      "mean_difference_points": float(np.mean(diff) * 100) if diff else None,
                      "precedes_instability": bool(q) and float(np.mean(higher)) >= 0.8}
    (OUT / "summary.json").write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "verdict": verdict,
                                                  "cells": rows}, indent=1))
    print(json.dumps(verdict, indent=1))
    for r in rows:
        if r["qualifies"]:
            f = lambda k: f"{r[k]['fallers']:.0%}/{r[k]['survivors_same_time']:.0%}" if r[k]["n"] else "-"
            print(f"{r['policy']:12s} {r['fc']:>4g} fall {r['n_fallers']:3d} surv {r['n_survivors']:3d} "
                  f"pre2 {f('pre_1_to_2s')} pre1 {f('pre_0_to_1s')} last {f('last_1s')}")
        else:
            print(f"{r['policy']:12s} {r['fc']:>4g} too few: fallers {r.get('n_fallers')} survivors {r.get('n_survivors')}")


if __name__ == "__main__":
    main()
