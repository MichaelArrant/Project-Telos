"""Runs a frozen study: every condition x 15 policies x its start states. One JSON file per condition, so it can resume.

    python experiments/phase5/sweep.py phase4 | 5a | 5b [--minutes 100]

Each file holds the condition and, per metric, a [policy][start state] table.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import cells
import model as M
import policies
import seeds

A = M.A
STUDIES = {"phase4": (cells.study_phase4, seeds.phase4_set, "results/phase4/held_out"),
           "5a": (cells.study_5a, lambda: seeds.DEV, "results/phase5/5a"),
           "5b": (cells.study_5b, lambda: seeds.DEV, "results/phase5/5b")}
_ENV = {}


def episode(job):
    """One deterministic episode. `cond` is a Condition; returns a flat dict of numbers."""
    cond, policy, seed = job
    if cond.name not in _ENV:
        _ENV.clear()
        _ENV[cond.name] = M.make_env(cond, log=True)
    env, act = _ENV[cond.name]
    pi = policies.load(policy)
    obs, _ = M.reset(env, act, seed)
    vx, ret, ctrl, done = [], 0.0, 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(pi(obs)[0].astype(np.float32))
        vx.append(info["x_velocity"]); ret += r; ctrl += info["reward_ctrl"]
        done = term or trunc
    t = act.trace
    u, ap, q, qd = (np.array(t[k]) for k in ("u", "applied", "q", "qd"))
    err = np.abs(np.clip(u, -A.CTRL_MAX, A.CTRL_MAX) - ap) / A.CTRL_MAX
    flex, tau = np.degrees(-q), ap[:, M.KNEES] * M.KNEE_GEAR
    out = {"survived": int(trunc and not term), "steps": len(vx), "speed": np.mean(vx), "return": ret, "reward_ctrl": ctrl,
           "track_err": err.mean(), "sat_cmd": (np.abs(u) > 0.95 * A.CTRL_MAX).mean(), "sat_act": (np.abs(ap) > 0.95 * A.CTRL_MAX).mean(),
           "knee_flex_median_deg": np.median(flex), "knee_flex_p95_deg": np.quantile(flex, .95),
           "knee_torque_median_nm": np.median(np.abs(tau)), "knee_speed_p99": np.quantile(np.abs(qd), .99),
           "knee_power_peak_w": (tau * qd).max(),
           "knee_cut_fraction": act.n_cut / (2 * act.n_sub), "knee_torque_lost_fraction": act.lost / act.asked if act.asked else 0.0,
           "arm_floor_uses": act.n_floor}
    out.update({f"track_err_{g}": err[:, i].mean() for g, i in A.GROUPS.items()})
    return {k: v if isinstance(v, int) else float(f"{float(v):.6g}") for k, v in out.items()}


def run_cell(ex, cond, names, starts):
    jobs = [(cond, p, s) for p in names for s in starts]
    res = list(ex.map(episode, jobs, chunksize=max(1, len(starts) // 4)))
    n = len(starts)
    return {k: [[r[k] for r in res[i * n:(i + 1) * n]] for i in range(len(names))] for k in res[0]}


def save(path, cond, names, starts, metrics, wall):
    c = asdict(cond)
    c["omega0"] = cells.w(c["omega0"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"condition": c, "policies": names, "start_states": list(starts), "wall_s": round(wall, 1), "metrics": metrics}))
    tmp.replace(path)


def run(conds, starts, out, minutes, workers=4):
    t0 = time.time()
    todo = [c for c in conds if not (out / f"{c.name}.json").exists()]
    print(f"{len(conds) - len(todo)} of {len(conds)} conditions already done", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for c in todo:
            if time.time() - t0 > 60 * minutes:
                print("time limit, stopping between conditions", flush=True)
                return False
            t = time.time()
            m = run_cell(ex, c, policies.NAMES, starts)
            save(out / f"{c.name}.json", c, policies.NAMES, starts, m, time.time() - t)
            ok = np.array(m["survived"], bool) & (np.array(m["speed"]) >= 1.0)
            fam = " ".join(f"{f} {100 * ok[[policies.NAMES.index(f'{f}_s{s}') for s in e]].mean():.0f}%" for f, e in policies.EVALUABLE.items())
            print(f"{c.name:34s} {time.time() - t:5.0f} s  success: {fam}", flush=True)
    print("ALL DONE", flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=STUDIES); p.add_argument("--minutes", type=float, default=1e9)
    a = p.parse_args()
    conds, starts, out = STUDIES[a.study]
    sys.exit(0 if run(conds(), starts(), M.ROOT / out, a.minutes) else 3)
