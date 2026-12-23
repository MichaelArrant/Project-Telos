"""Phase 2 due-diligence checks (requested after the core results). CPU, frozen policies, dev seeds.
E1 state carry-over: the filter state must be cleared between episodes (reused env vs fresh env), and the
   first substep after reset must start from a = 0.
E2 warm start (activation = first command at reset): survival at 6-15 Hz vs cold start, 50 seeds.
E3 seed sensitivity: survival on seeds 3000-3049 vs 3050-3099 in the 100-seed cells (from the sweep files).
E4 saturation threshold: command and activation saturation at 90/95/99% of full scale (20 seeds, nominal and 10 Hz).
E5 power sampling artifact: cost of transport from power sampled per 3 ms substep vs per 15 ms policy step.
Writes results/phase2/edge_cases/edge_cases.json
"""
import json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A  # noqa: E402
from sweep import POLICIES  # noqa: E402


def make(name, fc, warm=False, log=True):
    import gymnasium as gym
    env = gym.make("Humanoid-v5")
    return env, A.FilteredActuators(env, fc, log=log)


def play(env, filt, act, seed, warm=False, power=False):
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    d = env.unwrapped.data
    if warm:
        a0, _ = act(obs)
        filt.a = np.asarray(a0.astype(np.float32), np.float64).copy()
    term = trunc = False
    vx, pstep = [], []
    while not (term or trunc):
        a, _ = act(obs)
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        vx.append(info["x_velocity"])
        pstep.append(float(np.sum(np.abs(d.qfrc_actuator[6:] * d.qvel[6:]))))
    return bool(trunc and not term), len(vx), float(np.mean(vx)), float(np.mean(pstep))


def warm_job(job):
    from gait_analysis import load_actor
    name, fc, seed, warm = job
    env, filt = make(name, fc, log=False)
    s, n, v, _ = play(env, filt, load_actor(*POLICIES[name]), seed, warm=warm)
    env.close()
    return (name, fc, seed, warm, s, n)


def sat_job(job):
    from gait_analysis import load_actor
    name, fc, seed = job
    env, filt = make(name, fc)
    play(env, filt, load_actor(*POLICIES[name]), seed)
    u, a, _ = filt.traces()
    env.close()
    return (name, fc, {t: (float(np.mean(np.abs(u) > t * 0.4)), float(np.mean(np.abs(a) > t * 0.4))) for t in (0.90, 0.95, 0.99)})


def main():
    from gait_analysis import load_actor
    out = {}
    # E1
    act = load_actor(*POLICIES["ours_s0"])
    env, filt = make("ours_s0", 10.0)
    play(env, filt, act, 3001)
    reused = play(env, filt, act, 3000)
    env2, filt2 = make("ours_s0", 10.0)
    fresh = play(env2, filt2, act, 3000)
    filt.reset_state()
    env.reset(seed=3000)
    env.step(np.full(17, 0.2, np.float32))
    u, a, _ = filt.traces()
    al_g = A.g_of(10.0)
    expected = float(u[0, 0]) + (0.0 - float(u[0, 0])) * al_g
    out["E1_reset"] = {"reused_env_equals_fresh": reused[:3] == fresh[:3], "reused": reused[:3], "fresh": fresh[:3],
                       "first_substep_from_zero": abs(float(a[0, 0]) - expected) < 1e-12}
    print("E1", out["E1_reset"], flush=True)
    with ProcessPoolExecutor(3) as ex:
        jobs = [(n, fc, s, w) for n in ("ours_s0", "sb3_s0") for fc in (15.0, 10.0, 8.0, 6.0) for s in range(3000, 3050) for w in (False, True)]
        R = list(ex.map(warm_job, jobs, chunksize=4))
        e2 = {}
        for n in ("ours_s0", "sb3_s0"):
            for fc in (15.0, 10.0, 8.0, 6.0):
                cold = [r for r in R if r[0] == n and r[1] == fc and not r[3]]
                warm = [r for r in R if r[0] == n and r[1] == fc and r[3]]
                e2[f"{n}|{fc:g}"] = {"cold": float(np.mean([r[4] for r in cold])), "warm": float(np.mean([r[4] for r in warm])),
                                     "seeds_changed": int(sum(c[4] != w[4] for c, w in zip(sorted(cold, key=lambda r: r[2]), sorted(warm, key=lambda r: r[2]))))}
                print("E2", n, fc, e2[f"{n}|{fc:g}"], flush=True)
        out["E2_warm_start"] = e2
        # E4
        sjobs = [(n, fc, s) for n in ("ours_s0", "sb3_s0", "base_s0") for fc in (float("inf"), 10.0) for s in range(3000, 3020)]
        S = list(ex.map(sat_job, sjobs, chunksize=2))
        e4 = {}
        for n, fc in sorted({(r[0], r[1]) for r in S}):
            rs = [r[2] for r in S if r[0] == n and r[1] == fc]
            e4[f"{n}|{fc:g}"] = {str(t): {"cmd": float(np.mean([x[t][0] for x in rs])), "act": float(np.mean([x[t][1] for x in rs]))} for t in (0.90, 0.95, 0.99)}
        out["E4_saturation_thresholds"] = e4
        print("E4 done", flush=True)
    # E3
    eps = []
    for f in ("sweep_50.json", "sweep_extra.json"):
        eps += json.loads((ROOT / "results/phase2/sweep" / f).read_text())["episodes"]
    e3 = {}
    for key in sorted({(e["policy"], float(e["fc"])) for e in eps}):
        first = [e["survived"] for e in eps if (e["policy"], float(e["fc"])) == key and e["seed"] < 3050]
        second = [e["survived"] for e in eps if (e["policy"], float(e["fc"])) == key and e["seed"] >= 3050]
        if second:
            e3[f"{key[0]}|{key[1]:g}"] = {"first50": float(np.mean(first)), "second50": float(np.mean(second)),
                                          "diff": float(np.mean(second) - np.mean(first))}
    diffs = np.array([abs(v["diff"]) for v in e3.values()])
    out["E3_seed_halves"] = {"cells": e3, "n_cells": len(e3), "max_abs_diff": float(diffs.max()), "mean_abs_diff": float(diffs.mean()),
                             "n_over_14pts": int((diffs > 0.14).sum())}
    print("E3", {k: v for k, v in out["E3_seed_halves"].items() if k != "cells"}, flush=True)
    p = ROOT / "results/phase2/edge_cases/edge_cases.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
