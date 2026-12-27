"""Targeted time-step check (protocol Amendment 3): do Phase 5's comparisons change when physics runs at 0.3 ms instead of 3 ms?

    python experiments/phase5/timestep_check.py selftest | time | run | analyze

Same frozen policies, start states, 15 ms decisions and 15 s episodes at both steps. At 0.3 ms the motor lag and the knee
limit are updated every 0.3 ms too. Rules are fixed in Amendment 3; `analyze` applies them.
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import mujoco

import cells
import model as M
import policies
import sweep

OUT = M.ROOT / "results/phase5/timestep_check"
STARTS = list(range(3000, 3100))                  # Phase 2 development start states, not those of the sweeps
NAMES = [f"{f}_s{s}" for f in policies.RUNS for s in policies.EVALUABLE[f]]
G = tuple(cells.GROUPS)
REF = M.Condition("ideal")
# "a mechanically constrained knee" (three knees, so they can be ranked), and one combined system of the final test
STUDY_A = [cells.slow(G, 10.), cells.slow(("hips",), 10.), cells.slow(("abdomen",), 6.)]
KNEES = [cells.knee(g, .75, 15.) for g in M.GEOMETRIES]
STUDY_B = KNEES + [cells.knee("peak", 1., 25., cells.MIXED, "_mixed")]
CONDS = [REF] + STUDY_A + STUDY_B
STEPS = {"3ms": 1, "0.3ms": 10}


def install(cond, finer):
    env, act = M.make_env(cond, log=True)
    u = env.unwrapped
    u.model.opt.timestep /= finer
    u.frame_skip *= finer
    h = u.model.opt.timestep
    act.alpha = np.array([M.A.alpha_of(f, h) for f in cond.fc_vector()])
    act.g = np.array([M.A.g_of(f, h) for f in cond.fc_vector()])
    assert abs(u.dt - 0.015) < 1e-12
    if finer > 1:
        u._step_mujoco_simulation = lambda ctrl, n: fine_step(act, ctrl, n, finer)
    return env, act


def knee_torque(k, want, q, qd):
    """Same limit as model.Knee.apply, for one knee in plain Python (4 times faster; `selftest` compares them)."""
    if k.geometry == "rotary":
        r, fl = M.B_CRANK, False
    else:
        th = M.PHI0 - q
        r = M.B_CRANK * M.D_PIVOT * math.sin(th) / math.sqrt(M.B_CRANK**2 + M.D_PIVOT**2 - 2 * M.B_CRANK * M.D_PIVOT * math.cos(th))
        fl = r < M.R_FLOOR
        r = max(r, M.R_FLOOR)
    t, x = k.tau_ref * (r / k.r_ref), -r * qd / k.v0
    lo = -t * min(max((1 - x) / (1 - M.KAPPA), 0.), 1.)
    hi = t * min(max((1 + x) / (1 - M.KAPPA), 0.), 1.)
    return min(max(want, lo), hi), fl


def fine_step(act, ctrl, n, every):
    """MixedActuators._step for a finer time step: same order and formulas; the log keeps one step in `every`."""
    m, d, tr, k = act.u.model, act.u.data, act.trace, act.knee
    c = np.asarray(ctrl, float)
    lag = not act.ideal.all()
    base = np.clip(c, -M.A.CTRL_MAX, M.A.CTRL_MAX)
    for i in range(n):
        if lag:
            applied = np.where(act.ideal, c, c + (act.a - c) * act.g)
            act.a = np.where(act.ideal, c, act.a + act.alpha * (c - act.a))
            np.clip(applied, -M.A.CTRL_MAX, M.A.CTRL_MAX, out=applied)
        else:
            applied = base.copy()
        if k is not None:
            for j, qa, va in zip(M.KNEES, act.qadr, act.vadr):
                want = float(applied[j]) * M.KNEE_GEAR
                got, fl = knee_torque(k, want, float(d.qpos[qa]), float(d.qvel[va]))
                if got != want:
                    applied[j] = got / M.KNEE_GEAR
                    act.n_cut += 1
                act.n_floor += fl; act.lost += abs(want - got); act.asked += abs(want)
        d.ctrl[:] = applied
        if i % every == 0:
            tr["q"].append(d.qpos[act.qadr].copy()); tr["qd"].append(d.qvel[act.vadr].copy()); tr["u"].append(c.copy()); tr["applied"].append(applied)
        mujoco.mj_step(m, d)
    act.n_sub += n
    d.ctrl[:] = c
    mujoco.mj_rnePostConstraint(m, d)


def episode(job):
    cond, step, policy, seed = job
    key = f"{cond.name} {step}"
    if key not in sweep._ENV:
        sweep._ENV.clear()
        sweep._ENV[key] = sweep._ENV[cond.name] = install(cond, STEPS[step])
    return sweep.episode((cond, policy, seed))


def selftest():
    c = cells.slow(G, 10.)
    assert sweep.episode((c, "ideal_s0", 3000)) == episode((c, "3ms", "ideal_s0", 3000))
    env, a = install(c, 1); _, b = install(c, 10)      # same commands: the lag must deliver the same impulse per 3 ms
    rng, sa, sb, err = np.random.default_rng(0), np.zeros(17), np.zeros(17), 0.
    for _ in range(200):
        u = rng.uniform(-.4, .4, 17)
        for _ in range(5):
            ma = u + (sa - u) * a.g; sa = sa + a.alpha * (u - sa)
            mb = np.zeros(17)
            for _ in range(10):
                mb += (u + (sb - u) * b.g) / 10; sb = sb + b.alpha * (u - sb)
            err = max(err, np.abs(ma - mb).max())
    print("3 ms path identical to the sweep; largest lag difference per 3 ms:", err)
    assert err < 1e-12
    q, qd, w, e = rng.uniform(-2.8, .3, 100000), rng.uniform(-45, 45, 100000), rng.uniform(-80, 80, 100000), 0.
    for g in M.GEOMETRIES:
        k = M.Knee(g, .75, 15.)
        e = max(e, np.abs(k.apply(w, q, qd)[0] - [knee_torque(k, *x)[0] for x in zip(w.tolist(), q.tolist(), qd.tolist())]).max())
    print("largest difference between the two knee codes (Nm):", e)
    assert e < 1e-9


def timing():
    for step in STEPS:
        jobs = [(c, step, p, s) for c in (REF, STUDY_A[1], STUDY_B[1]) for p in ("ideal_s0", "wide_s0") for s in range(1000, 1004)]
        with ProcessPoolExecutor(4) as ex:
            t = time.time(); r = list(ex.map(episode, jobs, chunksize=2)); dt = time.time() - t
        print(step, f"{len(jobs) / dt:.2f} episodes/s on 4 workers, {sum(x['steps'] for x in r) / dt:.0f} policy steps/s")
    n = len(CONDS) * len(NAMES) * len(STARTS)
    print(len(CONDS), "conditions x", len(NAMES), "policies x", len(STARTS), "starts =", n, "episodes per time step")


def run():
    with ProcessPoolExecutor(4) as ex:
        for c in CONDS:
            for step in STEPS:
                path = OUT / f"{c.name}__{step}.json"
                if path.exists():
                    continue
                t, n = time.time(), len(STARTS)
                r = list(ex.map(episode, [(c, step, p, s) for p in NAMES for s in STARTS], chunksize=10))
                sweep.save(path, c, NAMES, STARTS, {k: [[x[k] for x in r[i * n:(i + 1) * n]] for i in range(len(NAMES))] for k in r[0]}, time.time() - t)
                print(f"{c.name} {step} {time.time() - t:.0f} s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    {"selftest": selftest, "time": timing, "run": run, "analyze": lambda: __import__("timestep_analysis").main()}[sys.argv[1]]()
