"""Stage 2A timing check under RK4 (Humanoid-v5's integrator).

Question: does our 3 ms implementation add delay relative to a continuous first-order lag?
Reference: the same command sequence replayed with a 100x finer physics step (0.03 ms, RK4), where the
choice of start- or end-of-substep activation no longer matters: this approximates the continuous filter. Compared variants at 3 ms:
  ours (activation at end of substep = filterexact + actearly in Euler), ours delayed by one substep,
  native RK4 filterexact actearly 1 and 0.
Floor: the nominal model (no filter) at 3 ms vs 0.3 ms, i.e. the difference due to the time step alone.
Open-loop replay of the reference policy's commands at fc = 6 Hz, dev seed 3000.
"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A
import verify_actuator as V

RK4 = mujoco.mjtIntegrator.mjINT_RK4


def run(model, q0, v0, cmds, h, mode, fc):
    model.opt.timestep = h
    n_sub = int(round(0.015 / h))
    d = mujoco.MjData(model); d.qpos[:], d.qvel[:] = q0, v0; mujoco.mj_forward(model, d)
    al = A.alpha_of(fc, h); a = np.zeros(17); prev = np.zeros(17); Q = []
    for c in cmds:
        c = c.astype(np.float64)
        for _ in range(n_sub):
            if mode == "native":
                d.ctrl[:] = c
            elif mode == "nominal":
                d.ctrl[:] = c
            elif mode == "ours":
                a = A.filter_update(a, c, al); d.ctrl[:] = a
            elif mode == "ours_avg":
                # impulse-matched: apply the exact mean of a(t) over the substep, then advance a exactly
                tau = A.tau_of(fc); g = (tau / h) * (1 - np.exp(-h / tau))
                d.ctrl[:] = c + (a - c) * g; a = A.filter_update(a, c, al)
            elif mode == "ours_delayed":
                d.ctrl[:] = a; a = A.filter_update(a, c, al)
            mujoco.mj_step(model, d)
        Q.append(d.qpos.copy())
    return np.array(Q)


def E(Q, R):
    """RMS joint-angle error (qpos[7:], rad) at policy steps 1, 2, 3, 5, 10, 20."""
    return {str(k): float(np.sqrt(np.mean((Q[k - 1, 7:] - R[k - 1, 7:]) ** 2))) for k in (1, 2, 3, 5, 10, 20)}


def main():
    import gymnasium as gym
    fc, seed, n = 6.0, 3000, 20
    _, _, _, _, CMD = V.rollout(fc, seed, n_steps=n)
    env = gym.make("Humanoid-v5"); env.reset(seed=seed)
    q0, v0 = env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()
    # converged reference: the filter at a 0.03 ms step (100x finer), command held 15 ms
    ref = run(A.plain_model(RK4), q0, v0, CMD, 0.00003, "ours", fc)
    ref_b = run(A.plain_model(RK4), q0, v0, CMD, 0.00003, "ours_delayed", fc)
    ref0 = run(A.plain_model(RK4), q0, v0, CMD, 0.0003, "ours", fc)
    nom_f = run(A.plain_model(RK4), q0, v0, CMD, 0.00003, "nominal", fc)
    nom_c = run(A.plain_model(RK4), q0, v0, CMD, 0.003, "nominal", fc)
    variants = {
        "end_value_3ms (= native Euler actearly1)": run(A.plain_model(RK4), q0, v0, CMD, 0.003, "ours", fc),
        "mean_value_3ms (primary)": run(A.plain_model(RK4), q0, v0, CMD, 0.003, "ours_avg", fc),
        "start_value_3ms (= native Euler actearly0)": run(A.plain_model(RK4), q0, v0, CMD, 0.003, "ours_delayed", fc),
        "native_rk4_actearly1_3ms": run(A.native_filter_model(fc, True, RK4), q0, v0, CMD, 0.003, "native", fc),
        "native_rk4_actearly0_3ms": run(A.native_filter_model(fc, False, RK4), q0, v0, CMD, 0.003, "native", fc),
    }
    out = {"fc": fc, "seed": seed, "policy_steps": n,
           "reference_convergence_0.03ms_end_vs_start_value": E(ref_b, ref),
           "reference_convergence_0.3ms_vs_0.03ms": E(ref0, ref),
           "floor_nominal_3ms_vs_0.3ms": E(nom_c, nom_f),
           "variants_vs_reference": {}}
    for name, Q in variants.items():
        out["variants_vs_reference"][name] = E(Q, ref)
    print(json.dumps(out, indent=1))
    p = ROOT / "results/phase2/verification/timing_vs_fine_reference.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
