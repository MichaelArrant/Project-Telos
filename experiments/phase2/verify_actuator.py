"""Phase 2, Stage 2A: verification of the actuator-bandwidth model (D012 conditions 2-5).

Model and modes: see experiments/phase2/actuator.py. Primary mode = "mean" (exact mean of the continuous
activation over each 3 ms physics step). Pass criteria were fixed before running.
  V1 step response, every sweep cutoff:
     state a[k+1] == 0.4 (1 - exp(-(k+1)h/tau)); applied value == exact mean of 0.4 (1 - exp(-t/tau)) over
     the step; |err| < 1e-9. Native filterexact (Euler, actearly 1) == state a[k+1], |err| < 1e-9.
  V2 frequency response, measured with physics-rate (333 Hz) sine commands, every cutoff:
     measured gain and phase == discrete theory of each mode, |err| < 1e-6;
     -3 dB frequency and phase at fc compared with the continuous filter 1/(1 + jw tau) (reported).
     Policy-rate view: E028's preliminary 15 ms model shown for contrast.
  V3 nominal identity: fc = inf reproduces Humanoid-v5 bit for bit, both code paths.
  V4 reward: info["reward_ctrl"] == -0.1 * sum(commanded action^2) under the filter, |err| < 1e-9.
  V5 native filterexact: open-loop replay of the same commands; "end" mode == native Euler actearly 1
     (qpos diff < 1e-9 over 100 policy steps). RK4 and actearly 0 differences reported.
  V6 delay: after a command step at a policy-step boundary, the first substep already applies the exact
     continuous mean (nonzero); compared with native actearly 0 (zero in the first substep).
  V7 torque: data.actuator_force == applied activation (gain 1); joint torque = gear x activation.
  Timing (separate script timing_vs_fine_reference.py): modes vs a 100x finer reference.
Writes results/phase2/verification/verification_cpu.json and docs/phase2/figures/p2_*.png.

    .venv/Scripts/python.exe experiments/phase2/verify_actuator.py
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A  # noqa: E402

SWEEP = [40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2]   # + inf = 13 levels
REF = ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl")
OUT = ROOT / "results/phase2/verification"
FIG = ROOT / "docs/phase2/figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
RES = {"h": A.H, "frame_skip": A.FRAME_SKIP, "physics_rate_hz": 1 / A.H,
       "policy_rate_hz": 1 / (A.H * A.FRAME_SKIP), "primary_mode": "mean", "tests": {}}
EULER, RK4 = mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_RK4


def H_mode(f, fc, mode, h=A.H):
    al, g = A.alpha_of(fc, h), A.g_of(fc, h)
    z1 = np.exp(-1j * 2 * np.pi * np.asarray(f) * h)
    state_next = al / (1 - (1 - al) * z1)        # a[k+1] / u[k]
    state_now = state_next * z1                  # a[k]   / u[k]
    if mode == "end":
        return state_next
    if mode == "start":
        return state_now
    return (1 - g) + g * state_now               # mean


def H_c(f, fc):
    return 1 / (1 + 1j * 2 * np.pi * np.asarray(f) * A.tau_of(fc))


def H_e028(f, fc, T=0.015):
    k = T / (A.tau_of(fc) + T)
    return k / (1 - (1 - k) * np.exp(-1j * 2 * np.pi * np.asarray(f) * T))


def f3db(Hfun):
    lo, hi = 1e-3, 0.49 / A.H
    if abs(Hfun(hi)) > 1 / math.sqrt(2):
        return None
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if abs(Hfun(mid)) > 1 / math.sqrt(2) else (lo, mid)
    return lo


def native_run(fc, actearly, integrator, ctrl_seq):
    m = A.native_filter_model(fc, actearly, integrator)
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    applied, state = [], []
    for c in ctrl_seq:
        d.ctrl[:] = c
        mujoco.mj_step(m, d)
        applied.append(d.actuator_force[0])
        state.append(d.act[0])
    return np.array(applied), np.array(state)


# ---------------------------------------------------------------- V1
def v1():
    out, worst = {}, 0.0
    for fc in SWEEP:
        tau, al, g = A.tau_of(fc), A.alpha_of(fc), A.g_of(fc)
        n = int(math.ceil(8 * tau / A.H)) + 5
        a, st, ap = np.zeros(1), [], []
        u = np.array([A.CTRL_MAX])
        for _ in range(n):
            a, v = A.substep(a, u, al, g, "mean")
            st.append(a[0]); ap.append(v[0])
        k = np.arange(n)
        exact_state = A.CTRL_MAX * (1 - np.exp(-(k + 1) * A.H / tau))
        exact_mean = A.CTRL_MAX * (1 - (tau / A.H) * np.exp(-k * A.H / tau) * (1 - np.exp(-A.H / tau)))
        e_state = float(np.max(np.abs(np.array(st) - exact_state)))
        e_mean = float(np.max(np.abs(np.array(ap) - exact_mean)))
        nat_applied, nat_state = native_run(fc, True, EULER, [A.CTRL_MAX] * n)
        e_nat = float(np.max(np.abs(nat_applied - exact_state)))
        worst = max(worst, e_state, e_mean, e_nat)
        out[str(fc)] = {"alpha": al, "g": g, "tau_ms": tau * 1e3, "err_state": e_state, "err_mean": e_mean,
                        "err_native_euler_actearly1_vs_state": e_nat}
    RES["tests"]["V1_step"] = {"per_fc": out, "max_err": worst, "pass": worst < 1e-9}
    print(f"V1 step response: max err {worst:.2e}  pass={worst < 1e-9}")


# ---------------------------------------------------------------- V2
def measure(f, fc, mode, native=False):
    al, g = A.alpha_of(fc), A.g_of(fc)
    n_settle = int(12 * A.tau_of(fc) / A.H) + 10
    n = n_settle + int(round(max(4, math.ceil(0.5 * f)) / (f * A.H)))
    k = np.arange(n)
    u = np.sin(2 * np.pi * f * k * A.H)
    if native:
        y, _ = native_run(fc, True, EULER, 0.4 * u)
        y = y / 0.4
    else:
        a, y = np.zeros(1), np.empty(n)
        for i in range(n):
            a, v = A.substep(a, np.array([u[i]]), al, g, mode)
            y[i] = v[0]
    kk, yy = k[n_settle:], y[n_settle:]
    X = np.stack([np.sin(2 * np.pi * f * kk * A.H), np.cos(2 * np.pi * f * kk * A.H)], 1)
    c, *_ = np.linalg.lstsq(X, yy, rcond=None)
    return math.hypot(*c), math.atan2(c[1], c[0])


TEST_F = [0.5, 1, 2, 5, 10, 20, 40, 80, 150]


def v2():
    out, worst = {}, 0.0
    for fc in SWEEP:
        rec = {"rows": []}
        for f in TEST_F + [fc]:
            row = {"f": f}
            for mode in ("mean", "end"):
                gm, ph = measure(f, fc, mode)
                th = H_mode(f, fc, mode)
                worst = max(worst, abs(gm - abs(th)), abs(math.remainder(ph - np.angle(th), 2 * math.pi)))
                row[f"{mode}_gain"], row[f"{mode}_phase_deg"] = gm, math.degrees(ph)
            row["continuous_gain"], row["continuous_phase_deg"] = abs(H_c(f, fc)), math.degrees(np.angle(H_c(f, fc)))
            rec["rows"].append(row)
        gn, pn = measure(fc, fc, "end", native=True)
        th = H_mode(fc, fc, "end")
        worst = max(worst, abs(gn - abs(th)), abs(math.remainder(pn - np.angle(th), 2 * math.pi)))
        for mode in ("mean", "end", "start"):
            f3 = f3db(lambda x: H_mode(x, fc, mode))
            rec[mode] = {"f_3dB": f3, "f_3dB_rel_err": (f3 - fc) / fc if f3 else None,
                         "phase_at_fc_deg": math.degrees(np.angle(H_mode(fc, fc, mode))),
                         "gain_at_fc_dB": 20 * math.log10(abs(H_mode(fc, fc, mode)))}
        rec["native_euler_actearly1_at_fc"] = {"gain": gn, "phase_deg": math.degrees(pn)}
        rec["e028_15ms_model_f_3dB"] = f3db(lambda x: H_e028(x, fc)) if fc < 30 else None
        out[str(fc)] = rec
    RES["tests"]["V2_frequency"] = {"per_fc": out, "max_err_measured_vs_theory": worst, "pass": worst < 1e-6,
                                    "note": "phase relative to the command sample of the same physics step"}
    print(f"V2 frequency: measured vs theory max err {worst:.2e}  pass={worst < 1e-6}")
    for fc in SWEEP:
        o = out[str(fc)]
        print(f"   fc {fc:>4} Hz  -3 dB: mean {o['mean']['f_3dB']:.3f} ({o['mean']['f_3dB_rel_err']:+.2%})  "
              f"end {o['end']['f_3dB']:.3f}  |  phase at fc: mean {o['mean']['phase_at_fc_deg']:.1f}  "
              f"end {o['end']['phase_at_fc_deg']:.1f}  start {o['start']['phase_at_fc_deg']:.1f}  (continuous -45)")


# ---------------------------------------------------------------- V3/V4 env-level
def rollout(fc, seed, log=False, plain=False, n_steps=1000, filt_out=None, mode="mean"):
    import gymnasium as gym
    from gait_analysis import load_actor
    act = load_actor(*REF)
    env = gym.make("Humanoid-v5")
    filt = None if plain else A.FilteredActuators(env, fc, log, mode)
    if filt:
        filt.reset_state()
    obs, _ = env.reset(seed=seed)
    O, R, T, C, CMD = [obs], [], [], [], []
    for _ in range(n_steps):
        a_cmd, _ = act(obs)
        a_cmd = a_cmd.astype(np.float32)
        obs, r, term, trunc, info = env.step(a_cmd)
        O.append(obs); R.append(r); T.append(term); C.append(info["reward_ctrl"]); CMD.append(a_cmd)
        if term or trunc:
            break
    if filt_out is not None:
        filt_out.append(filt)
    return np.array(O), np.array(R), np.array(T), np.array(C), np.array(CMD)


def v3_v4():
    ok, detail = True, []
    for seed in (3000, 3001, 3002):
        Op, Rp, Tp, _, _ = rollout(None, seed, plain=True)
        for log in (False, True):
            Of, Rf, Tf, _, _ = rollout(float("inf"), seed, log=log)
            same = Op.shape == Of.shape and np.array_equal(Op, Of) and np.array_equal(Rp, Rf) and np.array_equal(Tp, Tf)
            ok &= same
            detail.append({"seed": seed, "loop_path": log, "steps": len(Rp), "bit_identical": bool(same)})
    RES["tests"]["V3_nominal_identity"] = {"runs": detail, "pass": bool(ok)}
    print(f"V3 nominal identity: pass={ok}")
    _, _, _, C, CMD = rollout(6.0, 3000, n_steps=300)
    err = float(np.max(np.abs(C + 0.1 * np.sum(CMD.astype(np.float64) ** 2, 1))))
    RES["tests"]["V4_reward_uses_command"] = {"fc": 6.0, "steps": len(C), "max_err": err, "pass": err < 1e-9}
    print(f"V4 reward from commanded action: max err {err:.2e}")


# ---------------------------------------------------------------- V5 native
def v5():
    import gymnasium as gym
    fc, seed, n = 6.0, 3000, 100
    _, _, _, _, CMD = rollout(fc, seed, n_steps=n)
    env = gym.make("Humanoid-v5")
    env.reset(seed=seed)
    q0, v0 = env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()

    def replay(model, mode=None):
        d = mujoco.MjData(model)
        d.qpos[:], d.qvel[:] = q0, v0
        mujoco.mj_forward(model, d)
        a, Q = np.zeros(17), []
        for c in CMD:
            c = c.astype(np.float64)
            for _ in range(A.FRAME_SKIP):
                if mode is None:
                    d.ctrl[:] = c
                else:
                    a, v = A.substep(a, c, A.alpha_of(fc), A.g_of(fc), mode)
                    d.ctrl[:] = v
                mujoco.mj_step(model, d)
            Q.append(d.qpos.copy())
        return np.array(Q)

    out = {}
    for iname, integ in (("euler", EULER), ("rk4", RK4)):
        ours = {m: replay(A.plain_model(integ), m) for m in ("end", "start", "mean")}
        for early in (1, 0):
            Qn = replay(A.native_filter_model(fc, bool(early), integ))
            for m, Qw in ours.items():
                dq = np.max(np.abs(Qn - Qw), 1)
                out[f"native_{iname}_actearly{early}_vs_ours_{m}"] = {"qpos_diff_1step": float(dq[0]),
                                                                       "qpos_diff_10steps": float(dq[:10].max()),
                                                                       "qpos_diff_100steps": float(dq.max())}
    key = "native_euler_actearly1_vs_ours_end"
    key0 = "native_euler_actearly0_vs_ours_start"
    p = out[key]["qpos_diff_100steps"] < 1e-9 and out[key0]["qpos_diff_100steps"] < 1e-9
    RES["tests"]["V5_native_filterexact"] = {"fc": fc, "seed": seed, "policy_steps": n, "runs": out, "pass": bool(p)}
    print(f"V5 native: Euler actearly1 vs ours-end {out[key]['qpos_diff_100steps']:.1e}; "
          f"Euler actearly0 vs ours-start {out[key0]['qpos_diff_100steps']:.1e}; pass={p}")
    for k, v in out.items():
        if "rk4" in k:
            print(f"   {k}: 1 step {v['qpos_diff_1step']:.1e}, 10 steps {v['qpos_diff_10steps']:.1e}")


# ---------------------------------------------------------------- V6 / V7
def v6():
    import gymnasium as gym
    out, ok = {}, True
    for fc in (20.0, 6.0, 3.0):
        env = gym.make("Humanoid-v5")
        filt = A.FilteredActuators(env, fc, log=True)
        filt.reset_state()
        env.reset(seed=3000)
        env.step(np.full(17, 0.2, np.float32))
        u, a, f = filt.traces()
        tau, uu = A.tau_of(fc), float(u[0, 0])
        exact_first_mean = uu * (1 - (tau / A.H) * (1 - math.exp(-A.H / tau)))
        nat0, _ = native_run(fc, False, EULER, [uu])
        nat1, _ = native_run(fc, True, EULER, [uu])
        out[str(fc)] = {"first_substep_applied_ours_mean": float(a[0, 0]), "exact_continuous_mean_first_3ms": exact_first_mean,
                        "native_actearly1_first": float(nat1[0]), "native_actearly0_first": float(nat0[0]),
                        "first_substep_force_equals_applied": bool(abs(f[0, 0] - a[0, 0]) < 1e-12)}
        ok &= abs(a[0, 0] - exact_first_mean) < 1e-12 and a[0, 0] > 0 and out[str(fc)]["first_substep_force_equals_applied"]
    RES["tests"]["V6_no_extra_delay"] = {"per_fc": out, "pass": bool(ok)}
    print("V6 first substep after a 0.2 command step: " + "  ".join(
        f"fc {k}: ours {v['first_substep_applied_ours_mean']:.4f} (actearly1 {v['native_actearly1_first']:.4f}, "
        f"actearly0 {v['native_actearly0_first']:.4f})" for k, v in out.items()) + f"  pass={ok}")


# ---------------------------------------------------------------- figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    C = ["#2a6fdb", "#e07b39", "#2e9e6a", "#b04ac9"]

    # Fig 1: step response
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
    for i, fc in enumerate((20, 6, 2)):
        tau = A.tau_of(fc)
        T = 4 * tau if fc != 20 else 6 * tau
        t = np.linspace(0, T, 600)
        n = int(T / A.H) + 1
        a, mean, end = np.zeros(1), [], []
        for _ in range(n):
            a, v = A.substep(a, np.array([1.0]), A.alpha_of(fc), A.g_of(fc), "mean")
            mean.append(v[0]); end.append(a[0])
        ts = np.arange(n) * A.H
        start = [0.0] + end[:-1]
        ax[i].plot(t * 1e3, 1 - np.exp(-t / tau), color="#222", lw=1.3, label="continuous 1 − e^(−t/τ)")
        ax[i].step(ts * 1e3, mean, where="post", color=C[0], lw=1.6, label="ours: exact mean over each 3 ms step")
        ax[i].step(ts * 1e3, end, where="post", color=C[1], lw=1, ls="--", label="filterexact, actearly 1 (end value)")
        ax[i].step(ts * 1e3, start, where="post", color=C[2], lw=1, ls=":", label="filterexact, actearly 0 (start value)")
        ax[i].set_title(f"fc = {fc} Hz (τ = {tau * 1e3:.1f} ms)")
        ax[i].set_xlabel("time after command step (ms)")
    ax[0].set_ylabel("applied activation / command")
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "p2_step_response.png", dpi=160)
    plt.close(fig)

    # Fig 2: Bode
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    f = np.logspace(-1, math.log10(160), 600)
    for i, fc in enumerate((20, 6, 2)):
        ax[0].semilogx(f, 20 * np.log10(abs(H_c(f, fc))), color=C[i], lw=2.4, alpha=0.25)
        ax[0].semilogx(f, 20 * np.log10(abs(H_mode(f, fc, "mean"))), color=C[i], lw=1.2, label=f"fc {fc} Hz")
        ax[1].semilogx(f, np.degrees(np.angle(H_c(f, fc))), color=C[i], lw=2.4, alpha=0.25)
        ax[1].semilogx(f, np.degrees(np.angle(H_mode(f, fc, "mean"))), color=C[i], lw=1.2)
        fe = f[f < 33.3]
        ax[0].semilogx(fe, 20 * np.log10(abs(H_e028(fe, fc))), color=C[i], lw=0.9, ls="--")
        for row in RES["tests"]["V2_frequency"]["per_fc"][str(fc)]["rows"]:
            ax[0].plot(row["f"], 20 * math.log10(row["mean_gain"]), "o", ms=3, color=C[i])
            ax[1].plot(row["f"], row["mean_phase_deg"], "o", ms=3, color=C[i])
    for a_ in ax:
        a_.axvline(33.3, color="#999", lw=0.8)
        a_.axvline(166.7, color="#999", lw=0.8, ls="--")
    ax[0].axhline(-3, color="#bbb", lw=0.6)
    ax[1].axhline(-45, color="#bbb", lw=0.6)
    ax[0].text(34.5, -38, "policy-rate Nyquist\n33.3 Hz (66.7 Hz updates)", fontsize=7, color="#666")
    ax[0].text(100, -12, "physics-rate\nNyquist\n167 Hz", fontsize=7, color="#666")
    ax[0].set_ylabel("magnitude (dB)")
    ax[0].set_ylim(-40, 3)
    ax[1].set_ylabel("phase (deg)")
    ax[1].set_xlabel("frequency (Hz)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    ax[0].set_title("thin: our filter at 3 ms (theory) · dots: measured · wide pale: continuous filter · "
                    "dashed: E028's preliminary 15 ms model", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "p2_bode.png", dpi=160)
    plt.close(fig)

    # Fig 3: oscilloscope, reference policy
    fcs = [float("inf"), 20.0, 6.0, 3.0]
    traces = {}
    for fc in fcs:
        fl = []
        rollout(fc, 3000, log=True, n_steps=200, filt_out=fl)
        traces[fc] = fl[0].traces()
    t0, t1 = 1.2, 1.65
    fig, ax = plt.subplots(len(fcs), 2, figsize=(10.5, 8.2), sharex=True)
    for r, fc in enumerate(fcs):
        u, a, fo = traces[fc]
        tt = np.arange(len(u)) * A.H
        ww = (tt >= t0) & (tt < t1)
        lbl = "nominal (no filter)" if not np.isfinite(fc) else f"fc {fc:g} Hz"
        for c, (j, name) in enumerate(((5, "right hip (y)"), (6, "right knee"))):
            ax_ = ax[r, c]
            if not ww.any():
                ax_.text(0.5, 0.5, f"{lbl}: fell before {t0} s", transform=ax_.transAxes, ha="center")
                continue
            ax_.step(tt[ww], u[ww, j] * A.GEAR[j], where="post", color="#999", lw=1, label="commanded torque (gear × u, held 15 ms)")
            ax_.step(tt[ww], fo[ww, j] * A.GEAR[j], where="post", color=C[0], lw=1.4, label="realized torque (gear × activation, per 3 ms)")
            ax_.set_ylim(-A.GEAR[j] * 0.44, A.GEAR[j] * 0.44)
            ax_.set_title(f"{name}, {lbl}", fontsize=8.5)
            for x in np.arange(np.ceil(t0 / 0.015) * 0.015, t1, 0.015):
                ax_.axvline(x, color="#eee", lw=0.5, zorder=0)
        ax[r, 0].set_ylabel("torque (N·m)")
    ax[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    ax[-1, 0].set_xlabel("time (s); faint lines = policy updates every 15 ms")
    ax[-1, 1].set_xlabel("time (s)")
    fig.suptitle(f"Oscilloscope view: reference policy, dev seed 3000, {t0}–{t1} s", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "p2_oscilloscope_policy.png", dpi=160)
    plt.close(fig)
    u, a, fo = traces[6.0]
    e = float(np.abs(fo - a).max())
    RES["tests"]["V7_torque_equals_gear_times_activation"] = {"max_abs_err": e, "pass": e < 1e-12,
        "note": "data.actuator_force = gain (1) x applied activation; joint torque = gear x actuator_force"}
    print(f"V7 actuator_force == applied activation: max err {e:.1e}")


if __name__ == "__main__":
    t0 = time.time()
    v1(); v2(); v3_v4(); v5(); v6(); figures()
    RES["wall_s"] = round(time.time() - t0, 1)
    RES["mujoco"] = mujoco.__version__
    RES["all_pass"] = all(v.get("pass", True) for v in RES["tests"].values())
    (OUT / "verification_cpu.json").write_text(json.dumps(RES, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("ALL PASS" if RES["all_pass"] else "SOME FAILED", "| wrote", OUT / "verification_cpu.json", "wall", RES["wall_s"], "s")
