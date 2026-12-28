"""Model checks V1-V10 of docs/phase5/PROTOCOL.md, section 7. Pass levels are the frozen ones.

    python experiments/phase5/verify.py            # about 2 minutes; writes results/phase5/verification/verification.json
"""
import json
import math
import sys
import time

import gymnasium as gym
import mujoco
import numpy as np

import model as M
import policies
from seeds import VERIFY

sys.path.insert(0, str(M.ROOT / "experiments/phase2"))
import extensions  # noqa: E402  (E035 delay and joint-group code)

A, OUT = M.A, M.ROOT / "results/phase5/verification/verification.json"
REP = {}


def report(key, passed, **values):
    REP[key] = {"passed": bool(passed), **values}
    print(f"{key:4s} {'PASS' if passed else 'FAIL'}  " + json.dumps(values)[:1800], flush=True)


def rollout(env, seed, policy="ideal_s0", act=None):
    pi = policies.load(policy)
    if act is not None:
        act.reset_state()
    obs, _ = env.reset(seed=seed)
    O, R, C, I = [obs], [], [], []
    done = False
    while not done:
        a = pi(obs)[0].astype(np.float32)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        O.append(obs); R.append(r); C.append(a); I.append((term, trunc, info["reward_ctrl"], info["x_velocity"]))
    return np.array(O), np.array(R), np.array(C, float), np.array(I, float)


def same(x, y):
    return all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(x, y))


# ---------- V1, V2: the new code path against older code ----------
def v1():
    ok, steps = True, []
    env, act = M.make_env(M.Condition())
    for s in VERIFY:
        x = rollout(gym.make("Humanoid-v5"), s)
        ok &= same(x, rollout(env, s, act=act)); steps.append(len(x[1]))
    report("V1", ok, episodes=len(VERIFY), policy_steps=steps, bit_identical=ok)


def v2():
    res = {}
    old = gym.make("Humanoid-v5"); f = A.FilteredActuators(old, 10.0)
    res["all joints 10 Hz vs Phase 2 filter"] = same(rollout(old, 1000, act=f), rollout(*_new(fc=dict.fromkeys(A.GROUPS, 10.0))))
    hips = [6.0 if i in A.GROUPS["hips"] else M.INF for i in range(17)]
    for name, vec, sub, kw in (("hips 6 Hz vs E035", hips, 0, {"fc": {"hips": 6.0}}),
                               ("delay 9 ms vs E035", [M.INF] * 17, 3, {"delay_ms": 9.0})):
        old = gym.make("Humanoid-v5"); extensions.Shaped(old, vec, sub)
        res[name] = same(rollout(old, 1000), rollout(*_new(**kw)))
    report("V2", all(res.values()), bit_identical=res)


def _new(policy="ideal_s0", seed=1000, **kw):
    env, act = M.make_env(M.Condition(**kw))
    return env, seed, policy, act


# ---------- V3, V4, V8: geometry, signs and inertia against MuJoCo tendons ----------
def knee_state(m, d, q, qd=0.0, side="right"):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 3.0                                          # in the air, no contact
    d.qpos[m.joint(f"{side}_knee").qposadr[0]] = q
    d.qvel[m.joint(f"{side}_knee").dofadr[0]] = qd
    mujoco.mj_forward(m, d)


def v3():
    m = M.spec_with_linear_knees().compile(); d = mujoco.MjData(m)
    eL = eJ = 0.0
    k = M.Knee("peak")
    for side in ("right", "left"):
        t, dof = m.tendon(f"{side}_linear").id, m.joint(f"{side}_knee").dofadr[0]
        for th in np.radians(np.linspace(-15, 145, 641)):
            knee_state(m, d, -th, side=side)
            row, at = np.zeros(m.nv), slice(m.ten_J_rowadr[t], m.ten_J_rowadr[t] + m.ten_J_rownnz[t])
            row[m.ten_J_colind[at]] = d.ten_J[at]
            eL = max(eL, abs(d.ten_length[t] - M.length(th)))
            eJ = max(eJ, abs(row[dof] - k.jac(-th)[0]), np.abs(np.delete(row, dof)).max())
    report("V3", eL < 1e-6 and eJ < 1e-6, max_length_error_m=eL, max_arm_error_m_per_rad=eJ, flexion_deg=[-15, 145])


def v4():
    m = M.spec_with_linear_knees(motor=True).compile(); d = mujoco.MjData(m)
    k, rng = M.Knee("peak"), np.random.default_rng(0)
    out = {}
    # signs: positive control extends the knee and swings the foot forward
    for side in ("right", "left"):
        dof, adr = m.joint(f"{side}_knee").dofadr[0], m.joint(f"{side}_knee").qposadr[0]
        q0 = -math.radians(40)
        knee_state(m, d, q0, side=side)
        base, foot = d.qacc[dof], d.body(f"{side}_foot").xpos[0] - d.body(f"{side}_thigh").xpos[0]
        d.ctrl[m.actuator(f"{side}_knee").id] = 0.2
        mujoco.mj_forward(m, d); push = d.qacc[dof] - base
        d.ctrl[:] = 0; d.qpos[adr] = q0 + 0.1; mujoco.mj_forward(m, d)
        moved = d.body(f"{side}_foot").xpos[0] - d.body(f"{side}_thigh").xpos[0] - foot
        out[side] = {"knee_accel_change": push, "foot_forward_shift_m": moved}
    sign_ok = all(v["knee_accel_change"] > 0 and v["foot_forward_shift_m"] > 0 for v in out.values())
    # power identity and a native tendon motor with the same force
    p_err = a_err = 0.0
    for i in range(500):
        side = ("right", "left")[i % 2]
        q, qd, F = -math.radians(rng.uniform(0, 145)), rng.uniform(-20, 20), rng.uniform(-1700, 1700)
        J = float(k.jac(q)[0]); tau = J * F
        knee_state(m, d, q, qd, side)
        v = d.ten_velocity[m.tendon(f"{side}_linear").id]
        p_err = max(p_err, abs(F * v - tau * qd) / max(abs(tau * qd), 1e-6))
        d.ctrl[m.actuator(f"{side}_linear").id] = F
        mujoco.mj_forward(m, d); native = d.qacc.copy()
        d.ctrl[:] = 0; d.qfrc_applied[m.joint(f"{side}_knee").dofadr[0]] = tau
        mujoco.mj_forward(m, d)
        a_err = max(a_err, np.abs(d.qacc - native).max() / np.abs(native).max())
    report("V4", sign_ok and p_err < 1e-9 and a_err < 1e-6, signs=out, max_relative_power_error=p_err,
           max_relative_accel_error=a_err, random_states=500)


def v8():
    err, n = 0.0, 0
    for knee, mass in (("rotary", 20.0), ("peak", 20.0), ("walking", 20.0), ("walking", 40.0)):
        env, act = M.make_env(M.Condition(knee=knee, reflected_mass=mass))
        m = env.unwrapped.model; d = mujoco.MjData(m)
        m0 = M.spec_with_linear_knees().compile(); d0 = mujoco.MjData(m0)
        for th in np.radians(np.linspace(-10, 140, 61)):
            for side in ("right", "left"):
                full = []
                for mm, dd in ((m, d), (m0, d0)):
                    knee_state(mm, dd, -th, side=side)
                    X = np.zeros((mm.nv, mm.nv)); mujoco.mj_fullM(mm, dd, X)
                    full.append(X)
                D = full[0] - full[1]
                dof = m.joint(f"{side}_knee").dofadr[0]
                J = -M.B_CRANK if knee == "rotary" else float(M.Knee("peak").jac(-th)[0])
                want = (mass / M.RHO**2 if knee == "walking" else mass) * J * J
                err = max(err, abs(D[dof, dof] - want)); n += 1
    report("V8", err < 1e-9, max_error_kg_m2=err, checks=n)


def v11():
    """Added after 5B (Amendment 4): the policy must see contact forces only, not the added tendon's inertia force."""
    import policies
    out = {}
    for name, cond in (("stock", M.Condition()), ("peak, 20 kg", M.Condition(knee="peak", reflected_mass=20.0))):
        env, act = M.make_env(cond); u = env.unwrapped
        obs, _ = M.reset(env, act, 1000)
        err = no_contact = 0.0
        for _ in range(300):
            obs, _, term, trunc, _ = env.step(policies.load("ideal_s0")(obs)[0].astype(np.float32))
            if name == "stock":
                err = max(err, np.abs(M.contact_wrench(u.model, u.data) - u.data.cfrc_ext)[1:].max())
            elif u.data.ncon == 0:
                no_contact = max(no_contact, np.abs(obs[270:348]).max())
            if term or trunc:
                obs, _ = M.reset(env, act, 1001)
        out[name] = err if name == "stock" else no_contact
    report("V11", out["stock"] < 1e-6 and out["peak, 20 kg"] == 0, max_difference_to_mujoco_stock=out["stock"], largest_reported_force_without_contact=out["peak, 20 kg"])


# ---------- V5, V6: the limit itself ----------
def driving_braking(knee, tau_cmd, q, qd):
    """Second version, written from the physical statement instead of signed bounds."""
    r = np.full(q.shape, M.B_CRANK) if knee.geometry == "rotary" else np.maximum(M.arm_raw(-q), M.R_FLOOR)
    F = -tau_cmd / r                                          # extension torque needs a pulling force
    along = np.sign(F) * (-r * qd)                            # speed in the direction the actuator pushes
    corner = M.KAPPA * knee.v0
    cap = np.select([along <= corner, along < knee.v0], [np.full(q.shape, knee.f_max), knee.f_max * (knee.v0 - along) / (knee.v0 - corner)], 0.0)
    return -r * np.sign(F) * np.minimum(np.abs(F), cap), cap, along


def v5():
    rng, worst, brake, drive0, count = np.random.default_rng(1), 0.0, 0.0, 0.0, 0
    quad = np.zeros(4, int)
    for geo in M.GEOMETRIES:
        for s in (1.0, 0.75, 0.5):
            for w in (30.0, 25.0, 20.0, 15.0, 10.0):
                n = 1_000_000 // 45 + 1
                k = M.Knee(geo, s, w)
                q, qd, t = rng.uniform(-2.8, 0.3, n), rng.uniform(-45, 45, n), rng.uniform(-80, 80, n)
                got = k.apply(t, q, qd)[0]
                ref, cap, along = driving_braking(k, t, q, qd)
                worst = max(worst, np.abs(got - ref).max())
                b, z = along <= 0, along >= k.v0
                J = np.abs(k.jac(q)[0])
                brake = max(brake, np.abs(np.abs(got[b]) - np.minimum(np.abs(t[b]), k.f_max * J[b])).max())
                drive0 = max(drive0, np.abs(got[z]).max())
                quad += np.bincount((t > 0) * 2 + (qd > 0), minlength=4); count += n
    report("V5", worst < 1e-9 and brake < 1e-9 and drive0 < 1e-9, random_states=count, per_quadrant=quad.tolist(), max_difference_nm=worst,
           max_braking_shortfall_nm=brake, max_driving_torque_above_no_load_nm=drive0)


def v6():
    qw, w, err = -M.THETA_WALK, 25.0, {}
    R, P, W = (M.Knee(g, 1.0, w) for g in M.GEOMETRIES)
    arm = lambda k, q: abs(float(k.jac(q)[0]))
    qp = -(math.acos(M.B_CRANK / M.D_PIVOT) - M.PHI0)         # peak leverage: cos(phi) = b/d
    rel = lambda x, y: abs(x - y) / abs(y)
    err["walking = rotary torque at 0.7 deg"] = rel(W.f_max * arm(W, qw), 80.0)
    err["walking = rotary no-load speed at 0.7 deg"] = rel(W.v0 / arm(W, qw), w)
    err["peak = rotary torque at peak leverage"] = rel(P.f_max * arm(P, qp), 80.0)
    err["peak = rotary no-load speed at peak leverage"] = rel(P.v0 / arm(P, qp), w)
    err["peak: rho x 80 Nm at 0.7 deg"] = rel(P.f_max * arm(P, qw), 80.0 * M.RHO)
    err["power scale, peak"] = rel(P.f_max * P.v0, R.f_max * R.v0)
    err["power scale, walking"] = rel(W.f_max * W.v0, R.f_max * R.v0)
    report("V6", max(err.values()) < 1e-9, relative_errors=err, rho=M.RHO, peak_flexion_deg=-math.degrees(qp),
           f_max_n={k.geometry: k.f_max for k in (R, P, W)}, v0_m_per_s_at_25={k.geometry: k.v0 for k in (R, P, W)})


# ---------- V7, V10: closed loop ----------
def v7_v10():
    bound = obs_e = rew_e = 0.0
    again, chat, steps, info = True, 0, 0, {}
    for knee in M.GEOMETRIES:
        for fc in ({}, {"hips": 20.0, "abdomen": 20.0, "knees": 60.0, "arms": 60.0}):
            cond = M.Condition(knee=knee, omega0=25.0, torque_scale=0.75, fc=fc)
            env, act = M.make_env(cond, log=True)
            for s in VERIFY:
                x = rollout(env, s, act=act)
                tr = {k: np.array(v) for k, v in act.trace.items()}
                tau = tr["applied"][:, M.KNEES] * M.KNEE_GEAR
                _, cap, _ = driving_braking(act.knee, tau, tr["q"], tr["qd"])
                r = np.abs(act.knee.jac(tr["q"])[0])
                bound = max(bound, (np.abs(tau) - cap * r).max(), (tau - tr["hi"]).max(), (tr["lo"] - tau).max())
                obs_e = max(obs_e, np.abs(x[0][1:, 253 + act.vadr - 6] - tau[4::5]).max(),
                            np.abs(tr["force"][:, M.KNEES] * M.KNEE_GEAR - tau).max())
                rew_e = max(rew_e, np.abs(x[3][:, 2] + 0.1 * (x[2] ** 2).sum(1)).max())
                dt = np.diff(tau.reshape(-1, 5, 2), axis=1)
                c = (np.abs(dt) > 4).all(1) & (dt[:, 1:] * dt[:, :-1] < 0).all(1)
                chat += int(c.any(1).sum()); steps += len(c)
                info[f"{knee}{' mixed' if fc else ''} {s}"] = {"steps": len(c), "cut_fraction": round(act.n_cut / (2 * act.n_sub), 4), "chatter_steps": int(c.any(1).sum())}
                if s == VERIFY[0]:
                    first = x
            again &= same(first, rollout(env, VERIFY[0], act=act))   # after other episodes: nothing carried over
    report("V7", bound < 1e-9 and obs_e < 1e-9 and rew_e < 1e-9 and again, max_bound_violation_nm=float(bound),
           max_observation_error_nm=float(obs_e), max_reward_error=float(rew_e), repeated_episode_identical=bool(again), episodes=info)
    report("V10", chat / steps < 0.01, chatter_policy_steps=chat, policy_steps=steps, fraction=chat / steps)


# ---------- V9: time step ----------
def v9():
    """As frozen: the 3 ms simulation against a 0.3 ms one from the same state with the same command.

    Diagnosis, not a pass level: the same comparison without knee limits, on contact-free steps only, and with
    0.3 ms physics on both sides where only the knee limit is refreshed every 3 ms or every 0.3 ms.
    """
    res, ok = {}, True
    pi = policies.load("ideal_s0")
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    for knee in M.GEOMETRIES + ("none",):
        env, act = M.make_env(M.Condition(knee=knee, omega0=25.0 if knee != "none" else M.INF))
        m, d = env.unwrapped.model, env.unwrapped.data
        fine = mujoco.MjModel.from_xml_path(M.humanoid_xml()); fine.opt.timestep = m.opt.timestep / 10
        df, buf = mujoco.MjData(fine), np.zeros(mujoco.mj_stateSize(m, kind))

        def replay(c, refresh):
            """One policy step at 0.3 ms; the knee limit is recomputed every `refresh` small steps."""
            mujoco.mj_setState(fine, df, buf, kind)
            free = True
            for i in range(50):
                if i % refresh == 0:
                    u = c.copy()
                    if act.knee is not None:
                        u[M.KNEES] = act.knee.apply(c[M.KNEES] * M.KNEE_GEAR, df.qpos[act.qadr], df.qvel[act.vadr])[0] / M.KNEE_GEAR
                df.ctrl[:] = u
                mujoco.mj_step(fine, df)
                free &= df.nefc == 0
            return df.qpos[act.qadr].copy(), free

        obs, _ = env.reset(seed=1000); act.reset_state()
        E, H, free, done = [], [], [], False
        while not done:
            mujoco.mj_getState(m, d, buf, kind)
            a = pi(obs)[0].astype(np.float32)
            c = np.clip(a.astype(float), -A.CTRL_MAX, A.CTRL_MAX)
            ref, fr = replay(c, 1)
            held, _ = replay(c, 10)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
            E.append(np.abs(d.qpos[act.qadr] - ref).max()); H.append(np.abs(held - ref).max()); free.append(fr)
        E, H, free = np.array(E), np.array(H), np.array(free)
        res[knee] = {"steps": len(E), "max_rad": float(E.max()), "median_rad": float(np.median(E)), "share_above_1e-3": float((E > 1e-3).mean()),
                     "steps_without_contact_or_joint_stop": int(free.sum()), "max_rad_on_those": float(E[free].max()) if free.any() else None,
                     "limit_refresh_only_max_rad": float(H.max()), "limit_refresh_only_p99_rad": float(np.quantile(H, .99))}
        if knee != "none":
            ok &= E.max() < 1e-3
    report("V9", ok, by_knee=res)


if __name__ == "__main__":
    t0 = time.time()
    checks = dict(V1=v1, V2=v2, V3=v3, V4=v4, V5=v5, V6=v6, V7=v7_v10, V8=v8, V9=v9, V11=v11)
    for name in (sys.argv[1:] or checks):
        checks[name]()
    if len(sys.argv) == 1:
        import platform
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"protocol": "docs/phase5/PROTOCOL.md v1.0 + Amendment 1", "wall_s": round(time.time() - t0, 1),
                                   "python": platform.python_version(), "platform": platform.platform(), "mujoco": mujoco.__version__,
                                   "gymnasium": gym.__version__, "numpy": np.__version__, "checks": REP}, indent=1))
    print("all passed" if all(v["passed"] for v in REP.values()) else "SOME CHECKS FAILED", f"{time.time() - t0:.0f} s")
