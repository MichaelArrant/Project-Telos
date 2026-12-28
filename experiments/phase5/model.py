"""Phase 5 actuator model (docs/phase5/PROTOCOL.md, section 3).

Adds to Phase 2's verified first-order lag:
  * one bandwidth per motor;
  * at the knees only, a lever arm that depends on the knee angle and a force-speed limit.

Signs (protocol 3.1). q is MuJoCo's knee angle, positive = extension; flexion theta = -q.
  J(q) = dL/dq is the signed lever arm, v = J qdot the actuator speed, tau = J F the knee torque.
  So tau * qdot = F * v. The actuator drives when F v > 0 and brakes when F v < 0.

Force-speed limit (3.4), separate signed bounds, continuous at v = 0:
  F_upper = +Fmax clip((1 - v/v0)/(1 - kappa), 0, 1),   F_lower = -Fmax clip((1 + v/v0)/(1 - kappa), 0, 1).

Order inside each 3 ms physics step: lag on the torque command -> request F = tau/J -> clip -> tau = J F.
The clip is evaluated in torque units (bounds times |J|), so a command inside the bounds passes through
unchanged to the last bit.
"""
import math
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments", "experiments/phase2"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import actuator as A  # noqa: E402

INF = float("inf")
B_CRANK, D_PIVOT, PHI0 = 0.047, 0.259, math.radians(27.045)   # m, m, rad
KAPPA = 0.38                       # corner speed / no-load speed
TAU_MAX = 80.0                     # Nm, Humanoid-v5's own knee limit (gear 200 x ctrl 0.4)
KNEE_GEAR = 200.0
THETA_WALK = math.radians(0.7)     # flexion at which "walking-matched" equals the rotary knee
R_FLOOR = 0.05 * B_CRANK
KNEES = np.array(A.GROUPS["knees"])                    # actuator indices, right then left
KNEE_JOINTS = ("right_knee", "left_knee")
GEOMETRIES = ("rotary", "peak", "walking")


def length(theta):
    return np.sqrt(B_CRANK**2 + D_PIVOT**2 - 2 * B_CRANK * D_PIVOT * np.cos(PHI0 + theta))


def arm_raw(theta):
    """r = dL/dtheta of the crank, without the floor."""
    return B_CRANK * D_PIVOT * np.sin(PHI0 + theta) / length(theta)


RHO = float(arm_raw(THETA_WALK) / B_CRANK)             # 0.5518


@dataclass
class Condition:
    """One experimental condition. fc: Hz per joint group (missing group = ideal), or a 17-vector."""
    name: str = "ideal"
    fc: object = field(default_factory=dict)
    knee: str = "none"             # none | rotary | peak | walking
    torque_scale: float = 1.0
    omega0: float = INF            # no-load knee speed of the rotary reference (rad/s)
    compensated: bool = True       # the controller knows J(q)
    reflected_mass: float = 0.0    # kg at the actuator of the rotary / peak-matched drive
    delay_ms: float = 0.0          # pure delay of the command, whole 3 ms steps (Phase 4 held-out test)

    def fc_vector(self):
        if isinstance(self.fc, dict):
            v = np.full(17, INF)
            for g, f in self.fc.items():
                v[A.GROUPS[g] if g in A.GROUPS else [A.ACTUATORS.index(n) for n in AXES[g]]] = f
            return v
        return np.asarray(self.fc, float)


AXES = {"hip_x": ("right_hip_x", "left_hip_x"), "hip_z": ("right_hip_z", "left_hip_z"),
        "hip_y": ("right_hip_y", "left_hip_y"), "abdomen_x": ("abdomen_x",),
        "abdomen_y": ("abdomen_y",), "abdomen_z": ("abdomen_z",)}


class Knee:
    """Vectorized knee transmission. All arrays run over knees (or over test samples)."""

    def __init__(self, geometry, torque_scale=1.0, omega0=INF):
        assert geometry in GEOMETRIES
        self.geometry, self.omega0 = geometry, omega0
        gearing = RHO if geometry == "walking" else 1.0     # finer screw lead: force / rho, speed * rho
        self.f_max = torque_scale * TAU_MAX / B_CRANK / gearing
        self.v0 = omega0 * B_CRANK * gearing
        self.r_ref = B_CRANK * gearing                       # arm at which this drive equals the rotary knee
        self.tau_ref = torque_scale * TAU_MAX                # f_max * r_ref, kept exact

    def jac(self, q):
        """Signed lever arm J(q) = dL/dq (m), and whether the floor was used."""
        q = np.asarray(q, float)
        if self.geometry == "rotary":
            return np.full(q.shape, -B_CRANK), np.zeros(q.shape, bool)
        r = arm_raw(-q)
        return -np.maximum(r, R_FLOOR), r < R_FLOOR

    def torque_bounds(self, q, qd):
        """(lower, upper) knee torque from the signed force bounds."""
        J, floored = self.jac(q)
        t_max = self.tau_ref * (np.abs(J) / self.r_ref)
        if math.isinf(self.v0):
            return -t_max, t_max, J, floored
        x = J * np.asarray(qd, float) / self.v0              # v / v0
        up = np.clip((1 - x) / (1 - KAPPA), 0, 1)            # F_upper / Fmax
        lo = np.clip((1 + x) / (1 - KAPPA), 0, 1)            # -F_lower / Fmax
        # J < 0: a positive (pushing) force gives a negative knee torque, so the bounds swap
        return -t_max * up, t_max * lo, J, floored

    def apply(self, tau_cmd, q, qd, compensated=True):
        """(applied torque, torque requested before the limits, lower, upper, J, floor used)."""
        lo, hi, J, floored = self.torque_bounds(q, qd)
        t = np.asarray(tau_cmd, float)
        if not compensated:                                  # controller assumes the constant matched arm
            t = t * (np.abs(J) / self.r_ref)
        return np.minimum(np.maximum(t, lo), hi), t, lo, hi, J, floored


def contact_wrench(m, d):
    """cfrc_ext from contacts alone, in MuJoCo's own convention (check V11)."""
    ext, f = np.zeros((m.nbody, 6)), np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        mujoco.mj_contactForce(m, d, i, f)
        R = con.frame.reshape(3, 3)
        F, T = R.T @ f[:3], R.T @ f[3:]
        for geom, sign in ((con.geom1, -1), (con.geom2, 1)):
            b = m.geom_bodyid[geom]
            if b:
                ext[b, :3] += sign * (T + np.cross(con.pos - d.subtree_com[m.body_rootid[b]], F))
                ext[b, 3:] += sign * F
    return ext


class MixedActuators:
    """Installs a Condition in one Gymnasium Humanoid-v5 env by replacing its motor step (as in Phase 2)."""

    def __init__(self, env, cond, log=False):
        self.u, self.cond, self.log = env.unwrapped, cond, log
        fc = cond.fc_vector()
        self.alpha = np.array([A.alpha_of(f) for f in fc])
        self.g = np.array([A.g_of(f) for f in fc])
        self.ideal = self.alpha == 1.0
        self.knee = None if cond.knee == "none" else Knee(cond.knee, cond.torque_scale, cond.omega0)
        m = self.u.model
        self.qadr = np.array([m.joint(n).qposadr[0] for n in KNEE_JOINTS])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in KNEE_JOINTS])
        assert [m.actuator(int(i)).name for i in KNEES] == list(KNEE_JOINTS)
        assert np.all(m.actuator_gear[KNEES, 0] == KNEE_GEAR)
        if self.knee is not None and not cond.compensated:
            m.actuator_ctrlrange[KNEES] = [-2.0, 2.0]        # this diagnostic may exceed 80 Nm (protocol 3.6)
        # MuJoCo reports a tendon's inertia force as an external force on thigh and shin; the policy would see it as contact
        self.tendon_inertia = bool(np.any(m.tendon_armature > 0))
        self.reset_state()
        self.u._step_mujoco_simulation = self._step

    def reset_state(self):
        self.a = np.zeros(17)
        self.buf = deque(np.zeros(17) for _ in range(round(self.cond.delay_ms / 1000 / A.H)))
        self.n_sub = self.n_floor = self.n_cut = 0
        self.lost = self.asked = 0.0
        self.trace = {k: [] for k in ("u", "applied", "q", "qd", "lo", "hi", "force")}

    def _step(self, ctrl, n_frames):
        m, d = self.u.model, self.u.data
        c = np.asarray(ctrl, np.float64)
        for _ in range(n_frames):
            u = c
            if self.buf:
                self.buf.append(c); u = self.buf.popleft()
            applied = np.where(self.ideal, u, u + (self.a - u) * self.g)
            self.a = np.where(self.ideal, u, self.a + self.alpha * (u - self.a))
            if self.knee is not None:
                q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
                want = np.clip(applied[KNEES], -A.CTRL_MAX, A.CTRL_MAX) * KNEE_GEAR
                got, asked, lo, hi, _, fl = self.knee.apply(want, q, qd, self.cond.compensated)
                new = got != want
                applied[KNEES[new]] = got[new] / KNEE_GEAR   # untouched commands keep every bit
                self.n_floor += int(fl.sum()); self.n_cut += int((got != asked).sum())
                self.lost += float(np.abs(asked - got).sum()); self.asked += float(np.abs(asked).sum())
                if self.log:
                    self.trace["lo"].append(lo); self.trace["hi"].append(hi)
            if self.log:
                self.trace["q"].append(d.qpos[self.qadr].copy()); self.trace["qd"].append(d.qvel[self.vadr].copy())
            d.ctrl[:] = applied
            mujoco.mj_step(m, d)
            self.n_sub += 1
            if self.log:
                self.trace["u"].append(c.copy()); self.trace["applied"].append(np.clip(applied, *m.actuator_ctrlrange.T))  # MuJoCo clips too
                self.trace["force"].append(d.actuator_force.copy())
        d.ctrl[:] = c                                        # the reward uses the commanded action (Phase 2 rule)
        mujoco.mj_rnePostConstraint(m, d)
        if self.tendon_inertia:
            d.cfrc_ext[:] = contact_wrench(m, d)


def humanoid_xml():
    import gymnasium
    return str(Path(gymnasium.__file__).parent / "envs/mujoco/assets/humanoid.xml")


def spec_with_linear_knees(armature=0.0, motor=False):
    """Humanoid-v5 plus a massless tendon per knee along the actuator's line (for V3, V4, V8 and reflected inertia)."""
    spec = mujoco.MjSpec.from_file(humanoid_xml())
    for side in ("right", "left"):
        thigh, shin = spec.body(f"{side}_thigh"), spec.body(f"{side}_shin")
        knee = np.array(shin.pos) + [0, 0, 0.02]             # joint anchor in the thigh frame (joint pos 0 0 .02)
        thigh.add_site(name=f"{side}_pivot", pos=(knee + [0, 0, D_PIVOT]).tolist())
        shin.add_site(name=f"{side}_crank", pos=[B_CRANK * math.sin(PHI0), 0, 0.02 + B_CRANK * math.cos(PHI0)])
        t = spec.add_tendon(name=f"{side}_linear")
        t.wrap_site(f"{side}_pivot"); t.wrap_site(f"{side}_crank")
        t.armature = armature
        if motor:
            a = spec.add_actuator(name=f"{side}_linear", target=f"{side}_linear", trntype=mujoco.mjtTrn.mjTRN_TENDON)
            a.gear[0] = 1.0                                  # ctrl is the actuator force in N
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return spec


_XML_CACHE = {}


def reflected_xml(knee, mass):
    """Humanoid-v5's own file with reflected inertia added. Text edits keep every other number as it is
    (exporting a spec rounds to 6 digits; check V8 caught that)."""
    if (knee, mass) not in _XML_CACHE:
        import os
        import tempfile
        t = Path(humanoid_xml()).read_text()

        def swap(old, new, count=1):
            nonlocal t
            assert t.count(old) == count, (old, t.count(old))
            t = t.replace(old, new)

        if knee in ("peak", "walking"):
            m = mass / (RHO**2 if knee == "walking" else 1.0)
            for side in ("right", "left"):
                shin = next(x for x in re.findall(r"<body [^>]*>", t) if f'name="{side}_shin"' in x)
                pos = [float(x) for x in re.search(r'pos="([^"]+)"', shin).group(1).split()]
                pivot = (pos[0], pos[1], pos[2] + 0.02 + D_PIVOT)
                crank = (B_CRANK * math.sin(PHI0), 0.0, 0.02 + B_CRANK * math.cos(PHI0))
                site = '<site name="{}_{}" pos="{!r} {!r} {!r}"/>'
                swap(shin, site.format(side, "pivot", *pivot) + shin + site.format(side, "crank", *crank))
            swap("</tendon>", "".join(f'<spatial name="{s}_linear" armature="{m!r}"><site site="{s}_pivot"/><site site="{s}_crank"/></spatial>'
                                      for s in ("right", "left")) + "</tendon>")
        else:
            for n in KNEE_JOINTS:
                tag = next(x for x in re.findall(r"<joint [^>]*>", t) if f'name="{n}"' in x)
                swap(tag, tag.replace('armature="0.0060"', f'armature="{0.006 + mass * B_CRANK**2!r}"'))
        fd, path = tempfile.mkstemp(suffix=".xml")
        os.write(fd, t.encode()); os.close(fd)
        _XML_CACHE[knee, mass] = path
    return _XML_CACHE[knee, mass]


def make_env(cond, log=False):
    import gymnasium as gym
    if cond.reflected_mass:
        env = gym.make("Humanoid-v5", xml_file=reflected_xml(cond.knee, cond.reflected_mass))
    else:
        env = gym.make("Humanoid-v5")
    return env, MixedActuators(env, cond, log)


def reset(env, act, seed):
    act.reset_state()
    return env.reset(seed=seed)
