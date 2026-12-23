"""Phase 2 actuator-bandwidth model (D012): exact first-order lag at the 3 ms physics step.

Model, per actuator i:   tau * da/dt = u - a,   tau = 1 / (2*pi*fc)
  u  = the scaled command the policy sends (MuJoCo ctrl, range +-0.4). It is held constant over the
       5 physics substeps of one policy step (zero-order hold), exactly as in Gymnasium.
  a  = realized activation. It replaces ctrl BEFORE the existing transmission, so the joint torque is
       gear * a, the same transmission as the nominal model (no new torque limit).

Exact state update for a held input over one physics step h = 0.003 s:
       a[k+1] = a[k] + alpha * (u[k] - a[k]),   alpha = 1 - exp(-h / tau)
MuJoCo applies ONE constant force per physics step, so a value must be chosen for the step. Options:
  mode "mean"  (primary, D012 timing check): the exact mean of the continuous a(t) over the step,
               a_mean = u + (a[k] - u) * g,  g = (tau / h) * (1 - exp(-h / tau)).
               The force impulse per step equals the continuous filter's. No timing bias.
  mode "end"   a[k+1]: equals MuJoCo's native dyntype="filterexact" with actearly="true" (Euler
               integrator, verified to 1e-13). Leads the continuous filter by about h/2 = 1.5 ms.
  mode "start" a[k]: equals native filterexact with actearly="false". Lags by about h/2, i.e. it adds
               one physics step of delay relative to "end".
The verification (results/phase2/verification/timing_vs_fine_reference.json) replays the same commands
against a 100x finer reference: "mean" is within the time-step floor; "end" and "start" are ~28x farther.
fc = inf (or None) is the nominal actuator: a = u exactly, and the code takes the original path.
Activation starts at 0 at every reset (D012 condition 4).

The reward is unchanged: Humanoid-v5 computes ctrl_cost from data.ctrl after the step, so the commanded
action is written back into data.ctrl after the substeps (verified in V4).
Realized activation and actuator force are logged separately when requested.
"""
import math

import mujoco
import numpy as np

H = 0.003          # physics step (s), Humanoid-v5
FRAME_SKIP = 5     # substeps per policy step -> 15 ms, 66.7 Hz policy rate
CTRL_MAX = 0.4
GEAR = np.array([100, 100, 100, 100, 100, 300, 200, 100, 100, 300, 200, 25, 25, 25, 25, 25, 25], float)
ACTUATORS = ["abdomen_y", "abdomen_z", "abdomen_x",
             "right_hip_x", "right_hip_z", "right_hip_y", "right_knee",
             "left_hip_x", "left_hip_z", "left_hip_y", "left_knee",
             "right_shoulder1", "right_shoulder2", "right_elbow",
             "left_shoulder1", "left_shoulder2", "left_elbow"]
# Humanoid-v5 has no ankle actuators (D012 condition 7).
GROUPS = {"abdomen": [0, 1, 2], "hips": [3, 4, 5, 7, 8, 9], "knees": [6, 10], "arms": list(range(11, 17))}


def is_nominal(fc):
    return fc is None or not np.isfinite(fc)


def tau_of(fc):
    return 1.0 / (2.0 * math.pi * fc)


def alpha_of(fc, h=H):
    return 1.0 if is_nominal(fc) else 1.0 - math.exp(-h / tau_of(fc))


def g_of(fc, h=H):
    if is_nominal(fc):
        return 0.0
    tau = tau_of(fc)
    return (tau / h) * (1.0 - math.exp(-h / tau))


def filter_update(a, u, alpha):
    """Exact state update over one physics step: returns a[k+1]."""
    if alpha == 1.0:
        return np.array(u, dtype=np.float64, copy=True)
    return a + alpha * (u - a)


def substep(a, u, alpha, g, mode="mean"):
    """One physics step. Returns (a[k+1], value applied during this step)."""
    a_next = filter_update(a, u, alpha)
    if alpha == 1.0 or mode == "end":
        return a_next, a_next
    if mode == "start":
        return a_next, np.array(a, copy=True)
    return a_next, u + (a - u) * g


class FilteredActuators:
    """Installs the filter into one Gymnasium Humanoid-v5 env by replacing _step_mujoco_simulation.

    env.step(action) then behaves exactly like Humanoid-v5, except that each physics substep
    applies the filtered activation instead of the raw command. log=True records, per substep,
    the command u, the applied activation and data.actuator_force (force applied in that substep).
    """

    def __init__(self, env, fc, log=False, mode="mean"):
        self.u_env = env.unwrapped
        self.fc, self.alpha, self.g, self.log, self.mode = fc, alpha_of(fc), g_of(fc), log, mode
        nu = self.u_env.model.nu
        self.a = np.zeros(nu)
        self.trace_u, self.trace_a, self.trace_f = [], [], []
        self._orig = self.u_env._step_mujoco_simulation
        self.u_env._step_mujoco_simulation = self._step_sim

    def reset_state(self):
        self.a = np.zeros_like(self.a)
        self.trace_u, self.trace_a, self.trace_f = [], [], []

    def _step_sim(self, ctrl, n_frames):
        if self.alpha == 1.0 and not self.log:
            return self._orig(ctrl, n_frames)          # nominal: original code path, bit-identical
        m, d = self.u_env.model, self.u_env.data
        u = np.asarray(ctrl, dtype=np.float64)
        for _ in range(n_frames):
            self.a, applied = substep(self.a, u, self.alpha, self.g, self.mode)
            d.ctrl[:] = applied
            mujoco.mj_step(m, d)
            if self.log:
                self.trace_u.append(u.copy()); self.trace_a.append(applied.copy())
                self.trace_f.append(d.actuator_force.copy())
        # Humanoid-v5's ctrl_cost reads data.ctrl after the step. Restore the COMMANDED action so the
        # reward is computed exactly as in the nominal env (D012 condition 5). The next substep
        # overwrites ctrl again, so this does not affect the physics.
        d.ctrl[:] = u
        mujoco.mj_rnePostConstraint(m, d)

    def traces(self):
        return np.array(self.trace_u), np.array(self.trace_a), np.array(self.trace_f)


def make_env(fc, log=False, mode="mean"):
    """Humanoid-v5 with the filter installed. Use reset(env, filt, seed) to reset both."""
    import gymnasium as gym
    env = gym.make("Humanoid-v5")
    return env, FilteredActuators(env, fc, log, mode)


def reset(env, filt, seed):
    filt.reset_state()
    return env.reset(seed=seed)


def native_filter_model(fc, actearly, integrator=None, xml=None):
    """Humanoid-v5 model with MuJoCo's own dyntype=filterexact on every actuator (cross-check only)."""
    import gymnasium
    from pathlib import Path
    xml = xml or str(Path(gymnasium.__file__).parent / "envs/mujoco/assets/humanoid.xml")
    spec = mujoco.MjSpec.from_file(xml)
    for act in spec.actuators:
        act.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
        act.dynprm[0] = tau_of(fc)
        act.actearly = 1 if actearly else 0
    m = spec.compile()
    if integrator is not None:
        m.opt.integrator = integrator
    return m


def plain_model(integrator=None, xml=None):
    import gymnasium
    from pathlib import Path
    xml = xml or str(Path(gymnasium.__file__).parent / "envs/mujoco/assets/humanoid.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    if integrator is not None:
        m.opt.integrator = integrator
    return m
