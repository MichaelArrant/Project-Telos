"""Humanoid-v5 re-implemented on MJX (GPU), as a Brax-compatible environment.

Goal: match Gymnasium Humanoid-v5 (gymnasium 1.4.0) as closely as MJX allows,
so GPU-trained and CPU-trained policies are comparable:
  * same model file (Gymnasium's humanoid.xml), frame_skip 5 (dt = 0.015 s)
  * same observation (348): qpos[2:], qvel, cinert[1:], cvel[1:], qfrc_actuator[6:], cfrc_ext[1:]
  * same reward: 1.25 * x-velocity of the mass centre + 5 * healthy
                 - 0.1 * sum(ctrl^2) - clip(5e-7 * sum(cfrc_ext^2), max 10)
  * same termination: torso z (qpos[2]) outside (1.0, 2.0)
  * same reset: uniform noise +-0.01 on qpos and qvel

Known, unavoidable differences (record with every cross-simulator result):
  * MJX has no PGS solver: Newton is used (iterations 4, ls_iterations 8 by default;
    1 iteration diverges on this model, see EXPERIMENT_LOG E006). Gymnasium uses PGS, 50 iterations.
  * Integrator: RK4 by default, as in the XML; Euler optional for speed.
  * The reset quaternion is re-normalised after noise (MJX does not normalise).
  * Time limit (1000 steps) is applied by the training/eval wrapper, not here.

Phase 2 (D012): optional actuator-bandwidth filter, fc (Hz). fc=None (default) is the unchanged nominal
env, same code path as before. With fc set, each of the 5 physics substeps applies the exact mean of a
first-order lag's activation over that substep, and the state advances exactly; activation starts at 0
and is carried in state.info["act"]. Same model and code as experiments/phase2/actuator.py (mode "mean").
The reward still uses the commanded action.
"""
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from brax.envs.base import Env, State
from mujoco import mjx

FRAME_SKIP = 5


def gymnasium_humanoid_xml():
    """Path to Gymnasium's humanoid.xml (Windows venv, reachable from WSL)."""
    p = Path(__file__).resolve().parents[2] / ".venv/Lib/site-packages/gymnasium/envs/mujoco/assets/humanoid.xml"
    if not p.exists():
        raise FileNotFoundError(p)
    return str(p)


def load_mj_model(xml=None, integrator="rk4", iterations=4, ls_iterations=8):
    m = mujoco.MjModel.from_xml_path(xml or gymnasium_humanoid_xml())
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.iterations = iterations
    m.opt.ls_iterations = ls_iterations
    m.opt.integrator = {"rk4": mujoco.mjtIntegrator.mjINT_RK4,
                        "euler": mujoco.mjtIntegrator.mjINT_EULER}[integrator]
    return m


class TelosHumanoidV5(Env):
    def __init__(self, xml=None, integrator="rk4", iterations=4, ls_iterations=8,
                 forward_reward_weight=1.25, ctrl_cost_weight=0.1, contact_cost_weight=5e-7,
                 contact_cost_max=10.0, healthy_reward=5.0, healthy_z_range=(1.0, 2.0),
                 reset_noise_scale=1e-2, terminate_when_unhealthy=True, fc=None, fc_range=None, fc_ideal_frac=0.0):
        self.mj_model = load_mj_model(xml, integrator, iterations, ls_iterations)
        self.sys = mjx.put_model(self.mj_model)
        self._init_q = jnp.array(self.mj_model.qpos0)
        self._nq, self._nv, self._nu = self.mj_model.nq, self.mj_model.nv, self.mj_model.nu
        self._mass = jnp.array(self.mj_model.body_mass)
        self.dt = float(self.mj_model.opt.timestep) * FRAME_SKIP
        self.w_fwd, self.w_ctrl, self.w_contact = forward_reward_weight, ctrl_cost_weight, contact_cost_weight
        self.contact_max, self.r_healthy = contact_cost_max, healthy_reward
        self.z_min, self.z_max = healthy_z_range
        self.noise, self.terminate = reset_noise_scale, terminate_when_unhealthy
        self.config = dict(integrator=integrator, iterations=iterations, ls_iterations=ls_iterations)
        self.fc = None if (fc is None or not math.isfinite(fc)) else float(fc)
        # Phase 3 (D013): fc_range=(lo, hi) draws a bandwidth log-uniformly per episode at reset (dynamics
        # randomization). alpha and g are carried per episode in state.info, so both fixed and random use one path.
        self.fc_range = None if fc_range is None else (float(fc_range[0]), float(fc_range[1]))
        self._h = float(self.mj_model.opt.timestep)
        # Phase 3D: share of randomized episodes that get ideal motors (alpha = 1, g = 0).
        self.fc_ideal_frac = float(fc_ideal_frac)
        if self.fc_ideal_frac:
            self.config["fc_ideal_frac"] = self.fc_ideal_frac
        if self.fc is not None:
            self.config["fc"] = self.fc
        if self.fc_range is not None:
            self.config["fc_range"] = list(self.fc_range)

    # --- helpers -----------------------------------------------------------
    def _mass_center_xy(self, d):
        return (jnp.einsum("b,bj->j", self._mass, d.xipos) / self._mass.sum())[:2]

    def _cfrc_ext(self, d):
        return mjx.rne_postconstraint(self.sys, d)._impl.cfrc_ext

    def _obs(self, d, cfrc_ext):
        return jnp.concatenate([d.qpos[2:], d.qvel, d.cinert[1:].ravel(), d.cvel[1:].ravel(),
                                d.qfrc_actuator[6:], cfrc_ext[1:].ravel()])

    def _healthy(self, d):
        z = d.qpos[2]
        return jnp.where((z > self.z_min) & (z < self.z_max), 1.0, 0.0)

    def _metrics(self, **kw):
        keys = ("reward_survive", "reward_forward", "reward_ctrl", "reward_contact",
                "x_position", "x_velocity")
        return {k: kw.get(k, jnp.zeros(())) for k in keys}

    # --- Env interface -----------------------------------------------------
    def reset(self, rng):
        k1, k2 = jax.random.split(rng)
        qpos = self._init_q + jax.random.uniform(k1, (self._nq,), minval=-self.noise, maxval=self.noise)
        qpos = qpos.at[3:7].set(qpos[3:7] / jnp.linalg.norm(qpos[3:7]))
        qvel = jax.random.uniform(k2, (self._nv,), minval=-self.noise, maxval=self.noise)
        d = mjx.make_data(self.sys).replace(qpos=qpos, qvel=qvel)
        d = mjx.forward(self.sys, d)
        obs = self._obs(d, self._cfrc_ext(d))
        zero = jnp.zeros(())
        if self.fc is None and self.fc_range is None:
            info = {}
        else:
            if self.fc_range is not None:
                lo, hi = self.fc_range
                fc = jnp.exp(jnp.log(lo) + (jnp.log(hi) - jnp.log(lo)) * jax.random.uniform(jax.random.fold_in(rng, 7)))
            else:
                fc = jnp.asarray(self.fc)
            tau = 1.0 / (2.0 * jnp.pi * fc)
            h = self._h
            info = {"act": jnp.zeros(self._nu), "alpha": 1.0 - jnp.exp(-h / tau),
                    "g": (tau / h) * (1.0 - jnp.exp(-h / tau)), "fc": fc}
            if self.fc_ideal_frac:
                ideal = jax.random.uniform(jax.random.fold_in(rng, 11)) < self.fc_ideal_frac
                info["alpha"] = jnp.where(ideal, 1.0, info["alpha"])
                info["g"] = jnp.where(ideal, 0.0, info["g"])
                info["fc"] = jnp.where(ideal, jnp.inf, info["fc"])
        return State(d, obs, zero, zero, self._metrics(x_position=qpos[0]), info)

    def step(self, state, action):
        d0 = state.pipeline_state
        xy0 = self._mass_center_xy(d0)
        info = state.info
        if self.fc is None and self.fc_range is None:
            d = d0.replace(ctrl=action)

            def body(d, _):
                return mjx.step(self.sys, d), None

            d, _ = jax.lax.scan(body, d, None, length=FRAME_SKIP)
        else:
            al, g = info["alpha"], info["g"]

            def body(carry, _):
                d, a = carry
                applied = action + (a - action) * g        # exact mean of a(t) over the substep
                a = a + al * (action - a)                  # exact state update
                return (mjx.step(self.sys, d.replace(ctrl=applied)), a), None

            (d, a), _ = jax.lax.scan(body, (d0, info["act"]), None, length=FRAME_SKIP)
            info = {**info, "act": a}
        cfrc = self._cfrc_ext(d)
        xy1 = self._mass_center_xy(d)
        vx = (xy1[0] - xy0[0]) / self.dt
        healthy = self._healthy(d)
        r_fwd = self.w_fwd * vx
        r_alive = self.r_healthy * healthy
        c_ctrl = self.w_ctrl * jnp.sum(jnp.square(action))
        c_contact = jnp.minimum(self.w_contact * jnp.sum(jnp.square(cfrc)), self.contact_max)
        reward = r_fwd + r_alive - c_ctrl - c_contact
        done = (1.0 - healthy) if self.terminate else jnp.zeros(())
        metrics = self._metrics(reward_survive=r_alive, reward_forward=r_fwd, reward_ctrl=-c_ctrl,
                                reward_contact=-c_contact, x_position=d.qpos[0], x_velocity=vx)
        return state.replace(pipeline_state=d, obs=self._obs(d, cfrc), reward=reward,
                             done=done, metrics=metrics, info=info)

    @property
    def observation_size(self):
        return 348

    @property
    def action_size(self):
        return self._nu

    @property
    def backend(self):
        return "mjx"
