"""Vectorised environments for SAC, with a time limit and an auto-reset that keeps the
true next observation.

Why not Brax's AutoResetWrapper: it overwrites the observation of a finished episode with
the reset observation, so a truncated transition would bootstrap from the wrong state (Brax's
own SAC therefore drops truncated transitions from the critic loss). Here the transition
always stores the real next observation, and only the *carried* state is reset.

Interface of a base env (single, unbatched):
    reset(key) -> (env_state, obs)
    step(env_state, action_in_[-1,1]) -> (env_state, obs, reward, terminated, info: dict of scalars)
"""
import jax
import jax.numpy as jnp


class Pendulum:
    """Gymnasium Pendulum-v1 dynamics in JAX (sanity task for SAC; 200-step episodes, never terminates)."""
    obs_dim, act_dim, max_steps = 3, 1, 200
    max_speed, max_torque, dt, g, m, l = 8.0, 2.0, 0.05, 10.0, 1.0, 1.0

    def reset(self, key):
        k1, k2 = jax.random.split(key)
        th = jax.random.uniform(k1, minval=-jnp.pi, maxval=jnp.pi)
        thdot = jax.random.uniform(k2, minval=-1.0, maxval=1.0)
        s = jnp.array([th, thdot])
        return s, self._obs(s)

    def _obs(self, s):
        return jnp.array([jnp.cos(s[0]), jnp.sin(s[0]), s[1]])

    def step(self, s, action):
        th, thdot = s
        u = jnp.clip(action[0] * self.max_torque, -self.max_torque, self.max_torque)
        ang = ((th + jnp.pi) % (2 * jnp.pi)) - jnp.pi
        cost = ang ** 2 + 0.1 * thdot ** 2 + 0.001 * u ** 2
        newthdot = thdot + (3 * self.g / (2 * self.l) * jnp.sin(th) + 3.0 / (self.m * self.l ** 2) * u) * self.dt
        newthdot = jnp.clip(newthdot, -self.max_speed, self.max_speed)
        s2 = jnp.array([th + newthdot * self.dt, newthdot])
        return s2, self._obs(s2), -cost, jnp.zeros(()), {}


class MJXHumanoid:
    """Adapter for experiments/mjx/telos_humanoid_mjx.TelosHumanoidV5 (Humanoid-v5 on MJX).
    Policy actions in [-1, 1] are scaled to the actuator range +-0.4, as SB3 does for Box(-0.4, 0.4)."""
    obs_dim, act_dim, max_steps = 348, 17, 1000
    action_scale = 0.4

    def __init__(self, fc=None, fc_range=None, fc_ideal_frac=0.0, **env_kwargs):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "mjx"))
        from telos_humanoid_mjx import TelosHumanoidV5
        self.env = TelosHumanoidV5(fc=fc, fc_range=fc_range, fc_ideal_frac=fc_ideal_frac, **env_kwargs)

    def reset(self, key):
        st = self.env.reset(key)
        return st, st.obs

    def step(self, st, action):
        st = self.env.step(st, action * self.action_scale)
        return st, st.obs, st.reward, st.done, st.metrics


def make_vec(env, n):
    """Batched reset/step with time limit and auto-reset. Returns (reset_fn, step_fn).

    carry = (env_states, obs, t)            t = steps taken in the current episode
    step_fn(carry, actions, key) -> (carry', transition, info)
      transition: obs, act, rew, next_obs (TRUE next obs), terminated, truncated
    """
    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)

    def reset_fn(key):
        states, obs = v_reset(jax.random.split(key, n))
        return states, obs, jnp.zeros(n, jnp.int32)

    def step_fn(carry, actions, key):
        states, obs, t = carry
        states2, next_obs, rew, terminated, info = v_step(states, actions)
        t2 = t + 1
        truncated = jnp.logical_and(t2 >= env.max_steps, terminated < 0.5).astype(jnp.float32)
        done = jnp.logical_or(terminated > 0.5, truncated > 0.5)
        r_states, r_obs = v_reset(jax.random.split(key, n))
        pick = lambda a, b: jnp.where(done.reshape(done.shape + (1,) * (a.ndim - 1)), b, a)  # noqa: E731
        carried_states = jax.tree.map(pick, states2, r_states)
        carried_obs = pick(next_obs, r_obs)
        carried_t = jnp.where(done, 0, t2)
        trans = {"obs": obs, "act": actions, "rew": rew, "next_obs": next_obs,
                 "terminated": terminated.astype(jnp.float32), "truncated": truncated}
        return (carried_states, carried_obs, carried_t), trans, {"done": done, "ep_t": t2, **info}

    return reset_fn, step_fn
