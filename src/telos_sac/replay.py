"""GPU ring replay buffer as a pytree (lives entirely on device, works inside jit).

Stores `terminated` and `truncated` separately:
  * terminated (the humanoid fell): the Bellman target does NOT bootstrap.
  * truncated (1000-step time limit): the episode was cut off, the state is not terminal,
    so the target DOES bootstrap from the true next observation (stored before auto-reset).
"""
import jax
import jax.numpy as jnp


def init_buffer(capacity, obs_dim, act_dim):
    z = lambda *s: jnp.zeros(s, jnp.float32)  # noqa: E731
    return {"obs": z(capacity, obs_dim), "act": z(capacity, act_dim), "rew": z(capacity),
            "next_obs": z(capacity, obs_dim), "terminated": z(capacity), "truncated": z(capacity),
            "ptr": jnp.zeros((), jnp.int32), "size": jnp.zeros((), jnp.int32)}


def capacity(buf):
    return buf["rew"].shape[0]


def add_batch(buf, obs, act, rew, next_obs, terminated, truncated):
    """Insert n transitions at the write pointer, wrapping around."""
    cap, n = capacity(buf), rew.shape[0]
    idx = (buf["ptr"] + jnp.arange(n)) % cap
    new = dict(buf)
    for k, v in (("obs", obs), ("act", act), ("rew", rew), ("next_obs", next_obs),
                 ("terminated", terminated), ("truncated", truncated)):
        new[k] = buf[k].at[idx].set(v.astype(jnp.float32))
    new["ptr"] = (buf["ptr"] + n) % cap
    new["size"] = jnp.minimum(buf["size"] + n, cap)
    return new


def sample(buf, key, batch_size):
    """Uniform sample (with replacement) from the filled part of the buffer."""
    idx = jax.random.randint(key, (batch_size,), 0, buf["size"])
    return {k: buf[k][idx] for k in ("obs", "act", "rew", "next_obs", "terminated", "truncated")}
