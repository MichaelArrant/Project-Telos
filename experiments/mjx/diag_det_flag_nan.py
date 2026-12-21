import os, sys, time
sys.path.insert(0, "src")
import jax, jax.numpy as jnp
from telos_sac import envs
env = envs.MJXHumanoid()
reset_fn, step_fn = envs.make_vec(env, 4)
carry = reset_fn(jax.random.PRNGKey(0))
print("flags:", os.environ.get("XLA_FLAGS"), "reset obs finite:", bool(jnp.isfinite(carry[1]).all()),
      "z:", carry[0].pipeline_state.qpos[:, 2])
st = jax.jit(step_fn)
for i in range(3):
    t = time.time()
    carry, tr, info = st(carry, jnp.zeros((4, 17)), jax.random.PRNGKey(i + 1))
    jax.block_until_ready(tr["rew"])
    print(i, "rew", tr["rew"], "term", tr["terminated"], "next_obs finite", bool(jnp.isfinite(tr["next_obs"]).all()),
          f"{time.time()-t:.2f}s")
# single env, no vec wrapper
s = env.env.reset(jax.random.PRNGKey(0))
s2 = jax.jit(env.env.step)(s, jnp.zeros(17))
print("raw step reward", s2.reward, "done", s2.done, "z", s2.pipeline_state.qpos[2])
