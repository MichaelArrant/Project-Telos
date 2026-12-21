import sys, time
from pathlib import Path
sys.path.insert(0, "src")
import jax, jax.numpy as jnp
jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "jax_telos"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
from telos_sac import envs
env = envs.MJXHumanoid()
for n in (128, 256, 512, 1024):
    reset_fn, step_fn = envs.make_vec(env, n)
    v_reset = jax.jit(jax.vmap(env.reset)); v_step = jax.jit(jax.vmap(env.step))
    st = jax.jit(step_fn)
    carry = reset_fn(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), n)
    a = jnp.zeros((n, 17))
    for name, f in (("raw step", lambda: v_step(carry[0], a)), ("reset", lambda: v_reset(keys)),
                    ("wrapped step+reset", lambda: st(carry, a, jax.random.PRNGKey(2)))):
        t = time.time(); jax.block_until_ready(f()); c = time.time() - t
        t = time.time()
        for _ in range(10): out = f()
        jax.block_until_ready(out); dt = (time.time() - t) / 10
        print(f"n={n:4d} {name:20s} compile+first {c:6.1f}s  per call {dt*1000:7.1f} ms  -> {n/dt:8.0f} env steps/s", flush=True)
