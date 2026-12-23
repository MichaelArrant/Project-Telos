"""Phase 3 smoke test (WSL): the training env under a fixed and a randomized bandwidth. Checks that the
vectorised step runs, that randomized fc lies in range and differs across envs, and is redrawn at reset."""
import json, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from telos_sac import envs
out, t0 = {}, time.time()
env = envs.MJXHumanoid(fc_range=(3.0, 30.0))
reset_fn, step_fn = envs.make_vec(env, 64)
carry = reset_fn(jax.random.PRNGKey(0))
fc0 = np.array(carry[0].info["fc"])
step = jax.jit(step_fn)
done_any = np.zeros(64, bool)
for i in range(60):
    k = jax.random.PRNGKey(i + 1)
    carry, tr, info = step(carry, jax.random.uniform(k, (64, 17), minval=-1, maxval=1), k)
    done_any |= np.array(info["done"])
fc1 = np.array(carry[0].info["fc"])
out = {"fc_min": float(fc0.min()), "fc_max": float(fc0.max()), "fc_median": float(np.median(fc0)),
       "distinct": int(len(np.unique(fc0))), "episodes_reset": int(done_any.sum()),
       "redrawn_on_reset": bool(np.all(fc1[done_any] != fc0[done_any])), "kept_without_reset": bool(np.all(fc1[~done_any] == fc0[~done_any])),
       "finite": bool(np.isfinite(np.array(tr["next_obs"])).all()), "wall_s": round(time.time() - t0, 1)}
print(out)
(ROOT / "results/phase3").mkdir(parents=True, exist_ok=True)
(ROOT / "results/phase3/smoke_env.json").write_text(json.dumps(out, indent=1))
