"""Stage 2A: unit check of the MJX filter (WSL). Constant command from rest: the carried activation after
N policy steps must equal u * (1 - (1 - alpha)^(5N)), as in the CPU model; nominal path has no state."""
import json, math, sys
from pathlib import Path
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mjx"))
from telos_humanoid_mjx import TelosHumanoidV5
out = {}
for fc in (20.0, 6.0, 3.0):
    env = TelosHumanoidV5(fc=fc)
    s = env.reset(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    u = jnp.full(17, 0.2)
    for n in range(1, 11):
        s = step(s, u)
    al = 1 - math.exp(-0.003 * 2 * math.pi * fc)
    exact = 0.2 * (1 - (1 - al) ** 50)
    err = float(jnp.max(jnp.abs(s.info["act"] - exact)))
    out[str(fc)] = {"act_after_10_steps": float(s.info["act"][0]), "exact": exact, "abs_err": err, "pass": err < 1e-6}
    print(fc, out[str(fc)], flush=True)
env = TelosHumanoidV5()
s = env.reset(jax.random.PRNGKey(0))
out["nominal_info_empty"] = s.info == {}
print(out["nominal_info_empty"])
p = Path(__file__).resolve().parents[2] / "results/phase2/verification/mjx_filter_unit.json"
p.write_text(json.dumps(out, indent=1))
