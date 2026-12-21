"""Step 1 of the SB3 reference comparison (WSL / JAX side).

Creates a test case at Humanoid-v5 size (obs 348, act 17, 256x256 networks, batch 256):
initial parameters, 3 batches and the reparameterisation noise for 3 updates. Then runs our
3 updates and saves losses, first-update gradients and final parameters.

  ~/telos-mjx/bin/python tests/reference/make_case.py        (writes tests/reference/out/case.npz, ours.npz)
  .venv/Scripts/python.exe tests/reference/sb3_reference.py  (Windows: writes out/sb3.npz)
  ~/telos-mjx/bin/python tests/reference/compare.py
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from telos_sac.sac import SACConfig, init_state, update_with_noise  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)


def flatten(state):
    d = {}
    for i, l in enumerate(state.actor["trunk"]):
        d[f"actor.trunk.{i}.W"], d[f"actor.trunk.{i}.b"] = l["W"], l["b"]
    for h in ("mu", "log_std"):
        d[f"actor.{h}.W"], d[f"actor.{h}.b"] = state.actor[h]["W"], state.actor[h]["b"]
    for name, crit in (("critic", state.critic), ("critic_target", state.critic_target)):
        for q, layers in enumerate(crit):
            for i, l in enumerate(layers):
                d[f"{name}.{q}.{i}.W"], d[f"{name}.{q}.{i}.b"] = l["W"], l["b"]
    d["log_alpha"] = state.log_alpha
    return {k: np.asarray(v) for k, v in d.items()}


def flatten_grads(g):
    d = {"alpha": np.asarray(g["alpha"]), "target_y": np.asarray(g["target_y"])}
    for i, l in enumerate(g["actor"]["trunk"]):
        d[f"actor.trunk.{i}.W"], d[f"actor.trunk.{i}.b"] = l["W"], l["b"]
    for h in ("mu", "log_std"):
        d[f"actor.{h}.W"], d[f"actor.{h}.b"] = g["actor"][h]["W"], g["actor"][h]["b"]
    for q, layers in enumerate(g["critic"]):
        for i, l in enumerate(layers):
            d[f"critic.{q}.{i}.W"], d[f"critic.{q}.{i}.b"] = l["W"], l["b"]
    return {k: np.asarray(v) for k, v in d.items()}


def main():
    for name, sb3_eps in (("ours", 1e-6), ("ours_exact", 0.0)):
        run(SACConfig(obs_dim=348, act_dim=17, logp_sb3_eps=sb3_eps), name)


def run(cfg, name):
    state = init_state(cfg, jax.random.PRNGKey(42))
    rng = np.random.default_rng(0)
    B, U = cfg.batch_size, 3
    case = {f"init.{k}": v for k, v in flatten(state).items()}
    for u in range(U):
        case[f"b{u}.obs"] = rng.normal(size=(B, 348)).astype(np.float32)
        case[f"b{u}.act"] = rng.uniform(-1, 1, size=(B, 17)).astype(np.float32)
        case[f"b{u}.rew"] = rng.normal(5, 2, size=B).astype(np.float32)
        case[f"b{u}.next_obs"] = rng.normal(size=(B, 348)).astype(np.float32)
        case[f"b{u}.terminated"] = (rng.random(B) < 0.1).astype(np.float32)
        case[f"b{u}.eps_cur"] = rng.normal(size=(B, 17)).astype(np.float32)
        case[f"b{u}.eps_next"] = rng.normal(size=(B, 17)).astype(np.float32)
    np.savez(OUT / "case.npz", **case)

    ours = {}
    for u in range(U):
        batch = {k: jnp.asarray(case[f"b{u}.{k}"]) for k in ("obs", "act", "rew", "next_obs", "terminated")}
        state, m, g = update_with_noise(cfg, state, batch, jnp.asarray(case[f"b{u}.eps_cur"]),
                                        jnp.asarray(case[f"b{u}.eps_next"]), return_grads=True)
        for k in ("critic_loss", "actor_loss", "alpha_loss", "alpha"):
            ours[f"u{u}.{k}"] = np.asarray(m[k])
        if u == 0:
            ours.update({f"grad.{k}": v for k, v in flatten_grads(g).items()})
    ours.update({f"final.{k}": v for k, v in flatten(state).items()})
    np.savez(OUT / f"{name}.npz", **ours)
    print("wrote", OUT / f"{name}.npz")


if __name__ == "__main__":
    main()
