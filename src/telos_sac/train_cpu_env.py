"""Our JAX SAC learner on ONE Gymnasium Humanoid-v5 env (CPU MuJoCo), i.e. SB3's exact data regime:
1 env, 1 transition -> 1 gradient update, same warm-up, same evaluation (10 dev seeds on CPU).

Purpose (E017): separate "our SAC implementation" from "the MJX / 256-parallel-env setup". If this run
matches SB3, the implementation is fine over long horizons and the Stage 2 gap comes from the setup.
If it does not, the gap is in the learner itself.

Per env step, a single jitted call stores the transition, does one SAC update (after learning_starts)
and samples the next action, so Python overhead is one dispatch per step.

Usage (WSL venv):
  PYTHONPATH=src python -m telos_sac.train_cpu_env --run-name sac_jax_cpu1env_s0 --seed 0 --total-steps 1000000
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "jax_telos"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)

from . import replay  # noqa: E402
from .sac import SACConfig, act, init_state, update  # noqa: E402
from .train import dedupe_buffers  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EVAL_SEEDS = list(range(1000, 1010))
ACT_SCALE = 0.4


def evaluate(actor_np_fn):
    env = gym.make("Humanoid-v5")
    rows = []
    for s in EVAL_SEEDS:
        o, _ = env.reset(seed=s)
        ret, t, vx = 0.0, 0, []
        while True:
            o, r, term, trunc, info = env.step(actor_np_fn(o))
            ret += r; t += 1; vx.append(info["x_velocity"])
            if term or trunc:
                break
        rows.append((ret, t, not term, float(np.mean(vx))))
    env.close()
    r = np.array(rows, dtype=np.float64)
    return {"return_mean": r[:, 0].mean(), "return_std": r[:, 0].std(), "length_mean": r[:, 1].mean(),
            "survival_rate": r[:, 2].mean(), "speed_mean": r[:, 3].mean()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--log-every", type=int, default=5_000)
    a = p.parse_args()

    run_dir = REPO / "runs" / a.run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; refusing to overwrite")
    (run_dir / "checkpoints").mkdir(parents=True)
    env = gym.make("Humanoid-v5")
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    sc = SACConfig(obs_dim=obs_dim, act_dim=act_dim)
    (run_dir / "config.json").write_text(json.dumps({"script": "telos_sac.train_cpu_env", **vars(a),
                                                     "sac": sc.to_dict(), "env": "gymnasium Humanoid-v5 (CPU)",
                                                     "num_envs": 1, "utd": 1.0}, indent=2))

    key = jax.random.PRNGKey(a.seed)
    key, k0 = jax.random.split(key)
    state = init_state(sc, k0)
    buf = replay.init_buffer(a.buffer_size, obs_dim, act_dim)
    state, buf = dedupe_buffers((state, buf))

    # donate state + buffer so the 1M-transition buffer is updated in place (E012)
    @partial(jax.jit, donate_argnums=(0, 1))
    def step(state, buf, obs, act_, rew, next_obs, term, trunc, do_update, key):
        k_upd, k_b, k_act = jax.random.split(key, 3)
        buf = replay.add_batch(buf, obs[None], act_[None], rew[None], next_obs[None], term[None], trunc[None])
        new_state, m = update(sc, state, replay.sample(buf, k_b, sc.batch_size), k_upd)
        state = jax.tree.map(lambda n, o: jnp.where(do_update, n, o), new_state, state)
        a_next = act(sc, state.actor, next_obs[None], k_act)[0]
        return state, buf, a_next, m

    def actor_np(actor):
        L = [(np.asarray(l["W"]), np.asarray(l["b"])) for l in actor["trunk"]]
        W, b = np.asarray(actor["mu"]["W"]), np.asarray(actor["mu"]["b"])

        def f(o):
            h = np.asarray(o, np.float32)
            for w, bb in L:
                h = np.maximum(h @ w + bb, 0.0)
            return (ACT_SCALE * np.tanh(h @ W + b)).astype(np.float32)
        return f

    rng = np.random.default_rng(a.seed)
    obs, _ = env.reset(seed=a.seed)
    a_cur = rng.uniform(-1, 1, act_dim).astype(np.float32)
    prog = open(run_dir / "progress.csv", "w", newline="")
    evf = open(run_dir / "evals.csv", "w", newline="")
    pw = ew = None
    t0 = time.time(); eval_s = 0.0
    ep_ret, ep_len, done_eps = 0.0, 0, []
    m = {}
    for t in range(1, a.total_steps + 1):
        next_obs, r, term, trunc, info = env.step(ACT_SCALE * a_cur)
        key, k = jax.random.split(key)
        state, buf, a_pol, m = step(state, buf, jnp.asarray(obs, jnp.float32), jnp.asarray(a_cur),
                                    jnp.float32(r), jnp.asarray(next_obs, jnp.float32), jnp.float32(term),
                                    jnp.float32(trunc), jnp.bool_(t > a.learning_starts), k)
        ep_ret += r; ep_len += 1
        if term or trunc:
            done_eps.append((ep_ret, ep_len, term))
            ep_ret, ep_len = 0.0, 0
            obs, _ = env.reset()
        else:
            obs = next_obs
        a_cur = (np.asarray(a_pol) if t >= a.learning_starts else rng.uniform(-1, 1, act_dim)).astype(np.float32)
        if t % a.log_every == 0:
            mm = {k_: float(v) for k_, v in jax.device_get(m).items()}
            row = {"env_steps": t, "wall_s": round(time.time() - t0, 1),
                   "env_steps_per_s": round(t / (time.time() - t0 - eval_s), 1), "episodes": len(done_eps),
                   "ep_return": float(np.mean([e[0] for e in done_eps])) if done_eps else float("nan"),
                   "ep_len": float(np.mean([e[1] for e in done_eps])) if done_eps else float("nan"), **mm}
            done_eps = []
            if pw is None:
                pw = csv.DictWriter(prog, fieldnames=list(row)); pw.writeheader()
            pw.writerow(row); prog.flush()
        if t % a.eval_every == 0:
            te = time.time()
            actor = jax.device_get(state.actor)
            ev = evaluate(actor_np(actor))
            eval_s += time.time() - te
            erow = {"env_steps": t, "wall_s": round(time.time() - t0, 1), **{k_: float(v) for k_, v in ev.items()},
                    "alpha": float(m.get("alpha", np.nan)) if m else float("nan")}
            if ew is None:
                ew = csv.DictWriter(evf, fieldnames=list(erow)); ew.writeheader()
            ew.writerow(erow); evf.flush()
            with open(run_dir / "checkpoints" / f"actor_{t}.pkl", "wb") as f:
                pickle.dump(actor, f)
            print(f"[{a.run_name}] {t:>8} eval {ev['return_mean']:7.0f} surv {ev['survival_rate']:.0%} "
                  f"speed {ev['speed_mean']:.2f}  {t / (time.time() - t0 - eval_s):.0f} steps/s", flush=True)
    wall = time.time() - t0
    summ = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "env_steps": a.total_steps,
            "wall_time_s": round(wall, 1), "eval_time_s": round(eval_s, 1),
            "env_steps_per_s_overall": round(a.total_steps / wall, 1)}
    (run_dir / "run_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
