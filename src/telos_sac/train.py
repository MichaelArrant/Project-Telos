"""SAC training loop on vectorised JAX envs (Pendulum sanity task or MJX Humanoid-v5).

Data flow per vector step (N parallel envs):
  act (uniform random before learning_starts, else a ~ pi(.|s)) -> env step -> store N transitions
  -> G = round(N * utd) gradient updates (each samples its own batch).
utd = updates per env transition; SB3 default (train_freq 1, gradient_steps 1) is utd = 1.

K vector steps are fused into one jitted lax.scan ("chunk"); the host only logs between chunks.

Usage (WSL venv):
  python -m telos_sac.train --env pendulum --run-name smoke_pend --total-steps 20000
"""
import os

# Bitwise-reproducible GPU runs (E010: without this, same-seed runs drift apart within ~2k
# updates because some XLA GPU reductions are non-deterministic). Cost on Pendulum: none measured.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from . import envs as envs_mod  # noqa: E402
from . import replay  # noqa: E402
from .sac import SACConfig, act, init_state, update  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainConfig:
    env: str = "pendulum"
    run_name: str = "debug"
    seed: int = 0
    num_envs: int = 1
    total_steps: int = 20_000        # env transitions (summed over parallel envs)
    learning_starts: int = 100
    utd: float = 1.0                 # gradient updates per env transition
    buffer_size: int = 1_000_000
    chunk_vec_steps: int = 250       # vector steps per jitted chunk
    eval_every: int = 5_000          # env transitions
    eval_episodes: int = 10
    checkpoint: bool = True
    runs_dir: str = "runs"


def make_env(name):
    if name == "pendulum":
        return envs_mod.Pendulum()
    if name == "humanoid":
        return envs_mod.MJXHumanoid()
    raise ValueError(name)


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def build(tc: TrainConfig, sc: SACConfig, env):
    n = tc.num_envs
    reset_fn, step_fn = envs_mod.make_vec(env, n)
    grad_steps = max(1, int(round(n * tc.utd)))

    def updates(state, buf, key):
        def one(st, k):
            kb, ku = jax.random.split(k)
            return update(sc, st, replay.sample(buf, kb, sc.batch_size), ku)
        return jax.lax.scan(one, state, jax.random.split(key, grad_steps))

    def vec_step(carry, _):
        state, buf, env_carry, ep_ret, env_steps, key = carry
        key, k_act, k_env, k_upd = jax.random.split(key, 4)
        obs = env_carry[1]
        rand_a = jax.random.uniform(k_act, (n, env.act_dim), minval=-1.0, maxval=1.0)
        pol_a = act(sc, state.actor, obs, k_act)
        a = jnp.where(env_steps < tc.learning_starts, rand_a, pol_a)
        env_carry, tr, info = step_fn(env_carry, a, k_env)
        buf = replay.add_batch(buf, tr["obs"], tr["act"], tr["rew"], tr["next_obs"], tr["terminated"],
                               tr["truncated"])
        env_steps = env_steps + n
        ep_ret = ep_ret + tr["rew"]
        done = info["done"]
        fin_ret = jnp.sum(jnp.where(done, ep_ret, 0.0))
        fin_len = jnp.sum(jnp.where(done, info["ep_t"], 0))
        fin_n = jnp.sum(done)
        fin_term = jnp.sum(tr["terminated"])
        ep_ret = jnp.where(done, 0.0, ep_ret)

        def do_train(s):
            s2, m = updates(s, buf, k_upd)
            return s2, jax.tree.map(jnp.mean, m)

        def no_train(s):
            _, m = jax.eval_shape(lambda: updates(s, buf, k_upd))
            return s, jax.tree.map(lambda x: jnp.full(x.shape[1:], jnp.nan, x.dtype), m)

        state, m = jax.lax.cond(env_steps > tc.learning_starts, do_train, no_train, state)
        out = {"m": m, "fin_ret": fin_ret, "fin_len": fin_len, "fin_n": fin_n, "fin_term": fin_term,
               "rew": jnp.mean(tr["rew"])}
        return (state, buf, env_carry, ep_ret, env_steps, key), out

    @jax.jit
    def chunk(carry):
        return jax.lax.scan(vec_step, carry, None, length=tc.chunk_vec_steps)

    eval_reset, eval_step = envs_mod.make_vec(env, tc.eval_episodes)

    @jax.jit
    def evaluate(actor, key):
        """Deterministic policy, fixed start keys; returns per-episode return, length, terminated."""
        states, obs, t = eval_reset(key)
        n_e = tc.eval_episodes

        def body(c, _):
            states, obs, alive, ret, length, term = c
            a = act(sc, actor, obs, deterministic=True)
            states2, obs2, r, terminated, _ = jax.vmap(env.step)(states, a)
            ret = ret + alive * r
            length = length + alive
            term = jnp.maximum(term, alive * terminated)
            alive = alive * (1.0 - terminated)
            return (states2, obs2, alive, ret, length, term), None

        init = (states, obs, jnp.ones(n_e), jnp.zeros(n_e), jnp.zeros(n_e), jnp.zeros(n_e))
        (_, _, _, ret, length, term), _ = jax.lax.scan(body, init, None, length=env.max_steps)
        return ret, length, term

    return reset_fn, chunk, evaluate, grad_steps


def train(tc: TrainConfig, sc: SACConfig, env=None):
    run_dir = REPO / tc.runs_dir / tc.run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; refusing to overwrite")
    run_dir.mkdir(parents=True)
    env = env or make_env(tc.env)
    t_start = time.time()
    reset_fn, chunk, evaluate, grad_steps = build(tc, sc, env)
    config = {"train": asdict(tc), "sac": sc.to_dict(), "grad_steps_per_vec_step": grad_steps,
              "versions": {"jax": jax.__version__, "python": platform.python_version()},
              "device": str(jax.devices()[0]), "git_commit": git_commit(),
              "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    key = jax.random.PRNGKey(tc.seed)
    key, k_init, k_reset = jax.random.split(key, 3)
    state = init_state(sc, k_init)
    buf = replay.init_buffer(tc.buffer_size, env.obs_dim, env.act_dim)
    env_carry = reset_fn(k_reset)
    carry = (state, buf, env_carry, jnp.zeros(tc.num_envs), jnp.zeros((), jnp.int32), key)
    eval_key = jax.random.PRNGKey(1000)  # fixed eval start states for every eval of every run

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    eval_f = open(run_dir / "evals.csv", "w", newline="")
    prog_w = eval_w = None
    steps_per_chunk = tc.chunk_vec_steps * tc.num_envs
    next_eval = tc.eval_every
    compile_s, eval_s = None, 0.0
    env_steps = 0
    while env_steps < tc.total_steps:
        t0 = time.time()
        carry, out = chunk(carry)
        jax.block_until_ready(carry[0].log_alpha)
        dt = time.time() - t0
        if compile_s is None:
            compile_s = dt
        env_steps = int(carry[4])
        fin_n = float(out["fin_n"].sum())
        m = {k: float(np.nanmean(v)) if np.isfinite(np.asarray(v)).any() else float("nan")
             for k, v in out["m"].items()}
        row = {"env_steps": env_steps, "grad_updates": int(carry[0].step), "wall_s": round(time.time() - t_start, 2),
               "chunk_s": round(dt, 3), "env_steps_per_s": round(steps_per_chunk / dt, 1),
               "episodes": int(fin_n),
               "ep_return": float(out["fin_ret"].sum()) / fin_n if fin_n else float("nan"),
               "ep_len": float(out["fin_len"].sum()) / fin_n if fin_n else float("nan"),
               "frac_terminated": float(out["fin_term"].sum()) / fin_n if fin_n else float("nan"),
               "mean_step_reward": float(np.mean(out["rew"])), **m}
        if prog_w is None:
            prog_w = csv.DictWriter(prog_f, fieldnames=list(row))
            prog_w.writeheader()
        prog_w.writerow(row)
        prog_f.flush()
        if env_steps >= next_eval or env_steps >= tc.total_steps:
            next_eval += tc.eval_every
            te = time.time()
            ret, length, term = jax.device_get(evaluate(carry[0].actor, eval_key))
            eval_s += time.time() - te
            erow = {"env_steps": env_steps, "wall_s": round(time.time() - t_start, 2),
                    "return_mean": float(ret.mean()), "return_std": float(ret.std()),
                    "length_mean": float(length.mean()), "survival_rate": float(1 - term.mean()),
                    "alpha": m.get("alpha"), "entropy": m.get("entropy"), "q_mean": m.get("q_mean")}
            if eval_w is None:
                eval_w = csv.DictWriter(eval_f, fieldnames=list(erow))
                eval_w.writeheader()
            eval_w.writerow(erow)
            eval_f.flush()
            print(f"[{tc.run_name}] {env_steps:>9} steps  eval {erow['return_mean']:9.1f} "
                  f"+- {erow['return_std']:7.1f}  len {erow['length_mean']:6.1f}  "
                  f"alpha {m.get('alpha', float('nan')):.4f}  {row['env_steps_per_s']:.0f} steps/s", flush=True)
            if tc.checkpoint:
                (run_dir / "checkpoints").mkdir(exist_ok=True)
                with open(run_dir / "checkpoints" / f"actor_{env_steps}.pkl", "wb") as f:
                    pickle.dump(jax.device_get(carry[0].actor), f)
    prog_f.close()
    eval_f.close()
    wall = time.time() - t_start
    with open(run_dir / "final_state.pkl", "wb") as f:
        pickle.dump(jax.device_get({"actor": carry[0].actor, "critic": carry[0].critic,
                                    "log_alpha": carry[0].log_alpha}), f)
    summary = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "env_steps": env_steps,
               "grad_updates": int(carry[0].step), "wall_time_s": round(wall, 1),
               "first_chunk_incl_compile_s": round(compile_s, 1), "eval_time_s": round(eval_s, 1),
               "env_steps_per_s_overall": round(env_steps / wall, 1)}
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return run_dir


def main():
    p = argparse.ArgumentParser()
    for f, v in TrainConfig.__dataclass_fields__.items():
        typ = str if isinstance(v.default, bool) else type(v.default)
        p.add_argument("--" + f.replace("_", "-"), type=typ, default=v.default)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--hidden", type=str, default="256,256")
    p.add_argument("--init-alpha", type=float, default=1.0)
    p.add_argument("--target-entropy", type=float, default=None)
    p.add_argument("--layer-norm", action="store_true")
    p.add_argument("--target-reduce", default="min")
    p.add_argument("--logp-sb3-eps", type=float, default=1e-6)
    a = p.parse_args()
    vals = {f: getattr(a, f) for f in TrainConfig.__dataclass_fields__}
    vals["checkpoint"] = str(vals["checkpoint"]).lower() not in ("false", "0", "no")
    tc = TrainConfig(**vals)
    env = make_env(tc.env)
    sc = SACConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, hidden=tuple(int(h) for h in a.hidden.split(",")),
                   gamma=a.gamma, tau=a.tau, lr=a.lr, batch_size=a.batch_size, init_alpha=a.init_alpha,
                   target_entropy=a.target_entropy, layer_norm=a.layer_norm, target_reduce=a.target_reduce,
                   logp_sb3_eps=a.logp_sb3_eps)
    train(tc, sc, env)


if __name__ == "__main__":
    main()
