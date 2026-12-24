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

import sys  # noqa: E402

# --deterministic-gpu: bitwise-reproducible GPU runs (E010: without it, same-seed runs drift apart
# within ~2k updates because some XLA GPU reductions are non-deterministic).
# OFF by default: with this flag MJX humanoid physics returns NaN on the first step (E011),
# so humanoid runs are reproducible statistically (across seeds), not bitwise.
if "--deterministic-gpu" in sys.argv:
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

# persistent compilation cache: the MJX humanoid graph takes minutes to compile; pay it once per code version
jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "jax_telos"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)

from . import envs as envs_mod  # noqa: E402
from . import replay  # noqa: E402
from . import nets  # noqa: E402
from .sac import SACConfig, act, init_state, update  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainConfig:
    env: str = "pendulum"
    fc: float = 0.0                  # Phase 3 (D013): actuator bandwidth in Hz for the humanoid; 0 = nominal (no filter)
    fc_lo: float = 0.0               # Phase 3B: if fc_lo and fc_hi > 0, bandwidth drawn log-uniformly per episode
    fc_hi: float = 0.0
    fc_ideal: float = 0.0            # Phase 3D: share of randomized episodes with ideal motors
    run_name: str = "debug"
    seed: int = 0
    num_envs: int = 1
    total_steps: int = 20_000        # env transitions (summed over parallel envs)
    learning_starts: int = 100
    utd: float = 1.0                 # gradient updates per env transition
    buffer_size: int = 1_000_000
    chunk_vec_steps: int = 250       # vector steps per jitted chunk
    obs_norm: bool = False           # D010 pilot P1: running mean/std observation normalization (S, F papers).
                                     # Raw obs stay in the replay buffer; stats live in buf["norm_*"], update from
                                     # every collected obs, are applied when acting and when sampling, are frozen
                                     # during evals, and are saved inside each actor checkpoint ("obs_norm").
    collect_per_update: int = 1      # E027: K vector steps collected with a fixed policy, then K*N*utd updates
                                     # (1 = original per-vector-step path, unchanged)
    eval_every: int = 5_000          # env transitions (in-training GPU eval + diagnostics)
    ckpt_every: int = 0              # D010: actor checkpoint cadence; 0 = same as eval_every (old behaviour).
                                     # With e.g. --eval-every 500000 --ckpt-every 50000 the dense evals move to the
                                     # CPU watcher (experiments/cpu_eval_watcher.py) running alongside training.
    eval_episodes: int = 10
    checkpoint: bool = True
    runs_dir: str = "runs"


def make_env(name, fc=0.0, fc_lo=0.0, fc_hi=0.0, fc_ideal=0.0):
    if name == "pendulum":
        return envs_mod.Pendulum()
    if name == "humanoid":
        if fc_lo > 0 and fc_hi > 0:
            return envs_mod.MJXHumanoid(fc_range=(fc_lo, fc_hi), fc_ideal_frac=fc_ideal)
        return envs_mod.MJXHumanoid(fc=fc if fc > 0 else None)
    raise ValueError(name)


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def dedupe_buffers(tree):
    """Buffer donation fails if two leaves share one device buffer (E012: e.g. identical zero leaves
    from env.reset / optimizer init). Give every duplicate leaf its own copy; cheap (only duplicates)."""
    seen = set()

    def fix(x):
        try:
            ptr = x.unsafe_buffer_pointer()
        except Exception:  # noqa: BLE001
            return x
        if ptr in seen:
            return jnp.array(x, copy=True)
        seen.add(ptr)
        return x
    return jax.tree.map(fix, tree)


OBS_CLIP = 10.0


def norm_init(buf, obs_dim):
    buf = dict(buf)
    buf["norm_mean"] = jnp.zeros(obs_dim, jnp.float32)
    buf["norm_var"] = jnp.ones(obs_dim, jnp.float32)
    buf["norm_count"] = jnp.asarray(1e-4, jnp.float32)  # SB3 RunningMeanStd convention
    return buf


def norm_update(buf, x):
    """Parallel (Chan et al.) merge of a batch of observations into the running mean/var."""
    b_mean, b_var, b_n = jnp.mean(x, 0), jnp.var(x, 0), jnp.asarray(x.shape[0], jnp.float32)
    n = buf["norm_count"]
    delta = b_mean - buf["norm_mean"]
    tot = n + b_n
    m2 = buf["norm_var"] * n + b_var * b_n + delta ** 2 * n * b_n / tot
    buf = dict(buf)
    buf["norm_mean"], buf["norm_var"], buf["norm_count"] = buf["norm_mean"] + delta * b_n / tot, m2 / tot, tot
    return buf


def normalize(stats_mean, stats_var, x):
    return jnp.clip((x - stats_mean) / jnp.sqrt(stats_var + 1e-8), -OBS_CLIP, OBS_CLIP)


def build(tc: TrainConfig, sc: SACConfig, env):
    n = tc.num_envs
    reset_fn, step_fn = envs_mod.make_vec(env, n)
    grad_steps = max(1, int(round(n * tc.utd)))

    def nobs(buf, x):
        return normalize(buf["norm_mean"], buf["norm_var"], x) if tc.obs_norm else x

    def sample_n(buf, kb, bs):
        b = replay.sample(buf, kb, bs)
        if tc.obs_norm:  # current (frozen-within-this-update-block) stats, raw obs in the buffer
            b = dict(b, obs=nobs(buf, b["obs"]), next_obs=nobs(buf, b["next_obs"]))
        return b

    def updates(state, buf, key):
        def one(st, k):
            kb, ku = jax.random.split(k)
            return update(sc, st, sample_n(buf, kb, sc.batch_size), ku)
        return jax.lax.scan(one, state, jax.random.split(key, grad_steps))

    def vec_step(carry, _):
        state, buf, env_carry, ep_ret, env_steps, key = carry
        key, k_act, k_env, k_upd = jax.random.split(key, 4)
        obs = env_carry[1]
        if tc.obs_norm:
            buf = norm_update(buf, obs)
        rand_a = jax.random.uniform(k_act, (n, env.act_dim), minval=-1.0, maxval=1.0)
        pol_a = act(sc, state.actor, nobs(buf, obs), k_act)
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

        # Always compute the updates and keep them only after learning_starts. (A lax.cond here made XLA
        # copy the whole replay buffer into the conditional -> out of GPU memory with a 1M buffer, E012.
        # The wasted work is only the first learning_starts / num_envs vector steps.)
        training = env_steps > tc.learning_starts
        s2, m = updates(state, buf, k_upd)
        state = jax.tree.map(lambda new, old: jnp.where(training, new, old), s2, state)
        m = jax.tree.map(lambda x: jnp.where(training, jnp.mean(x), jnp.nan), m)
        out = {"m": m, "fin_ret": fin_ret, "fin_len": fin_len, "fin_n": fin_n, "fin_term": fin_term,
               "rew": jnp.mean(tr["rew"])}
        return (state, buf, env_carry, ep_ret, env_steps, key), out

    K = tc.collect_per_update
    if K > 1:
        assert not tc.obs_norm, "obs_norm is only implemented for collect_per_update == 1"
        # E027 path: K collect-only vector steps with a fixed policy, then K*N*utd updates in one burst.
        # Same updates per transition as K=1; only the burst size / data per policy version changes.
        assert tc.chunk_vec_steps % K == 0, "chunk_vec_steps must be a multiple of collect_per_update"
        g_block = max(1, int(round(K * n * tc.utd)))

        def updates_block(state, buf, key):
            def one(st, k):
                kb, ku = jax.random.split(k)
                return update(sc, st, replay.sample(buf, kb, sc.batch_size), ku)
            return jax.lax.scan(one, state, jax.random.split(key, g_block))

        # The replay buffer is NOT in the inner scan's carry: the K steps return their transitions as scan
        # outputs and are inserted once per block. With the buffer inside a nested scan XLA kept a second
        # 2.8 GB copy -> GPU out of memory (E027 first launch, 2026-12-22 13:27); unrolling instead blew
        # 15 GB of host RAM while compiling.
        def collect(carry, _):
            actor, env_carry, ep_ret, env_steps, key = carry
            key, k_act, k_env = jax.random.split(key, 3)
            obs = env_carry[1]
            rand_a = jax.random.uniform(k_act, (n, env.act_dim), minval=-1.0, maxval=1.0)
            pol_a = act(sc, actor, obs, k_act)
            a = jnp.where(env_steps < tc.learning_starts, rand_a, pol_a)
            env_carry, tr, info = step_fn(env_carry, a, k_env)
            env_steps = env_steps + n
            ep_ret = ep_ret + tr["rew"]
            done = info["done"]
            o = {"fin_ret": jnp.sum(jnp.where(done, ep_ret, 0.0)), "fin_len": jnp.sum(jnp.where(done, info["ep_t"], 0)),
                 "fin_n": jnp.sum(done), "fin_term": jnp.sum(tr["terminated"]), "rew": jnp.mean(tr["rew"])}
            ep_ret = jnp.where(done, 0.0, ep_ret)
            trs = {k: tr[k] for k in ("obs", "act", "rew", "next_obs", "terminated", "truncated")}
            return (actor, env_carry, ep_ret, env_steps, key), (o, trs)

        def block_step(carry, _):
            state, buf, env_carry, ep_ret, env_steps, key = carry
            (_, env_carry, ep_ret, env_steps, key), (o, trs) = jax.lax.scan(
                collect, (state.actor, env_carry, ep_ret, env_steps, key), None, length=K)
            flat = {k: v.reshape((K * n,) + v.shape[2:]) for k, v in trs.items()}  # step-major, like K=1
            buf = replay.add_batch(buf, flat["obs"], flat["act"], flat["rew"], flat["next_obs"], flat["terminated"],
                                   flat["truncated"])
            key, k_upd = jax.random.split(key)
            training = env_steps > tc.learning_starts
            s2, m = updates_block(state, buf, k_upd)
            state = jax.tree.map(lambda new, old: jnp.where(training, new, old), s2, state)
            m = jax.tree.map(lambda x: jnp.where(training, jnp.mean(x), jnp.nan), m)
            out = {"m": m, "fin_ret": o["fin_ret"].sum(), "fin_len": o["fin_len"].sum(), "fin_n": o["fin_n"].sum(),
                   "fin_term": o["fin_term"].sum(), "rew": o["rew"].mean()}
            return (state, buf, env_carry, ep_ret, env_steps, key), out

        @partial(jax.jit, donate_argnums=0)
        def chunk_k(carry):
            return jax.lax.scan(block_step, carry, None, length=tc.chunk_vec_steps // K)

    # donate the carry: the replay buffer (2 x 1M x 348 float32 = 2.8 GB) is updated in place instead of
    # being copied each chunk (E012: without donation a 1M buffer ran out of the 8 GB GPU memory)
    @partial(jax.jit, donate_argnums=0)
    def chunk(carry):
        return jax.lax.scan(vec_step, carry, None, length=tc.chunk_vec_steps)

    eval_reset, eval_step = envs_mod.make_vec(env, tc.eval_episodes)

    @jax.jit
    def evaluate(actor, critic, key, n_mean, n_var):
        """Deterministic policy, fixed start keys. Per episode: return, length, terminated, summed info
        terms (reward components, x-velocity), discounted Monte-Carlo return from t=0 and the critic's
        Q(s0, a0) (min of the twins) for an over/under-estimation check.
        Caveat: Q is the soft Q of the stochastic policy, the rollout is the deterministic policy."""
        states, obs, t = eval_reset(key)
        n_e = tc.eval_episodes
        nz = (lambda x: normalize(n_mean, n_var, x)) if tc.obs_norm else (lambda x: x)  # frozen stats
        a0 = act(sc, actor, nz(obs), deterministic=True)
        q0 = nets.critics_forward(critic, nz(obs), a0, sc.layer_norm).min(0)
        info_keys = [k for k in jax.eval_shape(lambda: jax.vmap(env.step)(states, a0))[4]
                     if k.startswith("reward_") or k == "x_velocity"]

        def body(c, i):
            states, obs, alive, ret, disc, length, term, sums = c
            a = act(sc, actor, nz(obs), deterministic=True)
            states2, obs2, r, terminated, info = jax.vmap(env.step)(states, a)
            ret = ret + alive * r
            disc = disc + alive * r * sc.gamma ** i
            length = length + alive
            sums = {k: sums[k] + alive * info[k] for k in info_keys}
            term = jnp.maximum(term, alive * terminated)
            alive = alive * (1.0 - terminated)
            return (states2, obs2, alive, ret, disc, length, term, sums), None

        z = jnp.zeros(n_e)
        init = (states, obs, jnp.ones(n_e), z, z, z, z, {k: z for k in info_keys})
        (_, _, _, ret, disc, length, term, sums), _ = jax.lax.scan(body, init, jnp.arange(env.max_steps))
        return {"ret": ret, "len": length, "term": term, "mc0": disc, "q0": q0, **sums}

    if tc.collect_per_update > 1:
        return reset_fn, chunk_k, evaluate, g_block
    return reset_fn, chunk, evaluate, grad_steps


def train(tc: TrainConfig, sc: SACConfig, env=None):
    run_dir = REPO / tc.runs_dir / tc.run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; refusing to overwrite")
    run_dir.mkdir(parents=True)
    env = env or make_env(tc.env, tc.fc, tc.fc_lo, tc.fc_hi, tc.fc_ideal)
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
    if tc.obs_norm:
        buf = norm_init(buf, env.obs_dim)
    env_carry = reset_fn(k_reset)
    carry = (state, buf, env_carry, jnp.zeros(tc.num_envs), jnp.zeros((), jnp.int32), key)
    eval_key = jax.random.PRNGKey(1000)  # fixed eval start states for every eval of every run

    prog_f = open(run_dir / "progress.csv", "w", newline="")
    eval_f = open(run_dir / "evals.csv", "w", newline="")
    prog_w = eval_w = None
    steps_per_chunk = tc.chunk_vec_steps * tc.num_envs
    next_eval = tc.eval_every
    ck_every = tc.ckpt_every or tc.eval_every
    next_ckpt = ck_every
    compile_s, eval_s = None, 0.0
    env_steps = 0
    while env_steps < tc.total_steps:
        t0 = time.time()
        carry, out = chunk(dedupe_buffers(carry))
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
        do_eval = env_steps >= next_eval or env_steps >= tc.total_steps
        do_ckpt = tc.checkpoint and (env_steps >= next_ckpt or env_steps >= tc.total_steps)
        if do_ckpt:
            while next_ckpt <= env_steps:
                next_ckpt += ck_every
        if tc.obs_norm:
            n_mean, n_var = carry[1]["norm_mean"], carry[1]["norm_var"]
        else:
            n_mean, n_var = jnp.zeros(env.obs_dim), jnp.ones(env.obs_dim)
        if do_eval:
            next_eval += tc.eval_every
            te = time.time()
            ev = jax.device_get(evaluate(carry[0].actor, carry[0].critic, eval_key, n_mean, n_var))
            eval_s += time.time() - te
            ret, length, term = ev["ret"], ev["len"], ev["term"]
            erow = {"env_steps": env_steps, "wall_s": round(time.time() - t_start, 2),
                    "return_mean": float(ret.mean()), "return_std": float(ret.std()),
                    "length_mean": float(length.mean()), "survival_rate": float(1 - term.mean()),
                    "q0_mean": float(ev["q0"].mean()), "mc0_mean": float(ev["mc0"].mean()),
                    "alpha": m.get("alpha"), "entropy": m.get("entropy"), "q_mean": m.get("q_mean"),
                    "action_sat_frac": m.get("action_sat_frac")}
            if "x_velocity" in ev:
                erow["speed_mean"] = float((ev["x_velocity"] / np.maximum(length, 1)).mean())
            for k in sorted(ev):
                if k.startswith("reward_"):
                    erow[k] = float(ev[k].mean())
            if eval_w is None:
                eval_w = csv.DictWriter(eval_f, fieldnames=list(erow))
                eval_w.writeheader()
            eval_w.writerow(erow)
            eval_f.flush()
            print(f"[{tc.run_name}] {env_steps:>9} steps  eval {erow['return_mean']:9.1f} "
                  f"+- {erow['return_std']:7.1f}  len {erow['length_mean']:6.1f}  "
                  f"alpha {m.get('alpha', float('nan')):.4f}  {row['env_steps_per_s']:.0f} steps/s", flush=True)
        if do_ckpt:
            (run_dir / "checkpoints").mkdir(exist_ok=True)
            ck = dict(jax.device_get(carry[0].actor))
            if tc.obs_norm:  # frozen stats travel with the checkpoint; CPU evaluators apply them
                ck["obs_norm"] = {"mean": np.asarray(n_mean), "var": np.asarray(n_var), "clip": OBS_CLIP,
                                  "count": float(carry[1]["norm_count"])}
            final = run_dir / "checkpoints" / f"actor_{env_steps}.pkl"
            with open(final.with_suffix(".tmp"), "wb") as f:  # write-then-rename: the CPU watcher never
                pickle.dump(ck, f)                             # sees a half-written checkpoint
            os.replace(final.with_suffix(".tmp"), final)
    prog_f.close()
    eval_f.close()
    wall = time.time() - t_start
    with open(run_dir / "final_state.pkl", "wb") as f:
        fs = {"actor": carry[0].actor, "critic": carry[0].critic, "log_alpha": carry[0].log_alpha}
        if tc.obs_norm:
            fs["obs_norm"] = {"mean": carry[1]["norm_mean"], "var": carry[1]["norm_var"], "clip": OBS_CLIP}
        pickle.dump(jax.device_get(fs), f)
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
    p.add_argument("--log-std-max", type=float, default=2.0)
    p.add_argument("--mean-reg", type=float, default=0.0)
    p.add_argument("--deterministic-gpu", action="store_true", help="see top of file (handled before jax import)")
    a = p.parse_args()
    vals = {f: getattr(a, f) for f in TrainConfig.__dataclass_fields__}
    vals["checkpoint"] = str(vals["checkpoint"]).lower() not in ("false", "0", "no")
    vals["obs_norm"] = str(vals["obs_norm"]).lower() in ("true", "1", "yes")
    tc = TrainConfig(**vals)
    env = make_env(tc.env, tc.fc, tc.fc_lo, tc.fc_hi, tc.fc_ideal)
    sc = SACConfig(obs_dim=env.obs_dim, act_dim=env.act_dim, hidden=tuple(int(h) for h in a.hidden.split(",")),
                   gamma=a.gamma, tau=a.tau, lr=a.lr, batch_size=a.batch_size, init_alpha=a.init_alpha,
                   target_entropy=a.target_entropy, layer_norm=a.layer_norm, target_reduce=a.target_reduce,
                   logp_sb3_eps=a.logp_sb3_eps, log_std_max=a.log_std_max, mean_reg=a.mean_reg)
    nets.LOG_STD_MAX = sc.log_std_max  # read at trace time by nets.actor_forward
    train(tc, sc, env)


if __name__ == "__main__":
    main()
