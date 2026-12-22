"""D010: evaluate a run's checkpoints on the CPU while it trains (asynchronous evals).

Training with `--eval-every 500000 --ckpt-every 50000` writes an actor checkpoint every 50k steps (atomically)
and runs the slow in-training GPU eval only every 500k steps. This watcher evaluates each new checkpoint
with the CPU Gymnasium simulator on the fixed dev seeds 1000-1009 (experiments/evaluate.py, deterministic
policy, same code as the post-run Stage 2 evals) and appends a row to runs/<name>/evals_cpu.csv.

Reproducibility: the evaluation never touches the training process (separate process, read-only on finished
checkpoint files), so the training trajectory is unchanged; the CPU results are deterministic per checkpoint.
It exits once runs/<name>/run_summary.json exists and every checkpoint has been evaluated.

    .venv/Scripts/python.exe experiments/cpu_eval_watcher.py runs/<name> [--poll 20]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import DEFAULT_EVAL_SEEDS, evaluate, jax_actor_act_fn  # noqa: E402

FIELDS = ["env_steps", "survival_rate", "return_mean", "return_std", "length_mean", "speed_mean", "sat_frac",
          "eval_wall_s", "evaluated_at"]


def step_of(f):
    return int(f.stem.split("_")[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--poll", type=float, default=20.0)
    a = p.parse_args()
    run = Path(a.run)
    out = run / "evals_cpu.csv"
    done = set()
    if out.exists():
        done = {int(r["env_steps"]) for r in csv.DictReader(open(out))}
    new_file = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    while True:
        finished = (run / "run_summary.json").exists()
        todo = sorted((c for c in (run / "checkpoints").glob("actor_*.pkl") if step_of(c) not in done), key=step_of)
        for c in todo:
            t0 = time.perf_counter()
            act = jax_actor_act_fn(str(c))
            sat = []

            def act_sat(obs):
                a_ = act(obs)
                sat.append(np.mean(np.abs(a_) > 0.95 * 0.4))
                return a_
            s = evaluate(act_sat, DEFAULT_EVAL_SEEDS)["summary"]
            row = {"env_steps": step_of(c), "survival_rate": s["survival_rate"], "return_mean": s["return"]["mean"],
                   "return_std": s["return"]["std"], "length_mean": s["length"]["mean"],
                   "speed_mean": s["mean_x_speed_mps"]["mean"], "sat_frac": float(np.mean(sat)),
                   "eval_wall_s": round(time.perf_counter() - t0, 2), "evaluated_at": time.strftime("%H:%M:%S")}
            w.writerow(row)
            f.flush()
            done.add(step_of(c))
            print(f"{run.name} {row['env_steps']:>9}  surv {row['survival_rate']:4.0%}  speed {row['speed_mean']:.2f}"
                  f"  sat {row['sat_frac']:.2f}  ({row['eval_wall_s']} s)", flush=True)
        if finished and not todo:
            break
        time.sleep(a.poll)
    f.close()


if __name__ == "__main__":
    main()
