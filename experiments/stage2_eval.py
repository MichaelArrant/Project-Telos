"""Stage 2 post-run evaluation on the CPU Gymnasium simulator (fixed dev seeds 1000-1009).

Evaluates the last N actor checkpoints of each run (default 10) with experiments/evaluate.py, then
writes a per-run table and the Phase 1 pass/fail per checkpoint (100% survival and >= 1 m/s).
Checkpoint *selection* is noisy (E004/E005), so the fraction of late checkpoints that pass is
reported alongside the final one.

Usage:
    python experiments/stage2_eval.py runs/sac_jax_hum_base_s0 [runs/...] [--last 10]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ckpts(run, last):
    files = sorted((Path(run) / "checkpoints").glob("actor_*.pkl"),
                   key=lambda f: int(f.stem.split("_")[1]) if f.stem.split("_")[1].isdigit() else 10**12)
    return files[-last:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--last", type=int, default=10)
    p.add_argument("--outdir", default="results/stage2")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for run in a.runs:
        name = Path(run).name
        rows = []
        for ck in ckpts(run, a.last):
            out = Path(a.outdir) / f"cpu_eval_{name}_{ck.stem}.json"
            if not out.exists():
                subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--jax-actor", str(ck),
                                "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
            s = json.load(open(out))["summary"]
            surv, speed = s["survival_rate"], s["mean_x_speed_mps"]["mean"]
            rows.append({"checkpoint": ck.name, "survival": surv, "return_mean": s["return"]["mean"],
                         "return_std": s["return"]["std"], "length_mean": s["length"]["mean"],
                         "speed_mps": speed, "passes_phase1": bool(surv >= 1.0 and speed >= 1.0)})
            print(f"{name} {ck.stem:>16}  surv {surv:5.0%}  ret {s['return']['mean']:7.0f}  "
                  f"speed {speed:4.2f}  {'PASS' if rows[-1]['passes_phase1'] else '-'}")
        summ = {"run": run, "sim": "CPU Gymnasium Humanoid-v5 (mujoco)", "seeds": "1000-1009 (dev)",
                "checkpoints": rows, "n_pass": sum(r["passes_phase1"] for r in rows), "n": len(rows)}
        with open(Path(a.outdir) / f"summary_cpu_{name}.json", "w") as f:
            json.dump(summ, f, indent=2)
        print(f"{name}: {summ['n_pass']}/{summ['n']} of the last checkpoints pass Phase 1 on CPU")


if __name__ == "__main__":
    main()
