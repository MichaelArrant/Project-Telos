"""E020: is the late-checkpoint gap to SB3 partly evaluation noise? (CPU only, no training)

The Stage 2 comparison (2/5/4 of 10 late JAX checkpoints pass vs 8/9 for SB3) uses 10 episodes per
checkpoint. Here the same last-10 checkpoints of every 3M run are re-evaluated on 50 NEW start seeds
(2000-2049: not the dev seeds 1000-1009 and not the reserved held-out seeds 5000-5049).

Pre-set rule (written before running): evaluation noise "explains" the gap if the difference in mean
late-checkpoint survival between the JAX runs (mean of 3) and the SB3 runs (mean of 2) is under 5 points
with 50 episodes. Otherwise the gap is real and the 10-episode numbers were not misleading.

Usage (Windows .venv): python experiments/eval50.py RUN [RUN ...]
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS = [str(s) for s in range(2000, 2050)]


def last10(run):
    d = REPO / "runs" / run / "checkpoints"
    files = list(d.glob("actor_*.pkl")) + list(d.glob("step_*.zip"))
    files.sort(key=lambda f: int(f.stem.split("_")[1]))
    return files[-10:]


def main():
    outdir = REPO / "results" / "stage2" / "eval50"
    outdir.mkdir(parents=True, exist_ok=True)
    for run in sys.argv[1:]:
        rows = []
        for ck in last10(run):
            out = outdir / f"{run}_{ck.stem}.json"
            if not out.exists():
                flag = "--jax-actor" if ck.suffix == ".pkl" else "--model"
                subprocess.run([sys.executable, str(REPO / "experiments" / "evaluate.py"), flag, str(ck),
                                "--seeds", *SEEDS, "--out", str(out)], check=True, capture_output=True)
            r = json.loads(out.read_text())
            surv = r["summary"]["survival_rate"]
            speed = r["summary"]["mean_x_speed_mps"]["mean"]
            rows.append({"checkpoint": ck.name, "result_file": out.name, "survival": surv, "speed_mps": speed,
                         "passes_phase1": surv == 1.0 and speed >= 1.0})
            print(run, ck.name, surv, round(speed, 2), flush=True)
        (outdir / f"summary_{run}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
