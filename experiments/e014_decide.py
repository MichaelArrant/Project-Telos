"""E014 decision rule (fixed in advance, 2026-12-21 ~11:30 PM, D004):

32 envs "clearly helps" iff its mean in-training eval survival over env steps 1.0M-1.5M is
  (a) higher than that of every 256-env seed (sac_jax_hum_base_s0..s2) over the same window, and
  (b) inside SB3's range over the same window (>= the lower of the two SB3 seeds).
Prints "HELPS" or "NO" on the last line and writes results/stage2/e014_summary.json.
Plain-python (numpy only) so it runs in the WSL venv.
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LO, HI = 1.0e6, 1.55e6


def window(run, step_col, surv_col, speed_col):
    rows = list(csv.DictReader(open(REPO / "runs" / run / "evals.csv")))
    sel = [r for r in rows if LO <= float(r[step_col]) <= HI]
    return (float(np.mean([float(r[surv_col]) for r in sel])), float(np.mean([float(r[speed_col]) for r in sel])),
            len(sel))


def main():
    jax256 = {f"256 envs s{s}": window(f"sac_jax_hum_base_s{s}", "env_steps", "survival_rate", "speed_mean")
              for s in range(3)}
    sb3 = {f"SB3 s{s}": window(f"sac_nominal_s{s}_3m", "step", "survival_rate", "x_speed_mean") for s in range(2)}
    e32 = window("sac_jax_hum_env32_s0", "env_steps", "survival_rate", "speed_mean")
    helps = e32[0] > max(v[0] for v in jax256.values()) and e32[0] >= min(v[0] for v in sb3.values())
    parts = [f"{k}: {v[0]:.0%} survival, {v[1]:.2f} m/s" for k, v in {**jax256, **sb3}.items()]
    text = (f"E014 decision rule (fixed in advance): mean in-training eval survival over 1.0-1.5M steps. "
            f"32 envs, seed 0: {e32[0]:.0%} survival, {e32[1]:.2f} m/s ({e32[2]} evals). "
            + "; ".join(parts) + ". "
            + ("Verdict: 32 envs CLEARLY HELPS (beats every 256-env seed and is within SB3's range)."
               if helps else "Verdict: NOT a clear improvement under the pre-set rule."))
    out = {"window_steps": [LO, HI], "env32_s0": e32, "jax256": jax256, "sb3": sb3, "helps": helps, "text": text}
    (REPO / "results" / "stage2" / "e014_summary.json").write_text(json.dumps(out, indent=2))
    print(text)
    print("HELPS" if helps else "NO")


if __name__ == "__main__":
    main()
