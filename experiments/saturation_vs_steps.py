"""E024b: action saturation vs training steps, measured the same way for every run (CPU MuJoCo).

For each run, takes the checkpoint closest to each target step, plays it deterministically on
dev seeds 1000-1004, and records the fraction of actions at the bound (|a| > 0.95 * 0.4), mean
|pre-tanh mean|, survival and speed. Separates "our code" from "the parallel data regime":
E017 is our code on 1 CPU env; base is our code on 256 MJX envs; SB3 is the reference.
"""
import json
import re
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_analysis import ROOT, SCALE, load_actor, run  # noqa: E402

RUNS = {
    "jax256_s0": "sac_jax_hum_base_s0", "jax256_s1": "sac_jax_hum_base_s1", "jax256_s2": "sac_jax_hum_base_s2",
    "jax32_s0": "sac_jax_hum_env32_s0", "jax1cpu_s0": "sac_jax_cpu1env_s0",
    "cap256_s0": "sac_jax_hum_lsmax0_s0", "cap256_s1": "sac_jax_hum_lsmax0_s1",
    "sb3_s0": "sac_nominal_s0_3m", "sb3_s1": "sac_nominal_s1_3m",
}
TARGETS = [250_000, 500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000]
SEEDS = list(range(1000, 1005))


def sb3_actor(zip_path):
    from stable_baselines3 import SAC
    sd = SAC.load(zip_path, device="cpu").actor.state_dict()
    tmp = ROOT / "results/stage2/gait/_tmp_actor.npz"
    np.savez(tmp, **{k: v.numpy() for k, v in sd.items() if k.startswith(("latent_pi", "mu."))})
    return load_actor("sb3", tmp.relative_to(ROOT))


def ckpts(run):
    d = ROOT / "runs" / run / "checkpoints"
    out = {}
    for f in d.iterdir():
        m = re.match(r"(?:actor|step)_(\d+)\.(pkl|zip)$", f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def main():
    env = gym.make("Humanoid-v5")
    res, t0 = {}, time.time()
    for name, run_dir in RUNS.items():
        cks = ckpts(run_dir)
        res[name] = []
        for t in TARGETS:
            step = min(cks, key=lambda s: abs(s - t))
            if abs(step - t) > 60_000:
                continue
            f = cks[step]
            act = sb3_actor(f) if f.suffix == ".zip" else load_actor("jax", f.relative_to(ROOT))
            eps = [run(env, act, s) for s in SEEDS]
            row = {"target": t, "step": step,
                   "sat": float(np.mean([e["sat_frac"] for e in eps])),
                   "abs_mu": float(np.mean([e["abs_mu"] for e in eps])),
                   "survival": float(np.mean([e["survived"] for e in eps])),
                   "speed": float(np.mean([e["speed"] for e in eps]))}
            res[name].append(row)
            print(f"{name:11s} {step:>8d} sat {row['sat']:4.0%} |mu| {row['abs_mu']:6.2f} "
                  f"surv {row['survival']:4.0%} v {row['speed']:.2f}", flush=True)
    out = ROOT / "results/stage2/gait/e024b_saturation_vs_steps.json"
    out.write_text(json.dumps({"seeds": SEEDS, "runs": RUNS, "rows": res, "wall_s": time.time() - t0}, indent=1))
    (ROOT / "results/stage2/gait/_tmp_actor.npz").unlink(missing_ok=True)
    print("wrote", out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
