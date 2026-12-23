"""D013: noise floor of the outcome near the threshold. For the reference policy at 15, 10 and 8 Hz, every
dev seed is run twice on the CPU simulator: once exactly as the sweep does it, and once after a
perturbation of 1e-8 on the initial qpos and qvel (about 1e-6 of the reset noise scale, far below anything
a physical or numerical model distinguishes). If outcomes flip under that perturbation at a rate comparable to
the CPU-vs-MJX disagreement, the disagreement is the simulator's own sensitivity, not a model difference.
Output: results/phase2/verification/noise_floor.json
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments/phase2"))
REF = ("jax", "runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl")
FCS, SEEDS, EPS = [15.0, 10.0, 8.0], list(range(3000, 3100)), 1e-8


def run(job):
    import gymnasium as gym
    import actuator as A
    from gait_analysis import load_actor
    fc, seed, eps = job
    act = load_actor(*REF)
    env = gym.make("Humanoid-v5")
    A.FilteredActuators(env, fc)
    obs, _ = env.reset(seed=seed)
    d = env.unwrapped.data
    if eps:
        rng = np.random.default_rng(seed)
        d.qpos[:] += eps * rng.standard_normal(d.qpos.shape)
        d.qvel[:] += eps * rng.standard_normal(d.qvel.shape)
    term = trunc = False
    t = 0
    while not (term or trunc):
        a, _ = act(obs)
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        t += 1
    env.close()
    return {"fc": fc, "seed": seed, "eps": eps, "survived": bool(trunc and not term), "steps": t}


if __name__ == "__main__":
    jobs = [(fc, s, e) for fc in FCS for s in SEEDS for e in (0.0, EPS)]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(run, jobs, chunksize=4))
    out, flips_all = {}, 0
    for fc in FCS:
        base = {r["seed"]: r for r in R if r["fc"] == fc and r["eps"] == 0.0}
        pert = {r["seed"]: r for r in R if r["fc"] == fc and r["eps"] == EPS}
        flips = [s for s in SEEDS if base[s]["survived"] != pert[s]["survived"]]
        flips_all += len(flips)
        out[f"{fc:g}"] = {"survival_exact": float(np.mean([base[s]["survived"] for s in SEEDS])),
                          "survival_perturbed": float(np.mean([pert[s]["survived"] for s in SEEDS])),
                          "flipped_seeds": len(flips), "n": len(SEEDS), "flip_rate": len(flips) / len(SEEDS)}
        print(fc, out[f"{fc:g}"], flush=True)
    res = {"policy": "ours_s0", "perturbation_std": EPS, "per_fc": out, "total_flips": flips_all,
           "note": "Compare the flip rate with the CPU-vs-MJX per-seed disagreement (52%, 26%, 8% at 15, 10, 8 Hz on seeds 3000-3049)."}
    (ROOT / "results/phase2/verification/noise_floor.json").write_text(json.dumps(res, indent=1))
    print("wrote noise_floor.json")
