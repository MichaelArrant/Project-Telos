"""D013 follow-up: the first noise-floor run gave 46% (exact) vs 28% (perturbed) survival at 10 Hz on the same
100 seeds. Check whether that net gap is chance: repeat with several independent 1e-8 perturbations."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments/phase2"))
import noise_floor as N


def run(job):
    import gymnasium as gym
    import actuator as A
    from gait_analysis import load_actor
    rep, seed = job
    act = load_actor(*N.REF)
    env = gym.make("Humanoid-v5")
    A.FilteredActuators(env, 10.0)
    obs, _ = env.reset(seed=seed)
    d = env.unwrapped.data
    if rep:
        rng = np.random.default_rng([rep, seed])
        d.qpos[:] += 1e-8 * rng.standard_normal(d.qpos.shape)
        d.qvel[:] += 1e-8 * rng.standard_normal(d.qvel.shape)
    term = trunc = False
    while not (term or trunc):
        a, _ = act(obs)
        obs, r, term, trunc, _ = env.step(a.astype(np.float32))
    env.close()
    return rep, seed, bool(trunc and not term)


if __name__ == "__main__":
    reps = range(0, 6)
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(run, [(k, s) for k in reps for s in N.SEEDS], chunksize=4))
    surv = {k: float(np.mean([r[2] for r in R if r[0] == k])) for k in reps}
    res = {"fc": 10.0, "n_per_replica": len(N.SEEDS), "replica_0_is_unperturbed": True, "survival_by_replica": surv,
           "mean": float(np.mean(list(surv.values()))), "min": min(surv.values()), "max": max(surv.values())}
    print(res)
    (ROOT / "results/phase2/verification/noise_floor_replicas_10hz.json").write_text(json.dumps(res, indent=1))
