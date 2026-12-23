"""Phase 2 deferred experiments (D012 condition 10, released by Michael after the core review):
  (a) pure delay sweep: the policy's command reaches the motors D physics substeps late (0-60 ms), no filter;
  (b) per-joint-group sensitivity: the first-order filter is applied to ONE joint group only, the others ideal.
Same 6 frozen policies, 50 dev seeds (3000-3049), same reward and start states as the core sweep.
Delay and filter are applied inside the physics substeps (see actuator.py); the reward uses the commanded action.

    .venv/Scripts/python.exe experiments/phase2/extensions.py --out results/phase2/extensions/extensions.json
"""
import argparse, json, math, sys, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A  # noqa: E402
from sweep import POLICIES, P3_POLICIES  # noqa: E402

DELAYS_MS = [0, 3, 6, 9, 15, 30, 45, 60]        # multiples of the 3 ms physics step
GROUP_CUTS = [6.0, 10.0]
SEEDS = list(range(3000, 3050))


class Shaped:
    """Replaces the env's motor step: optional delay (in physics substeps) and per-actuator bandwidth."""
    def __init__(self, env, fc_vec, delay_sub):
        self.u = env.unwrapped
        self.alpha = np.array([A.alpha_of(f) for f in fc_vec])
        self.g = np.array([A.g_of(f) for f in fc_vec])
        self.delay = delay_sub
        self.buf = deque([np.zeros(17) for _ in range(delay_sub)])
        self.a = np.zeros(17)
        self.orig = self.u._step_mujoco_simulation
        self.u._step_mujoco_simulation = self.step

    def step(self, ctrl, n_frames):
        m, d = self.u.model, self.u.data
        c = np.asarray(ctrl, np.float64)
        for _ in range(n_frames):
            if self.delay:
                self.buf.append(c.copy()); u = self.buf.popleft()
            else:
                u = c
            a_next = self.a + self.alpha * (u - self.a)
            applied = np.where(self.alpha == 1.0, u, u + (self.a - u) * self.g)
            self.a = np.where(self.alpha == 1.0, u, a_next)
            d.ctrl[:] = applied
            mujoco.mj_step(m, d)
        d.ctrl[:] = c                       # reward uses the commanded action (as in actuator.py)
        mujoco.mj_rnePostConstraint(m, d)


def episode(job):
    import gymnasium as gym
    from gait_analysis import load_actor
    name, fc_vec, delay, seed, label = job
    act = load_actor(*{**POLICIES, **P3_POLICIES}[name])
    env = gym.make("Humanoid-v5")
    Shaped(env, fc_vec, delay)
    obs, _ = env.reset(seed=seed)
    term = trunc = False
    n = 0; vx = []
    while not (term or trunc):
        a, _ = act(obs)
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        n += 1; vx.append(info["x_velocity"])
    env.close()
    return {"policy": name, "experiment": label[0], "level": label[1], "seed": seed,
            "survived": bool(trunc and not term), "steps": n, "speed": float(np.mean(vx))}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--policies", default="all"); p.add_argument("--seeds", default="3000-3049")
    a = p.parse_args()
    inf_vec = [float("inf")] * 17
    jobs = []
    pols = list(POLICIES) if a.policies == "all" else a.policies.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    global SEEDS
    SEEDS = list(range(lo, hi + 1))
    for name in pols:  # (a) delay, no filter
        for dms in DELAYS_MS:
            for s in SEEDS:
                jobs.append((name, inf_vec, dms // 3, s, ("delay_ms", float(dms))))
    for name in pols:  # (b) one joint group filtered at 6 and 10 Hz
        for grp, idx in A.GROUPS.items():
            for fc in GROUP_CUTS:
                vec = [fc if i in idx else float("inf") for i in range(17)]
                for s in SEEDS:
                    jobs.append((name, vec, 0, s, (f"group_{grp}", fc)))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(episode, jobs, chunksize=8))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds": SEEDS, "delays_ms": DELAYS_MS, "group_cutoffs_hz": GROUP_CUTS,
                               "groups": A.GROUPS, "wall_s": round(time.time() - t0, 1), "episodes": res}, indent=0))
    print(f"{len(res)} episodes, wall {time.time() - t0:.0f} s, wrote {out}")


if __name__ == "__main__":
    main()
