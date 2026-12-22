"""Apply the pre-set rules (EXPERIMENT_LOG D007 / E025 / E027 entries, fixed before the runs) and compare.

E022 (std cap, seed 2, 256 envs) helps on seed 2 iff mean eval survival over 1.5-3M > baseline s2's
      AND late CPU passes (last 10) >= baseline s2's.
E023 (std cap + 32 envs, seed 0) reaches SB3 level iff survival over 1.5-3M >= 94% AND mean speed over
      1.5-3M >= 1.19 m/s (the lower SB3 seed on both).
E025 (std cap + mean_reg 1e-3, seed 0) helps iff vs cap-only s0: survival 1.5-3M > cap s0's (80%), final
      saturation (E024 method, 10 dev seeds) < cap s0's (46%), late CPU passes >= 3/10.
E027 (32 envs, burst 256, seed 0, 1.5M) vs E014 over 1.0-1.5M: <= 59% burst explains; >= 65% env count; else
      inconclusive.
Also reports final-checkpoint saturation for every finished run. Writes results/stage2/d007_summary.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]


def win(run, lo, hi):
    f = REPO / "runs" / run / "evals.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    if not rows:
        return None
    step = "env_steps" if "env_steps" in rows[0] else "step"
    sp = "speed_mean" if "speed_mean" in rows[0] else "x_speed_mean"
    r = [x for x in rows if lo <= float(x[step]) <= hi]
    last = max(float(x[step]) for x in rows)
    if not r:
        return {"last_step": last}
    return {"survival": float(np.mean([float(x["survival_rate"]) for x in r])),
            "speed": float(np.mean([float(x[sp]) for x in r])), "n": len(r), "last_step": last}


def n_pass(run):
    f = REPO / "results" / "stage2" / f"summary_cpu_{run}.json"
    if not f.exists():
        return None
    return sum(c["passes_phase1"] for c in json.loads(f.read_text())["checkpoints"])


def final_sat(run):
    import gymnasium as gym
    from gait_analysis import load_actor, run as play
    ck = sorted((REPO / "runs" / run / "checkpoints").glob("actor_*.pkl"), key=lambda p: int(p.stem.split("_")[1]))
    if not ck:
        return None
    env = gym.make("Humanoid-v5")
    act = load_actor("jax", ck[-1].relative_to(REPO))
    eps = [play(env, act, s) for s in range(1000, 1010)]
    return {"ckpt": ck[-1].name, "sat": float(np.mean([e["sat_frac"] for e in eps])),
            "abs_mu": float(np.mean([e["abs_mu"] for e in eps])),
            "survival": float(np.mean([e["survived"] for e in eps])), "speed": float(np.mean([e["speed"] for e in eps]))}


def done(w, need):
    return w is not None and w.get("last_step", 0) >= need


def main():
    out = {}
    # E022
    w, b = win("sac_jax_hum_lsmax0_s2", 1.5e6, 3.1e6), win("sac_jax_hum_base_s2", 1.5e6, 3.1e6)
    p, pb = n_pass("sac_jax_hum_lsmax0_s2"), n_pass("sac_jax_hum_base_s2")
    if done(w, 2.99e6) and p is not None:
        ok = w["survival"] > b["survival"] and p >= pb
        out["E022"] = {"run": w, "baseline": b, "passes": p, "baseline_passes": pb, "helps": ok,
                       "text": f"E022 (std cap, seed 2): survival 1.5-3M {w['survival']:.0%} vs baseline {b['survival']:.0%}; "
                               f"speed {w['speed']:.2f} vs {b['speed']:.2f} m/s; late passes {p}/10 vs {pb}/10. "
                               f"Verdict: {'HELPS' if ok else 'does NOT help'} on seed 2."}
    else:
        out["E022"] = {"pending": True}
    # E023
    w = win("sac_jax_hum_env32_lsmax0_s0", 1.5e6, 3.1e6)
    p = n_pass("sac_jax_hum_env32_lsmax0_s0")
    if done(w, 2.99e6):
        ok = w["survival"] >= 0.94 and w["speed"] >= 1.19
        out["E023"] = {"run": w, "passes": p, "sb3_level": ok,
                       "text": f"E023 (std cap + 32 envs, seed 0): survival 1.5-3M {w['survival']:.0%}, speed {w['speed']:.2f} m/s, "
                               f"late passes {p}/10. Bar: >= 94% and >= 1.19 m/s. Verdict: "
                               f"{'REACHES SB3 level' if ok else 'does NOT reach SB3 level'}."}
    else:
        out["E023"] = {"pending": True}
    # E025
    w, c = win("sac_jax_hum_lsmax0_mreg_s0", 1.5e6, 3.1e6), win("sac_jax_hum_lsmax0_s0", 1.5e6, 3.1e6)
    p = n_pass("sac_jax_hum_lsmax0_mreg_s0")
    if done(w, 2.99e6) and p is not None:
        fs, fc = final_sat("sac_jax_hum_lsmax0_mreg_s0"), final_sat("sac_jax_hum_lsmax0_s0")
        ok = w["survival"] > c["survival"] and fs["sat"] < fc["sat"] and p >= 3
        out["E025"] = {"run": w, "cap_only": c, "passes": p, "final_sat": fs, "cap_only_final_sat": fc, "helps": ok,
                       "text": f"E025 (std cap + pre-tanh reg 1e-3, seed 0): survival 1.5-3M {w['survival']:.0%} vs cap-only "
                               f"{c['survival']:.0%}; final saturation {fs['sat']:.0%} vs {fc['sat']:.0%} (|mu| {fs['abs_mu']:.2f} "
                               f"vs {fc['abs_mu']:.2f}); late passes {p}/10 (need >= 3). Verdict: "
                               f"{'HELPS' if ok else 'does NOT help'} under the pre-set rule."}
    else:
        out["E025"] = {"pending": True}
    # E027
    w, e14 = win("sac_jax_hum_env32_burst256_s0", 1.0e6, 1.55e6), win("sac_jax_hum_env32_s0", 1.0e6, 1.55e6)
    if done(w, 1.49e6):
        s = w["survival"]
        v = "BURST/STALENESS explains it" if s <= 0.59 else ("ENV COUNT/DIVERSITY explains it" if s >= 0.65 else "INCONCLUSIVE")
        out["E027"] = {"run": w, "e014": e14, "verdict": v,
                       "text": f"E027 (32 envs, bursts of 256): survival 1.0-1.5M {s:.0%} vs E014 (bursts of 32) "
                               f"{e14['survival']:.0%} and 256-env baseline 43-54%. Verdict: {v}."}
    else:
        out["E027"] = {"pending": True}
    # final saturation of finished runs
    out["final_saturation"] = {}
    for r in ("sac_jax_hum_lsmax0_s2", "sac_jax_hum_env32_lsmax0_s0", "sac_jax_hum_lsmax0_mreg_s0",
              "sac_jax_hum_env32_burst256_s0"):
        if (REPO / "runs" / r / "run_summary.json").exists():
            out["final_saturation"][r] = final_sat(r)
    (REPO / "results/stage2/d007_summary.json").write_text(json.dumps(out, indent=1))
    for k in ("E022", "E023", "E025", "E027"):
        print(k, out[k].get("text", "pending"))
    for r, v in out["final_saturation"].items():
        print("final", r, v)


if __name__ == "__main__":
    main()
