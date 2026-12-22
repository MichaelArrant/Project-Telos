"""Apply the D005 decision rules (fixed before launch, docs/notes/2026-12-22_overnight_plan.md) to E017 and E019.

E017 (our learner on 1 CPU env) "matches SB3 in SB3's regime" iff, over env steps 0.5M-1.0M:
  mean eval survival >= 70%  AND  mean eval return within 15% of the SB3 seeds' mean over the same window.
E019 (256 envs, log-std cap 0) "helps" iff for BOTH seeds:
  mean eval survival over 1.5M-3M > same seed's 256-env baseline over 1.5M-3M, AND
  late-checkpoint Phase 1 passes (CPU, last 10) >= the baseline's.
Writes results/stage2/overnight_summary.json; runs that do not exist yet are reported as pending.
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def win(run, lo, hi, step="env_steps", surv="survival_rate", ret="return_mean"):
    f = REPO / "runs" / run / "evals.csv"
    if not f.exists():
        return None
    rows = [r for r in csv.DictReader(open(f)) if lo <= float(r[step]) <= hi]
    if not rows:
        return None
    return {"survival": float(np.mean([float(r[surv]) for r in rows])),
            "return": float(np.mean([float(r[ret]) for r in rows])), "n_evals": len(rows),
            "last_step": max(float(r[step]) for r in rows)}


def n_pass(run):
    f = REPO / "results" / "stage2" / f"summary_cpu_{run}.json"
    if not f.exists():
        return None
    return sum(c["passes_phase1"] for c in json.loads(f.read_text())["checkpoints"])


def main():
    out = {}
    # E017
    sb3 = [win(f"sac_nominal_s{s}_3m", 5e5, 1e6, step="step") for s in range(2)]
    e17 = win("sac_jax_cpu1env_s0", 5e5, 1e6)
    if e17 and e17["last_step"] >= 1e6:
        sb3_ret = float(np.mean([w["return"] for w in sb3]))
        ok = e17["survival"] >= 0.70 and abs(e17["return"] - sb3_ret) <= 0.15 * sb3_ret
        txt = (f"E017 (our SAC code, 1 CPU env, SB3's data regime), 0.5-1.0M: survival {e17['survival']:.0%}, "
               f"return {e17['return']:,.0f}; SB3 seeds: survival {sb3[0]['survival']:.0%}/{sb3[1]['survival']:.0%}, "
               f"return {sb3[0]['return']:,.0f}/{sb3[1]['return']:,.0f} (mean {sb3_ret:,.0f}). "
               + ("Verdict: MATCHES SB3 under the pre-set rule: no sign of a bug in our learner, so the gap points "
                  "to the MJX/parallel setup. Caveats: one seed; survival is still ~15 points below SB3's two "
                  "seeds; only tested to 1M steps." if ok else
                  "Verdict: does NOT match SB3 under the pre-set rule, so the learner itself is suspect."))
        out["E017"] = {"run": e17, "sb3": sb3, "matches": ok, "text": txt}
    else:
        out["E017"] = {"pending": True, "run": e17}
    # E019
    seeds = {}
    for s in range(2):
        cap = win(f"sac_jax_hum_lsmax0_s{s}", 1.5e6, 3.1e6)
        base = win(f"sac_jax_hum_base_s{s}", 1.5e6, 3.1e6)
        if cap and cap["last_step"] >= 3e6:
            pc, pb = n_pass(f"sac_jax_hum_lsmax0_s{s}"), n_pass(f"sac_jax_hum_base_s{s}")
            seeds[s] = {"cap": cap, "base": base, "pass_cap": pc, "pass_base": pb,
                        "helps": cap["survival"] > base["survival"] and pc is not None and pc >= pb}
    if seeds:
        parts = [f"seed {s}: survival {v['cap']['survival']:.0%} vs {v['base']['survival']:.0%} baseline, "
                 f"late ckpts passing {v['pass_cap']}/10 vs {v['pass_base']}/10" for s, v in seeds.items()]
        done = len(seeds) == 2
        helps = done and all(v["helps"] for v in seeds.values())
        verdict = ("Verdict: HELPS on both seeds." if helps else
                   "Verdict: does not help on both seeds under the pre-set rule." if done else
                   "Verdict pending: only one seed finished.")
        out["E019"] = {"seeds": seeds, "helps": helps, "complete": done,
                       "text": "E019 (exploration cap, std <= 1, 256 envs), 1.5-3M: " + "; ".join(parts) + ". " + verdict}
    else:
        out["E019"] = {"pending": True}
    (REPO / "results" / "stage2" / "overnight_summary.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(k, v.get("text", "pending"))


if __name__ == "__main__":
    main()
