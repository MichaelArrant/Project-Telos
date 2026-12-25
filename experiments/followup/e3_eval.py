"""E3 one-time evaluation and analysis, as frozen in docs/plans/2026-12-24_followup_protocol.md.

18 policies (the 12 validated ones and the 6 new seed-3/seed-4 runs) x 22 bandwidths x 100 new start states.

    .venv/Scripts/python.exe experiments/followup/e3_eval.py --run --workers 8    # once; refuses if results exist
    .venv/Scripts/python.exe experiments/followup/e3_eval.py                      # analysis only
"""
import argparse
import itertools
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("experiments", "experiments/phase2"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "results/followup/e3"

METHODS = {"ideal motors": "ours_s", "random 3-30 Hz": "p3_rand_s", "random 3-200 Hz": "p3_wide_s",
           "3-200 Hz + 25% ideal": "p3_ideal_s"}
# new runs; note that the run name p3e_ideal means "ideal motors", while the policy name p3_ideal means the 25% mix
NEW_RUNS = {f"{pol}{s}": f"p3e_{run}_s{s}" for pol, run in
            (("ours_s", "ideal"), ("p3_wide_s", "wide"), ("p3_ideal_s", "wideideal")) for s in (3, 4)}
NEW_POLICIES = {n: ("jax", f"runs/{r}/checkpoints/actor_3008000.pkl") for n, r in NEW_RUNS.items()}
POLICIES = [f"{g}{i}" for g in METHODS.values() for i in range(5) if i < 3 or g != "p3_rand_s"]
FCS = [float("inf"), 100, 60, 40, 30, 25, 20, 15, 12, 11, 10, 9, 8, 7, 6, 5, 4.5, 4, 3.5, 3, 2.5, 2]
MID = (8, 6, 5, 4)  # the same four levels as E1
name_fc = lambda f: "inf" if math.isinf(f) else f"{f:g}"


def reserved(path):
    s = [int(x) for x in re.search(r"```\n(.*?)\n```", (ROOT / path).read_text(encoding="utf-8"), re.S).group(1).split()]
    assert len(set(s)) == 100
    return s


def start_states():
    used = set(reserved("docs/VALIDATION_SEEDS.md")) | set(reserved("docs/phase3/VALIDATION_P3.md"))
    assert len(used) == 200
    pool = np.array([x for x in range(100000, 1000000) if x not in used])
    return sorted(np.random.default_rng(20261225).choice(pool, 100, replace=False).tolist())


def episode(job):
    import sweep
    sweep.P3_POLICIES.update(NEW_POLICIES)
    return sweep.episode(job)


def run(workers):
    path = OUT / "episodes.json"
    if path.exists():
        sys.exit("E3 evaluation already run once; not running again")
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = start_states()
    for n, (_, ck) in NEW_POLICIES.items():
        assert (ROOT / ck).exists(), ck
    jobs = [(p, f, s) for p in POLICIES for f in FCS for s in seeds]
    print(len(jobs), "episodes on", workers, "workers", flush=True)
    t0, res = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for e in ex.map(episode, jobs, chunksize=8):
            res.append(e)
            if len(res) % 2200 == 0:
                print(f"  {len(res)} done, {time.time() - t0:.0f} s", flush=True)
    path.write_text(json.dumps({"seeds": seeds, "fcs": [name_fc(f) for f in FCS], "wall_s": round(time.time() - t0, 1),
                                "workers": workers, "new_runs": NEW_RUNS, "episodes": res}))
    print("wrote", path, f"wall {time.time() - t0:.0f} s")


def sign_flip_p(d):
    """Exact two-sided sign-flip test of the mean paired difference, training seed as the unit."""
    d = np.array(d)
    flips = np.array([abs(np.mean(d * np.array(s))) for s in itertools.product((1, -1), repeat=len(d))])
    return float(np.mean(flips >= abs(d.mean()) - 1e-12))


def analyze():
    from analyze_sweep import crossings
    data = json.loads((OUT / "episodes.json").read_text())
    seeds = data["seeds"]
    assert seeds == start_states()
    S = np.zeros((len(POLICIES), len(FCS), len(seeds)), bool)
    V = np.full(S.shape, np.nan)
    pi, si = {p: i for i, p in enumerate(POLICIES)}, {s: i for i, s in enumerate(seeds)}
    n = 0
    for e in data["episodes"]:
        i = (pi[e["policy"]], FCS.index(float(e["fc"])), si[e["seed"]])
        S[i], V[i] = e["survived"], e["speed"]
        n += 1
    assert n == S.size and not np.isnan(V).any(), (n, S.size)
    C = S & (V >= 1.0)

    # one set of resampled start states per replicate, shared by every policy and bandwidth
    B = 2000
    idx = np.random.default_rng(0).integers(0, len(seeds), (B, len(seeds)))

    def metrics(p, ix):
        """Metrics of one policy on the start states ix."""
        surv = S[p][:, ix].mean(-1)
        c = crossings(FCS, surv.tolist(), 0.5)
        alive = S[p, 0, ix]
        mid = [FCS.index(f) for f in MID]
        return {"f_c50_hz": c[0] if c else math.nan,
                "survival_ideal_motor": float(alive.mean()),
                "speed_ideal_motor": float(V[p, 0, ix][alive].mean()) if alive.any() else math.nan,
                "combined_ideal_motor": float(C[p, 0, ix].mean()),
                "survival_mean_4_to_8hz": float(S[p][mid][:, ix].mean()),
                "combined_mean_4_to_8hz": float(C[p][mid][:, ix].mean()),
                "combined_mean_all_22": float(C[p][:, ix].mean())}

    full = np.arange(len(seeds))
    point = {p: metrics(pi[p], full) for p in POLICIES}
    boot = {p: [metrics(pi[p], idx[b]) for b in range(B)] for p in POLICIES}
    ci = lambda v: [float(np.nanpercentile(v, q)) for q in (2.5, 97.5)] if not np.all(np.isnan(v)) else None

    per_policy = {}
    for p in POLICIES:
        surv = S[pi[p]].mean(-1)
        comb = C[pi[p]].mean(-1)
        per_policy[p] = {
            **point[p],
            "boot95": {m: ci(np.array([b[m] for b in boot[p]])) for m in point[p]},
            "all_crossings_hz": crossings(FCS, surv.tolist(), 0.5),
            "meets_ideal_motor_bar": bool(point[p]["survival_ideal_motor"] >= 0.95 and point[p]["speed_ideal_motor"] >= 1.0),
            "survival_by_fc": {name_fc(f): float(x) for f, x in zip(FCS, surv)},
            "combined_by_fc": {name_fc(f): float(x) for f, x in zip(FCS, comb)},
            "speed_survivors_by_fc": {name_fc(f): (float(V[pi[p], k][S[pi[p], k]].mean()) if S[pi[p], k].any() else None)
                                      for k, f in enumerate(FCS)}}

    comparisons = {}
    for label, pre in METHODS.items():
        if pre == "ours_s":
            continue
        groups = {"original_seeds_0_2": [0, 1, 2]}
        if pre != "p3_rand_s":
            groups.update({"replication_seeds_3_4": [3, 4], "all_five_pairs": [0, 1, 2, 3, 4]})
        comparisons[label] = {}
        for g, ss in groups.items():
            comparisons[label][g] = {}
            for m in point[POLICIES[0]]:
                d = [point[f"{pre}{s}"][m] - point[f"ours_s{s}"][m] for s in ss]
                if any(math.isnan(x) for x in d):
                    comparisons[label][g][m] = {"differences": d, "note": "undefined for at least one seed"}
                    continue
                bm = np.array([np.mean([boot[f"{pre}{s}"][b][m] - boot[f"ours_s{s}"][b][m] for s in ss]) for b in range(B)])
                comparisons[label][g][m] = {
                    "differences_by_seed": {str(s): x for s, x in zip(ss, d)}, "mean_difference": float(np.mean(d)),
                    "evaluation_boot95": ci(bm), "boot_undefined_replicates": int(np.isnan(bm).sum()),
                    "sign_flip_p_two_sided": sign_flip_p(d), "pairs": len(d)}

    # agreement with the earlier one-time validation on the 13 shared bandwidths (descriptive)
    old = {}
    for e in json.loads((ROOT / "results/phase3/validation/validation_p3.json").read_text())["episodes"]:
        old.setdefault((e["policy"], float(e["fc"])), []).append(e["survived"])
    gaps = {f"{p} @ {name_fc(f)} Hz": float(abs(S[pi[p], FCS.index(f)].mean() - np.mean(v))) for (p, f), v in old.items()}
    agree = {"cells": len(gaps), "within_10_points": int(sum(g <= 0.10 + 1e-9 for g in gaps.values())),
             "larger": {k: v for k, v in gaps.items() if v > 0.10 + 1e-9}}

    (OUT / "summary.json").write_text(json.dumps(
        {"per_policy": per_policy, "comparisons_vs_ideal_motors": comparisons, "agreement_with_first_validation": agree}, indent=1))

    print(f"{'policy':13s} f_c50  [boot95]       ideal surv/speed  comb ideal  comb 4-8  surv 4-8  bar")
    for p, r in per_policy.items():
        b = r["boot95"]["f_c50_hz"]
        print(f"{p:13s} {r['f_c50_hz']:5.2f} [{b[0]:.2f},{b[1]:.2f}]  {r['survival_ideal_motor']:4.0%} {r['speed_ideal_motor']:5.2f}"
              f"        {r['combined_ideal_motor']:4.0%}      {r['combined_mean_4_to_8hz']:4.0%}     "
              f"{r['survival_mean_4_to_8hz']:4.0%}    {'yes' if r['meets_ideal_motor_bar'] else 'NO'}"
              + (f"  crossings {['%.2f' % c for c in r['all_crossings_hz']]}" if len(r["all_crossings_hz"]) != 1 else ""))
    for label, gs in comparisons.items():
        print(label)
        for g, ms in gs.items():
            for m in ("f_c50_hz", "combined_mean_4_to_8hz", "survival_mean_4_to_8hz", "combined_ideal_motor", "speed_ideal_motor"):
                c = ms[m]
                if "mean_difference" in c:
                    print(f"   {g:22s} {m:24s} {c['mean_difference']:+.2f} [{c['evaluation_boot95'][0]:+.2f},"
                          f"{c['evaluation_boot95'][1]:+.2f}] p {c['sign_flip_p_two_sided']:.4f}  "
                          f"{[round(x, 2) for x in c['differences_by_seed'].values()]}")
                else:
                    print(f"   {g:22s} {m:24s} undefined")
    print("agreement with first validation:", agree["within_10_points"], "of", agree["cells"], "cells within 10 points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.run:
        run(a.workers)
    analyze()
