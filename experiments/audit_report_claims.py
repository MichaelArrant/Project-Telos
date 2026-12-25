"""Recompute the Phase 2 and Phase 3 report claims from the raw episode files. Reads saved results only.

    python experiments/audit_report_claims.py > results/audit_2026-12-24/report_claims.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase2"))
from analyze_sweep import crossings  # noqa: E402

R = ROOT / "results"


def load(*paths):
    eps = []
    for p in paths:
        eps += json.loads(p.read_text())["episodes"]
    return eps


def table(eps):
    """{policy: {fc: [episodes]}}; also returns the number of repeated (policy, fc, seed) rows."""
    out, seen, dup = {}, set(), 0
    for e in eps:
        key = (e["policy"], float(e["fc"]), e["seed"])
        dup += key in seen
        seen.add(key)
        out.setdefault(e["policy"], {}).setdefault(float(e["fc"]), []).append(e)
    return out, dup


def surv(c):
    return float(np.mean([e["survived"] for e in c]))


def speed(c):
    s = [e["speed"] for e in c if e["survived"]]
    return float(np.mean(s)) if s else float("nan")


def f50(t):
    fcs = sorted(t, reverse=True)
    x = crossings(fcs, [surv(t[f]) for f in fcs], 0.5)
    return x[0] if x else float("nan")


dev, ddup = table(load(*sorted((R / "phase3/sweep").glob("p3_*.json")), *sorted((R / "phase3/baseline").glob("*.json"))))
val, vdup = table(load(R / "phase3/validation/validation_p3.json"))
print(f"repeated rows: development {ddup}, validation {vdup}")

print("\n== Fresh seeds (validation), recomputed from 15,600 episodes")
for p, t in sorted(val.items()):
    n = t[math.inf]
    print(f"{p:12s} n={len(n)} f_c50={f50(t):5.2f} ideal_survival={surv(n):.0%} ideal_speed={speed(n):.2f} "
          f"A3={'pass' if surv(n) >= .95 and speed(n) >= 1 else 'FAIL'}")

print("\n== Development seeds, every Phase 3 policy and the references")
TRAIN = {"p3_fc10_s0": 10.0, "p3_fc6_s0": 6.0, "p3_fc6_s1": 6.0, "p3_fc3_s0": 3.0}
for p, t in sorted(dev.items()):
    n = t[math.inf]
    line = f"{p:12s} f_c50={f50(t):5.2f} ideal_survival={surv(n):.0%} ideal_speed={speed(n):.2f}"
    if p in TRAIN:
        c = t[TRAIN[p]]
        line += f" A1: {surv(c):.0%} of {len(c)} at {TRAIN[p]:g} Hz, speed {speed(c):.2f} -> {'pass' if surv(c) >= .8 else 'FAIL'}"
    print(line)

print("\n== Speed of survivors by test bandwidth (development), where at least 10% survive")
for p in ["ours_s0", "ours_s1", "ours_s2", "p3_fc3_s0", "p3_fc6_s0", "p3_fc6_s1"]:
    print(p, {f"{f:g}": round(speed(c), 2) for f, c in sorted(dev[p].items(), reverse=True) if surv(c) >= .1})

print("\n== Development vs fresh seeds")
worst_f, worst_s = (0, ""), (0, "")
for p, t in val.items():
    d = abs(f50(t) - f50(dev[p]))
    worst_f = max(worst_f, (d, p))
    for f, c in t.items():
        if f in dev[p]:
            worst_s = max(worst_s, (abs(surv(c) - surv(dev[p][f])) * 100, f"{p} at {f:g} Hz"))
print(f"largest f_c50 difference {worst_f[0]:.2f} Hz ({worst_f[1]}); largest survival difference {worst_s[0]:.0f} points ({worst_s[1]})")

print("\n== Phase 3 pure delay and single slowed joint group")
ext = load(*sorted((R / "phase3/extensions").glob("*.json")))
x = {}
for e in ext:
    x.setdefault((e["experiment"], float(e["level"]), e["policy"]), []).append(e["survived"])
pols = sorted({k[2] for k in x})
for ms in (15.0, 30.0):
    print(f"delay {ms:g} ms:", {p: f"{np.mean(x[('delay_ms', ms, p)]):.0%}" for p in pols if ("delay_ms", ms, p) in x})
groups = sorted({k[0] for k in x if k[0].startswith("group_")})
for level in sorted({k[1] for k in x if k[0].startswith("group_")}):
    for p in pols:
        print(f"groups slowed to {level:g} Hz {p:12s}", {g[6:]: f"{np.mean(x[(g, level, p)]):.0%}" for g in groups if (g, level, p) in x})

print("\n== Phase 2")
p2, p2dup = table(load(R / "phase2/sweep/sweep_50.json", R / "phase2/sweep/sweep_extra.json"))
print("repeated rows", p2dup)
for p, t in sorted(p2.items()):
    print(f"{p:8s} f_c50={f50(t):5.2f} ideal={surv(t[math.inf]):.0%} at20={surv(t[20.0]):.0%} at10={surv(t[10.0]):.0%} "
          f"at6={surv(t[6.0]):.0%} at4={surv(t[4.0]):.0%}")
fa = json.loads((R / "phase2/falls/fall_analysis.json").read_text())
times = [s for c in fa["cells"].values() for s in c["fall_times_s"]]
print(f"falls {len(times)}: before 2 s {np.mean(np.array(times) < 2):.0%}, median {np.median(times):.1f} s")
for k in ("fallers_last2s", "survivors_matched"):
    v = [c[k]["sat_cmd"] for c in fa["cells"].values() if c.get(k)]
    print(f"command saturation, {k}: {min(v):.0%} to {max(v):.0%} over {len(v)} cells")
higher = [c["fallers_last2s"]["sat_cmd"] > c["survivors_matched"]["sat_cmd"] for c in fa["cells"].values()
          if c.get("fallers_last2s") and c.get("survivors_matched")]
print(f"fallers more saturated than survivors in {sum(higher)} of {len(higher)} cells")

print("\n== A1 on the predeclared seeds only (4000-4049)")
for p, fc in TRAIN.items():
    c = [e for e in dev[p][fc] if e["seed"] < 4050]
    print(f"{p:12s} {surv(c):.0%} of {len(c)} at {fc:g} Hz")

big = [(p, f, surv(c) * 100, surv(dev[p][f]) * 100) for p, t in val.items() for f, c in t.items()
       if f in dev[p] and abs(surv(c) - surv(dev[p][f])) > 0.10 + 1e-9]
ncell = sum(1 for p, t in val.items() for f in t if f in dev[p])
print(f"\n== Development vs fresh: {len(big)} of {ncell} cells differ by more than 10 points (policy, Hz, fresh %, development %)")
for p, f, a, b in sorted(big, key=lambda r: -abs(r[2] - r[3])):
    print(f"  {p} {f:g}: {a:.0f} vs {b:.0f}")

print("\n== Phase 2 pure delay and joint groups")
ext2 = json.loads((R / "phase2/extensions/extensions.json").read_text())
ep2 = ext2["episodes"] if isinstance(ext2, dict) and "episodes" in ext2 else None
if ep2 is None:
    print("keys:", list(ext2)[:10])
else:
    y = {}
    for e in ep2:
        y.setdefault((e["experiment"], float(e["level"]), e["policy"]), []).append(e["survived"])
    for ms in sorted({k[1] for k in y if k[0] == "delay_ms"}):
        v = {k[2]: np.mean(s) for k, s in y.items() if k[0] == "delay_ms" and k[1] == ms and k[2] != "base_s0"}
        print(f"delay {ms:g} ms: {min(v.values()):.0%} to {max(v.values()):.0%}")
    for k, s in sorted(y.items()):
        if k[0].startswith("group_") and k[1] in (6.0, 10.0):
            print(k[0][6:], k[1], k[2], f"{np.mean(s):.0%}")

print("\n== Phase 2 seed halves in cells that have both (3000-3049 vs 3050-3099)")
d = []
for p, t in p2.items():
    for f, c in t.items():
        if len(c) == 100:
            d.append((abs(surv([e for e in c if e["seed"] < 3050]) - surv([e for e in c if e["seed"] >= 3050])) * 100, p, f))
print(f"{len(d)} cells, mean difference {np.mean([x[0] for x in d]):.0f}, above 14 points: {sum(x[0] > 14 for x in d)}, largest {max(d)}")
print("\n== Phase 2 fall-aligned and across-policy fields")
print(json.dumps(fa["M1_across_policies"])[:900])
print(json.dumps(fa["fall_aligned"])[:600])
