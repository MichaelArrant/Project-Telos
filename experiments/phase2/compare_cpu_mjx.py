"""Stage 2A: CPU vs MJX agreement under the filter (reference policy ours_s0, dev seeds 3000-3049).
Criterion fixed in the draft plan: survival within 5 points and speed within 0.05 m/s at each cutoff.
CPU side: the 2B sweep (identical deterministic episodes; cpu_ours_s0_check.json reproduces it).
Also reports each simulator's f_c50 over the cutoffs both have (50 seeds each)."""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/phase2"))
from analyze_sweep import crossings
V = ROOT / "results/phase2/verification"
cpu = [e for e in json.loads((ROOT / "results/phase2/sweep/sweep_50.json").read_text())["episodes"] if e["policy"] == "ours_s0"]
chk = json.loads((V / "cpu_ours_s0_check.json").read_text())["episodes"]
same_check = all(any(c["seed"] == e["seed"] and float(c["fc"]) == float(e["fc"]) and c["survived"] == e["survived"] for e in cpu) for c in chk)
rows, ok = {}, True
fcs = []
for fc in [float("inf"), 40, 30, 20, 15, 12, 10, 8, 6]:
    tag = "nominal" if not math.isfinite(fc) else f"{fc:g}"
    p = V / f"mjx/ours_s0_fc_{tag}.json"
    if not p.exists():
        continue
    m = sorted(json.loads(p.read_text())["episodes"], key=lambda e: e["seed"])
    c = sorted([e for e in cpu if float(e["fc"]) == fc], key=lambda e: e["seed"])
    sc, sm = np.mean([e["survived"] for e in c]), np.mean([e["survived"] for e in m])
    vc, vm = np.mean([e["speed"] for e in c]), np.mean([e["mean_x_speed_mps"] for e in m])
    same = np.mean([a["survived"] == b["survived"] for a, b in zip(c, m)])
    ps = abs(sc - sm) <= 0.05 and abs(vc - vm) <= 0.05
    ok &= ps
    fcs.append(fc)
    rows[tag] = {"cpu_survival": sc, "mjx_survival": sm, "cpu_speed": vc, "mjx_speed": vm,
                 "same_outcome_per_seed": same, "pass": bool(ps)}
    print(f"fc {tag:>7}: survival CPU {sc:.0%} MJX {sm:.0%} | speed CPU {vc:.3f} MJX {vm:.3f} | same outcome per seed {same:.0%} | pass {ps}")
sv = lambda k: [rows["nominal" if not math.isfinite(f) else f"{f:g}"][k] for f in fcs]
f50 = {"cpu": crossings(fcs, sv("cpu_survival"), 0.5), "mjx": crossings(fcs, sv("mjx_survival"), 0.5)}
print("f_c50 (50 seeds, common cutoffs):", f50, "| cpu check file reproduces sweep:", same_check)
(V / "cpu_vs_mjx.json").write_text(json.dumps({"rows": rows, "pass": bool(ok), "f_c50_common_cutoffs": f50,
                                               "cpu_check_reproduces_sweep": same_check}, indent=1))
