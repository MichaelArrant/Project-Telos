"""One-time Phase 3 validation: reads the protocol's seeds, runs sweep.py once, applies the predeclared read-out.
    python experiments/analyze_validation_p3.py --run     # runs the episodes (refuses if results exist)
    python experiments/analyze_validation_p3.py           # analysis only"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase2"))
from analyze_sweep import crossings, wilson  # noqa: E402

OUT = ROOT / "results/phase3/validation/validation_p3.json"
POLICIES = [f"ours_s{i}" for i in range(3)] + [f"p3_{m}_s{i}" for m in ("rand", "wide", "ideal") for i in range(3)]


def seeds():
    txt = (ROOT / "docs/phase3/VALIDATION_P3.md").read_text(encoding="utf-8")
    s = [int(x) for x in re.search(r"```\n(.*?)\n```", txt, re.S).group(1).split()]
    assert len(set(s)) == 100
    return s


if "--run" in sys.argv:
    if OUT.exists():
        sys.exit("validation already run once; not running again")
    subprocess.run([sys.executable, str(ROOT / "experiments/phase2/sweep.py"), "--policies", ",".join(POLICIES),
                    "--seeds", ",".join(map(str, seeds())), "--workers", "8", "--out", str(OUT)], check=True)

eps = json.loads(OUT.read_text())["episodes"]
assert sorted({e["seed"] for e in eps}) == seeds()
rng = np.random.default_rng(0)
res = {}
for p in POLICIES:
    fcs = sorted({float(e["fc"]) for e in eps if e["policy"] == p}, reverse=True)
    cells = [[e for e in eps if e["policy"] == p and float(e["fc"]) == f] for f in fcs]
    surv = [float(np.mean([e["survived"] for e in c])) for c in cells]
    boot = [c[0] for c in (crossings(fcs, [rng.binomial(100, s) / 100 for s in surv], 0.5) for _ in range(2000)) if c]
    sp = [e["speed"] for e in cells[0] if e["survived"]]
    res[p] = {"f_c50": crossings(fcs, surv, 0.5)[0], "boot95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
              "ideal_survival": surv[0], "ideal_wilson95": list(wilson(sum(e["survived"] for e in cells[0]), 100)),
              "ideal_speed": float(np.mean(sp)),
              "survival_by_fc": {"inf" if math.isinf(f) else f"{f:g}": s for f, s in zip(fcs, surv)}}
ref = res["ours_s0"]
for p, r in res.items():
    if p.startswith("p3_"):
        r["A2"] = r["boot95"][1] < ref["boot95"][0]
        r["A3"] = r["ideal_survival"] >= 0.95 and r["ideal_speed"] >= 1.0
(OUT.parent / "summary.json").write_text(json.dumps(res, indent=1))
for p, r in res.items():
    print(f"{p:12s} f50 {r['f_c50']:5.2f} [{r['boot95'][0]:.2f},{r['boot95'][1]:.2f}] ideal {r['ideal_survival']:.0%} "
          f"speed {r['ideal_speed']:.2f} A2 {r.get('A2', '-')} A3 {r.get('A3', '-')}")
