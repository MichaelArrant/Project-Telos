"""Writes the Excel-ready Phase 3 tables in docs/phase3/raw_data/ from the JSON results (all rounds).
Replaces the inline snippet first used for round 1. Re-run after new evaluations:
    python experiments/analyze_phase3.py && python experiments/export_phase3_csv.py"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, D = ROOT / "results/phase3", ROOT / "docs/phase3/raw_data"


def write(name, header, rows):
    with open(D / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


S = json.loads((R / "sweep/summary.json").read_text())
write("by_cell.csv", ["policy", "test_fc_hz", "n", "survival", "wilson95_lo", "wilson95_hi", "speed_survivors", "sat_cmd"],
      [[p, fc, c["n"], c["survival"], *c["wilson95"], c["speed_survivors"], c["sat_cmd"]]
       for p, d in S.items() for fc, c in d["cells"].items()])

eps = []
for p in sorted(R.glob("baseline/*.json")) + sorted(R.glob("sweep/p3_*.json")):
    eps += json.loads(p.read_text())["episodes"]
keys = [k for k in eps[0] if k != "track_err_group"]
write("episodes.csv", keys, [[e[k] for k in keys] for e in eps])

rows = []
for p in sorted(R.glob("extensions/*.json")):
    x = json.loads(p.read_text())["episodes"]
    for key in sorted({(e["policy"], e["experiment"], e["level"]) for e in x}):
        c = [e for e in x if (e["policy"], e["experiment"], e["level"]) == key]
        rows.append([*key, len(c), float(np.mean([e["survived"] for e in c])), float(np.mean([e["speed"] for e in c]))])
write("delay_and_groups.csv", ["policy", "experiment", "level_ms_or_hz", "n", "survival", "speed"], rows)

v = json.loads((R / "validation/validation_p3.json").read_text())["episodes"]
write("validation_episodes.csv", keys, [[e[k] for k in keys] for e in v])
V = json.loads((R / "validation/summary.json").read_text())
write("validation_summary.csv", ["policy", "f_c50_hz", "boot95_lo", "boot95_hi", "ideal_survival", "ideal_speed", "A2", "A3"],
      [[p, d["f_c50"], *d["boot95"], d["ideal_survival"], d["ideal_speed"], d.get("A2", ""), d.get("A3", "")] for p, d in V.items()])
