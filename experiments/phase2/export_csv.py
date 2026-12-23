"""Writes the Excel-ready Phase 2 tables in docs/phase2/raw_data/ from the JSON results."""
import csv, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "docs/phase2/raw_data"; R = ROOT / "results/phase2"
S = json.loads((R / "sweep/summary.json").read_text())
with open(D / "degradation_by_cell.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["policy", "fc_hz", "n", "survival", "wilson95_lo", "wilson95_hi", "speed_all", "speed_survivors", "n_survivors",
                                   "median_fall_time_s", "frac_falls_before_2s", "track_err", "sat_cmd", "sat_act", "cot_survivors",
                                   "cmd_power_above_fc", "cmd_power_above_5hz", "cmd_jerk"])
    for p, d in S["policies"].items():
        for fc, c in d["cells"].items():
            w.writerow([p, fc, c["n"], c["survival"], *c["wilson95"], c["speed"], c["speed_survivors"], c["n_survivors"], c["median_fall_time_s"],
                        c["frac_falls_before_2s"], c["track_err"], c["sat_cmd"], c["sat_act"], c["cot_survivors"], c["cmd_hf_share_above_fc"],
                        c["cmd_hf_share_above_5hz"], c["cmd_jerk"]])
with open(D / "thresholds.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["policy", "f_c50_hz", "f_c50_boot95_lo", "f_c50_boot95_hi", "f_c50_all_crossings", "f_c90_hz", "monotonic"])
    for p, d in S["policies"].items():
        w.writerow([p, d["f_c50"], *d["f_c50_boot95"], " ".join(f"{x:.3f}" for x in d["f_c50_crossings"]), d["f_c90"], d["monotonic"]])
eps = []
for fn in ("sweep_50.json", "sweep_extra.json"):
    eps += json.loads((R / "sweep" / fn).read_text())["episodes"]
keys = [k for k in eps[0] if k != "track_err_group"]
with open(D / "episodes_all.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(keys + [f"track_err_{g}" for g in eps[0]["track_err_group"]])
    for e in eps:
        w.writerow([e[k] for k in keys] + list(e["track_err_group"].values()))
F = json.loads((R / "falls/fall_analysis.json").read_text())
with open(D / "fallers_vs_survivors.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cell", "n", "n_falls", "group", "err_all", "sat_cmd", "sat_act", "power_above_fc", "power_above_5hz",
                                   "err_abdomen", "err_hips", "err_knees", "err_arms"])
    for k, e in F["cells"].items():
        for g, key in (("fallers_last2s", "fallers_last2s"), ("survivors_matched", "survivors_matched")):
            if key in e:
                x = e[key]
                w.writerow([k, e["n"], e["n_falls"], g, x["err_all"], x["sat_cmd"], x["sat_act"], x["hf_fc"], x["hf_5"], *x["err_group"].values()])
p = R / "verification/cpu_vs_mjx.json"
if p.exists():
    C = json.loads(p.read_text())
    with open(D / "cpu_vs_mjx.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fc", "cpu_survival", "mjx_survival", "cpu_speed", "mjx_speed", "same_outcome_per_seed", "pass"])
        for k, r in C["rows"].items():
            w.writerow([k, r["cpu_survival"], r["mjx_survival"], r["cpu_speed"], r["mjx_speed"], r["same_outcome_per_seed"], r["pass"]])
print("ok", len(eps), "episodes")
