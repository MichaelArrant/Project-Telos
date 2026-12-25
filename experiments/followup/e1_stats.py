"""E1 (docs/plans/2026-12-24_followup_protocol.md): statistics and performance map from the 15,600 saved
validation episodes. No new episodes.

    .venv/Scripts/python.exe experiments/followup/e1_stats.py
"""
import csv
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/followup/e1"
OUT.mkdir(parents=True, exist_ok=True)
eps = json.loads((ROOT / "results/phase3/validation/validation_p3.json").read_text())["episodes"]

GROUPS = {"ideal motors": "ours_s", "random 3-30 Hz": "p3_rand_s", "random 3-200 Hz": "p3_wide_s",
          "3-200 Hz + 25% ideal": "p3_ideal_s"}
POL = [f"{g}{i}" for g in GROUPS.values() for i in range(3)]
FCS = sorted({float(e["fc"]) for e in eps}, reverse=True)
SEEDS = sorted({e["seed"] for e in eps})
S = np.zeros((len(POL), len(FCS), len(SEEDS)), bool)
V = np.full(S.shape, np.nan)
for e in eps:
    i = (POL.index(e["policy"]), FCS.index(float(e["fc"])), SEEDS.index(e["seed"]))
    S[i], V[i] = e["survived"], e["speed"]
C = S & (V >= 1.0)  # combined success
name = lambda f: "inf" if math.isinf(f) else f"{f:g}"

# one set of resampled start states per replicate, shared by every policy and bandwidth
rng = np.random.default_rng(0)
idx = rng.integers(0, len(SEEDS), (4000, len(SEEDS)))
boot = {k: A[:, :, idx].mean(-1) for k, A in (("survival", S), ("combined", C))}  # (pol, fc, rep)

with open(OUT / "performance_map.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["policy", "fc_hz", "n", "survival", "survival_lo", "survival_hi", "combined", "combined_lo",
                "combined_hi", "speed_survivors", "sat_cmd_survivors", "cmd_jerk_survivors", "hf5_survivors",
                "cot_survivors"])
    for p, pol in enumerate(POL):
        for k, fc in enumerate(FCS):
            alive = [e for e in eps if e["policy"] == pol and float(e["fc"]) == fc and e["survived"]]
            m = lambda key: np.mean([e[key] for e in alive if e[key] is not None]) if alive else ""
            q = lambda key: np.percentile(boot[key][p, k], [2.5, 97.5])
            w.writerow([pol, name(fc), len(SEEDS), S[p, k].mean(), *q("survival"), C[p, k].mean(), *q("combined"),
                        m("speed"), m("sat_cmd"), m("cmd_jerk"), m("cmd_hf_share_above_5hz"), m("cot")])

fig, axs = plt.subplots(3, 1, figsize=(10, 12))
labels = [f"{g} s{i}" for g in GROUPS for i in range(3)]
speed = np.array([[np.mean(V[p, k][S[p, k]]) if S[p, k].sum() >= 10 else np.nan for k in range(len(FCS))]
                  for p in range(len(POL))])
for ax, M, title, vmax, fmt in ((axs[0], S.mean(-1) * 100, "Survival, 15 s (%)", 100, "{:.0f}"),
                                (axs[1], speed, "Speed of survivors (m/s), blank under 10 survivors", 1.6, "{:.1f}"),
                                (axs[2], C.mean(-1) * 100, "Combined success: survived AND at least 1 m/s (%)", 100, "{:.0f}")):
    ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
    for p in range(len(POL)):
        for k in range(len(FCS)):
            if not np.isnan(M[p, k]):
                ax.text(k, p, fmt.format(M[p, k]), ha="center", va="center", fontsize=7,
                        color="white" if M[p, k] > 0.55 * vmax else "black")
    ax.set_xticks(range(len(FCS)), [name(f) if not math.isinf(f) else "ideal" for f in FCS])
    ax.set_yticks(range(len(POL)), labels, fontsize=7)
    for y in (2.5, 5.5, 8.5):
        ax.axhline(y, color="black", lw=1)
    ax.set_title(title, fontsize=11)
axs[2].set_xlabel("motor bandwidth at test (Hz)")
fig.tight_layout()
fig.savefig(OUT / "performance_map.png", dpi=160)


def exact_two_sample(a, b):
    """Two-sided exact permutation p of the difference in means, training seed as the unit."""
    x = np.array(a + b)
    obs = abs(np.mean(a) - np.mean(b))
    d = [abs(x[list(c)].mean() - x[[i for i in range(len(x)) if i not in c]].mean())
         for c in itertools.combinations(range(len(x)), len(a))]
    return float(np.mean(np.array(d) >= obs - 1e-12))


summ = json.loads((ROOT / "results/phase3/validation/summary.json").read_text())
out = {"n_start_states": len(SEEDS), "groups": {}}
MID = [k for k, f in enumerate(FCS) if f in (8.0, 6.0, 5.0, 4.0)]
per_seed = {}
for g, pre in GROUPS.items():
    ps = [POL.index(f"{pre}{i}") for i in range(3)]
    per_seed[g] = {"f_c50_hz": [summ[f"{pre}{i}"]["f_c50"] for i in range(3)],
                   "combined_ideal": [float(C[p, 0].mean()) for p in ps],
                   "combined_mean_4_to_8hz": [float(C[p][MID].mean()) for p in ps],
                   "survival_mean_4_to_8hz": [float(S[p][MID].mean()) for p in ps],
                   "combined_mean_all_13": [float(C[p].mean()) for p in ps]}
ref = per_seed["ideal motors"]
for g, d in per_seed.items():
    out["groups"][g] = {m: {"seeds": v, "mean": float(np.mean(v)), "range": [min(v), max(v)],
                            **({} if g == "ideal motors" else
                               {"mean_minus_ideal": float(np.mean(v) - np.mean(ref[m])),
                                "seed_pairs_all_better": bool(max(v) < min(ref[m]) if m.startswith("f_c50")
                                                              else min(v) > max(ref[m])),
                                "exact_p_two_sided": exact_two_sample(v, ref[m])})}
                        for m, v in d.items()}
(OUT / "summary.json").write_text(json.dumps(out, indent=1))
for g, d in out["groups"].items():
    print(g)
    for m, v in d.items():
        extra = "" if g == "ideal motors" else f"  diff {v['mean_minus_ideal']:+.2f} all-better {v['seed_pairs_all_better']} p {v['exact_p_two_sided']:.2f}"
        print(f"   {m:24s} {[round(x, 2) for x in v['seeds']]}{extra}")

# runs behind the policies
runs = {**{f"ours_s{i}": f"sac_jax_hum_lsmax0_mreg_s{i}" for i in range(3)},
        **{f"p3_rand_s{i}": f"p3b_rand3to30_s{i}" for i in range(3)},
        **{f"p3_wide_s{i}": f"p3c_wide3to200_s{i}" for i in range(3)},
        **{f"p3_ideal_s{i}": f"p3d_wideideal_s{i}" for i in range(3)}}
# sensitivity of the combined measure to the speed bar (added after seeing the 1 m/s results; exploratory)
sens = {f"{bar}": {pol: float((S[p] & (V[p] >= bar))[MID].mean()) for p, pol in enumerate(POL)} for bar in (0.5, 0.75, 1.0)}
(OUT / "speed_bar_sensitivity.json").write_text(json.dumps(sens, indent=1))
print("\ncombined success at 4-8 Hz by speed bar (0.5 / 0.75 / 1.0 m/s)")
for pol in POL:
    print(f"   {pol:12s}", " ".join(f"{sens[b][pol]:.2f}" for b in sens))

print("\nin-training speed (own training bandwidths, MJX), mean of evaluations in each window of env steps")
curves = {}
for pol, run in runs.items():
    rows = list(csv.DictReader(open(ROOT / "runs" / run / "evals.csv")))
    t = np.array([float(r["env_steps"]) for r in rows])
    v = np.array([float(r["speed_mean"]) for r in rows])
    s = np.array([float(r["survival_rate"]) for r in rows])
    win = [(0, 1e6), (1e6, 2e6), (2e6, 3.1e6)]
    curves[pol] = {"speed": [float(v[(t > a) & (t <= b)].mean()) for a, b in win],
                   "survival": [float(s[(t > a) & (t <= b)].mean()) for a, b in win], "n_evals": len(rows)}
    print(f"   {pol:12s} speed", [round(x, 2) for x in curves[pol]["speed"]], "survival",
          [round(x, 2) for x in curves[pol]["survival"]])
(OUT / "training_curves.json").write_text(json.dumps(curves, indent=1))
