"""Stage 2B analysis, as fixed in docs/phase2/STAGE2B_PROTOCOL.md.

    .venv/Scripts/python.exe experiments/phase2/analyze_sweep.py          # summary + figures
    .venv/Scripts/python.exe experiments/phase2/analyze_sweep.py --rule   # print cells that get 100 seeds
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SW = ROOT / "results/phase2/sweep"
FIG = ROOT / "docs/phase2/figures"
FCS = [float("inf"), 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2]
POLS = ["ours_s0", "ours_s1", "ours_s2", "sb3_s0", "sb3_s1", "base_s0"]
LABEL = {"ours_s0": "ours s0 (reference)", "ours_s1": "ours s1", "ours_s2": "ours s2",
         "sb3_s0": "SB3 s0", "sb3_s1": "SB3 s1", "base_s0": "ours, no fixes (Phase 1 base s0)"}


def load():
    eps = []
    for f in ("sweep_50.json", "sweep_extra.json"):
        p = SW / f
        if p.exists():
            eps += json.loads(p.read_text())["episodes"]
    for e in eps:
        e["fc"] = float(e["fc"])
    return eps


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def crossings(fcs, surv, level):
    """fcs descending (inf first). Returns all cutoffs where survival crosses `level` going down in fc,
    interpolated in log(fc). inf is treated as the first point but never interpolated against."""
    out = []
    for i in range(len(fcs) - 1):
        f1, f2, s1, s2 = fcs[i], fcs[i + 1], surv[i], surv[i + 1]
        if s1 >= level > s2:
            if not math.isfinite(f1):
                out.append(f2)  # drops between inf and the first finite level: report the first finite level
            else:
                w = (s1 - level) / (s1 - s2)
                out.append(math.exp(math.log(f1) + w * (math.log(f2) - math.log(f1))))
    return out


def rule(eps):
    cells = []
    for p in POLS:
        s = [np.mean([e["survived"] for e in eps if e["policy"] == p and e["fc"] == fc and e["seed"] < 3050]) for fc in FCS]
        hit = {i for i, v in enumerate(s) if 0.10 <= v <= 0.90}
        sel = set()
        for i in hit:
            sel |= {j for j in (i - 1, i, i + 1) if 0 <= j < len(FCS)}
        cells += [(p, FCS[j]) for j in sorted(sel)]
    return cells


def summarize(eps, n_boot=2000, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    out = {}
    for p in POLS:
        pe = [e for e in eps if e["policy"] == p]
        if not pe:
            continue
        cells, surv_vec = {}, []
        for fc in FCS:
            ce = [e for e in pe if e["fc"] == fc]
            k, n = sum(e["survived"] for e in ce), len(ce)
            alive = [e for e in ce if e["survived"]]
            falls = [e["fall_time_s"] for e in ce if not e["survived"]]

            def m(key, src=ce):
                v = [e[key] for e in src if e.get(key) is not None]
                return float(np.mean(v)) if v else None
            cells[str(fc)] = {
                "n": n, "survival": k / n if n else None, "wilson95": wilson(k, n),
                "speed": m("speed"), "speed_survivors": m("speed", alive), "n_survivors": len(alive),
                "median_fall_time_s": float(np.median(falls)) if falls else None,
                "frac_falls_before_2s": float(np.mean([f < 2.0 for f in falls])) if falls else None,
                "track_err": m("track_err"), "sat_cmd": m("sat_cmd"), "sat_act": m("sat_act"),
                "cot_survivors": m("cot", alive), "cmd_hf_share_above_fc": m("cmd_hf_share_above_fc"),
                "cmd_hf_share_above_5hz": m("cmd_hf_share_above_5hz"), "cmd_jerk": m("cmd_jerk"),
                "track_err_group": {g: float(np.mean([e["track_err_group"][g] for e in ce])) for g in ce[0]["track_err_group"]} if ce else None,
            }
            surv_vec.append(k / n if n else float("nan"))
        c50, c90 = crossings(FCS, surv_vec, 0.5), crossings(FCS, surv_vec, 0.9)
        # bootstrap over the 50 matched seeds (all cells have them); cells with 100 seeds use their own
        seeds = sorted({e["seed"] for e in pe if e["seed"] < 3050})
        by = {(e["fc"], e["seed"]): e["survived"] for e in pe}
        boots = []
        for _ in range(n_boot):
            s_idx = rng.choice(seeds, len(seeds), replace=True)
            sv = []
            for fc in FCS:
                extra = [s for s in range(3050, 3100) if (fc, s) in by]
                pool = list(s_idx) + (list(rng.choice(extra, len(extra), replace=True)) if extra else [])
                sv.append(np.mean([by[(fc, s)] for s in pool]))
            c = crossings(FCS, sv, 0.5)
            boots.append(max(c) if c else float("nan"))
        boots = np.array(boots)
        out[p] = {"cells": cells, "f_c50_crossings": c50, "f_c50": max(c50) if c50 else None,
                  "f_c50_boot95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                  "f_c50_boot_nonmonotonic_frac": None,
                  "f_c90_crossings": c90, "f_c90": max(c90) if c90 else None,
                  "monotonic": bool(all(surv_vec[i] >= surv_vec[i + 1] for i in range(len(surv_vec) - 1)))}
    groups = {"ours": ["ours_s0", "ours_s1", "ours_s2"], "sb3": ["sb3_s0", "sb3_s1"]}
    tv = {}
    for g, ps in groups.items():
        v = [out[p]["f_c50"] for p in ps if p in out and out[p]["f_c50"]]
        if v:
            tv[g] = {"f_c50_per_seed": v, "mean": float(np.mean(v)), "min": min(v), "max": max(v), "n_training_seeds": len(v)}
    return {"policies": out, "training_seed_variability": tv}


def figures(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {"ours_s0": "#1f5fbf", "ours_s1": "#4f8fe6", "ours_s2": "#8bb8f2",
           "sb3_s0": "#c9611f", "sb3_s1": "#eba36c", "base_s0": "#666666"}
    ls = {"base_s0": "--"}
    xs = [60] + FCS[1:]  # plot inf at 60 Hz
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for p, d in S["policies"].items():
        sv = [d["cells"][str(fc)]["survival"] for fc in FCS]
        lo = [d["cells"][str(fc)]["wilson95"][0] for fc in FCS]
        hi = [d["cells"][str(fc)]["wilson95"][1] for fc in FCS]
        sp = [d["cells"][str(fc)]["speed_survivors"] for fc in FCS]
        ax[0].plot(xs, np.array(sv) * 100, marker="o", ms=3, color=col[p], ls=ls.get(p, "-"), lw=1.4, label=LABEL[p])
        ax[0].fill_between(xs, np.array(lo) * 100, np.array(hi) * 100, color=col[p], alpha=0.10, lw=0)
        ax[1].plot([x for x, s in zip(xs, sp) if s is not None], [s for s in sp if s is not None], "o-", ms=3,
                   color=col[p], ls=ls.get(p, "-"), lw=1.4)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(xs)
        a.set_xticklabels(["∞"] + [f"{f:g}" for f in FCS[1:]])
        a.minorticks_off()
        a.invert_xaxis()
        a.set_xlabel("actuator bandwidth fc (Hz)   ← faster · slower →")
    ax[0].axhline(50, color="#bbb", lw=0.7)
    ax[0].set_ylabel("survival, 15 s episodes (%)")
    ax[0].set_title("Survival (shaded: 95% Wilson interval, evaluation seeds)", fontsize=9)
    ax[1].set_ylabel("forward speed of survivors (m/s)")
    ax[1].set_title("Speed (survivors only)", fontsize=9)
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "p2_degradation_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, (p, d) in enumerate(S["policies"].items()):
        if d["f_c50"]:
            lo, hi = d["f_c50_boot95"]
            ax.errorbar(d["f_c50"], i, xerr=[[d["f_c50"] - lo], [hi - d["f_c50"]]], fmt="o", color=col[p], capsize=3)
    ax.set_yticks(range(len(S["policies"])))
    ax.set_yticklabels([LABEL[p] for p in S["policies"]])
    ax.set_xlabel("f_c50: bandwidth where survival falls to 50% (Hz)\nbars: 95% bootstrap interval over evaluation seeds (not training seeds)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "p2_fc50.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rule", action="store_true")
    a = p.parse_args()
    eps = load()
    if a.rule:
        cells = rule(eps)
        print(json.dumps([[c[0], c[1]] for c in cells]))
        return
    S = summarize(eps)
    (SW / "summary.json").write_text(json.dumps(S, indent=1))
    figures(S)
    for p, d in S["policies"].items():
        print(f"{p:8s} f_c50 {d['f_c50'] and round(d['f_c50'], 2)} Hz  95% [{d['f_c50_boot95'][0]:.2f}, {d['f_c50_boot95'][1]:.2f}]"
              f"  f_c90 {d['f_c90'] and round(d['f_c90'], 2)}  crossings50 {[round(c, 2) for c in d['f_c50_crossings']]}  monotonic {d['monotonic']}")
    print(json.dumps(S["training_seed_variability"], indent=1))


if __name__ == "__main__":
    main()
