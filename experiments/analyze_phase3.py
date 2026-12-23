"""Phase 3C: applies the Stage 2B protocol (100-seed rule, Wilson intervals, f_c50) to Phase 3 policies, and the
A1-A3 criteria of docs/phase3/PLAN.md, against ours s0 on the same seeds (4000-4099).
    python experiments/analyze_phase3.py --rule      # prints the cells that need seeds 4050-4099
    python experiments/analyze_phase3.py             # writes results/phase3/sweep/summary.json + figure
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase2"))
from analyze_sweep import crossings, wilson  # noqa: E402


def rule(eps):
    """STAGE2B_PROTOCOL rule (cells with 10-90% survival plus neighbouring cutoffs) for the Phase 3 policies and ours s0-s2."""
    cells = []
    for p in sorted({e["policy"] for e in eps}):
        fcs = sorted({float(e["fc"]) for e in eps if e["policy"] == p}, reverse=True)
        s = [np.mean([e["survived"] for e in eps if e["policy"] == p and float(e["fc"]) == f]) for f in fcs]
        sel = set()
        for i, v in enumerate(s):
            if 0.10 <= v <= 0.90:
                sel |= {j for j in (i - 1, i, i + 1) if 0 <= j < len(fcs)}
        cells += [(p, fcs[j]) for j in sorted(sel)]
    return cells


def rising(fcs, surv, level):
    """Fast-side edge: where survival crosses `level` upward as fc decreases (policies that fail with fast motors)."""
    return crossings(fcs, [1 - x for x in surv], 1 - level + 1e-9)
R = ROOT / "results/phase3"
TRAIN_FC = {"p3_fc10_s0": 10.0, "p3_fc6_s0": 6.0, "p3_fc3_s0": 3.0}


def load():
    eps = []
    for p in sorted(R.glob("sweep/p3_*.json")) + sorted(R.glob("baseline/*.json")):
        eps += json.loads(p.read_text())["episodes"]
    return eps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rule", action="store_true"); a = ap.parse_args()
    eps = load()
    if a.rule:
        print(json.dumps(rule([e for e in eps if e["seed"] < 4050])))
        return
    rng = np.random.default_rng(0)
    out = {}
    for pol in sorted({e["policy"] for e in eps}):
        fcs = sorted({float(e["fc"]) for e in eps if e["policy"] == pol}, reverse=True)
        cells = {f: [e for e in eps if e["policy"] == pol and float(e["fc"]) == f] for f in fcs}
        surv = [float(np.mean([e["survived"] for e in cells[f]])) for f in fcs]
        f50 = crossings(fcs, surv, 0.5)
        boot = []
        for _ in range(2000):
            s = [float(rng.binomial(len(cells[f]), p) / len(cells[f])) for f, p in zip(fcs, surv)]
            c = crossings(fcs, s, 0.5)
            if c:
                boot.append(c)
        d = {"cells": {}, "f_c50_crossings": f50, "fast_side_edge": rising(fcs, surv, 0.5),
             "crossing_boot95": [[float(np.percentile([b[i] for b in boot if len(b) == len(f50)], q)) for q in (2.5, 97.5)] for i in range(len(f50))]}
        for f, p in zip(fcs, surv):
            c = cells[f]; k = sum(e["survived"] for e in c)
            sp = [e["speed"] for e in c if e["survived"]]
            d["cells"]["inf" if math.isinf(f) else f"{f:g}"] = {"n": len(c), "survival": p, "wilson95": list(wilson(k, len(c))),
                "speed_survivors": float(np.mean(sp)) if sp else None, "sat_cmd": float(np.mean([e["sat_cmd"] for e in c]))}
        nom = d["cells"]["inf"]
        d["A3_nominal_survival_ge_95"] = nom["survival"] >= 0.95
        d["A3_nominal_speed_ge_1"] = bool(nom["speed_survivors"] and nom["speed_survivors"] >= 1.0)
        if pol in TRAIN_FC:
            d["A1_survival_at_training_fc"] = d["cells"][f"{TRAIN_FC[pol]:g}"]["survival"]
        out[pol] = d
    (R / "sweep/summary.json").write_text(json.dumps(out, indent=1))
    for pol, d in out.items():
        print(pol, "slow edge", [round(x, 2) for x in d["f_c50_crossings"]], d["crossing_boot95"], "fast edge", [round(x, 1) for x in d["fast_side_edge"]], "nominal", d["cells"]["inf"]["survival"], "A1", d.get("A1_survival_at_training_fc"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    style = {"ours_s0": ("#666666", "ideal motors (Phase 1)"), "p3_fc10_s0": ("#1f5fbf", "trained at 10 Hz"),
             "p3_fc6_s0": ("#c9611f", "trained at 6 Hz"), "p3_fc3_s0": ("#2a8c55", "trained at 3 Hz"), "p3_rand_s0": ("#8a3ab9", "trained randomized 3-30 Hz")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for pol, (col, lab) in style.items():
        if pol not in out:
            continue
        keys = list(out[pol]["cells"]); x = [80 if k == "inf" else float(k) for k in keys]
        ax[0].plot(x, [100 * out[pol]["cells"][k]["survival"] for k in keys], marker="o", ms=3, color=col, label=lab)
        ax[1].plot(x, [out[pol]["cells"][k]["speed_survivors"] or np.nan for k in keys], marker="o", ms=3, color=col, label=lab)
    for x_ in ax:
        x_.set_xscale("log"); x_.set_xticks([2, 3, 4, 6, 10, 20, 40, 80]); x_.set_xticklabels(["2", "3", "4", "6", "10", "20", "40", "ideal"])
        x_.minorticks_off(); x_.set_xlabel("motor bandwidth at test (Hz)")
    ax[0].set_ylabel("survival, 15 s (%)"); ax[1].set_ylabel("speed of survivors (m/s)"); ax[0].legend(fontsize=7, frameon=False)
    (ROOT / "docs/phase3/figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(ROOT / "docs/phase3/figures/p3_round1_curves.png", dpi=160)


if __name__ == "__main__":
    main()
