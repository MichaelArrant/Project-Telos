"""Analysis of the Phase 4 held-out test and Phase 5 sweeps, by the rules frozen in the protocols.

    python experiments/phase5/analyze.py phase4 | 5a | 5b | 5c      # writes summary.json and summary.csv next to the raw files
"""
import csv
import json
import math
import sys
from itertools import combinations

import numpy as np

import cells
import model as M
import policies

FAM, EV = list(policies.RUNS), policies.EVALUABLE
BARS = {"1.0": 1.0, "0.75": 0.75}
DIR = {"phase4": M.ROOT / "results/phase4/held_out", "5a": M.ROOT / "results/phase5/5a", "5b": M.ROOT / "results/phase5/5b", "5c": M.ROOT / "results/phase5/5c"}


class Study:
    def __init__(self, name, conds):
        self.dir, self.raw = DIR[name], {}
        for c in conds:
            d = json.loads((self.dir / f"{c.name}.json").read_text())
            assert d["condition"]["name"] == c.name and d["policies"] == policies.NAMES
            m = {k: np.array(v, float) for k, v in d["metrics"].items()}
            shape = (15, len(d["start_states"]))
            assert all(v.shape == shape and np.isfinite(v).all() for v in m.values()), c.name
            self.raw[c.name], self.starts = m, d["start_states"]
        assert len({json.dumps(json.loads((self.dir / f"{c.name}.json").read_text())["start_states"]) for c in conds}) == 1
        self.names = list(self.raw)

    def episodes(self, cond, bar=1.0):
        m = self.raw[cond]
        return (m["survived"] == 1) & (m["speed"] >= bar)

    def success(self, cond, fam=None, bar=1.0):
        """Percent, by training seed 0-4 of a family (or all 15 policies)."""
        x = 100 * self.episodes(cond, bar).mean(1)
        return x if fam is None else x[FAM.index(fam) * 5:][:5]

    def metric(self, cond, key, fam, survivors=False):
        m, i = self.raw[cond], FAM.index(fam) * 5
        x, s = m[key][i:i + 5], m["survived"][i:i + 5] == 1
        return [float(a[b].mean()) if (b.any() if survivors else True) else math.nan for a, b in zip(x, s if survivors else np.ones_like(s))]

    def boot(self, cond, fam, base=None, bar=1.0, n=2000):
        """95% interval over start states of the evaluable-seed mean (or of its change from `base`), in points."""
        i = [FAM.index(fam) * 5 + s for s in EV[fam]]
        x = self.episodes(cond, bar)[i].astype(float)
        if base:
            x = x - self.episodes(base, bar)[i]
        x = x.mean(0)
        idx = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
        return [float(v) for v in 100 * np.quantile(x[idx].mean(1), [.025, .975])]


def ev(x, fam):
    return np.asarray(x)[EV[fam]]


def label(drops, fam):
    """Robustness label for one family and condition (protocol section 6)."""
    d = ev(drops, fam)
    if (d <= 10).sum() >= policies.NEEDED[fam]:
        return "robust"
    return "not robust" if (d >= 20).sum() >= policies.NEEDED[fam] else "inconclusive"


def table(st, ideal="ideal"):
    rows = []
    for c in st.names:
        for f in FAM:
            s, base = st.success(c, f), st.success(ideal, f)
            row = {"condition": c, "family": f, "success_mean_evaluable": float(ev(s, f).mean()), "label": label(base - s, f)}
            lo, hi = st.boot(c, f)
            row.update(success_ci_low=lo, success_ci_high=hi)
            alt = label(st.success(ideal, f, .75) - st.success(c, f, .75), f)
            row.update(success075_mean_evaluable=float(ev(st.success(c, f, .75), f).mean()), label_075=alt, speed_bar_dependent=alt != row["label"])
            row.update({f"success_s{i}": float(v) for i, v in enumerate(s)})
            row.update({f"survival_s{i}": 100 * v for i, v in enumerate(st.metric(c, "survived", f))})
            row.update({f"speed_survivors_s{i}": v for i, v in enumerate(st.metric(c, "speed", f, True))})
            for k in ("track_err", "sat_cmd", "sat_act", "knee_flex_median_deg", "knee_cut_fraction", "knee_torque_lost_fraction", "arm_floor_uses"):
                row[k] = float(np.mean(ev(st.metric(c, k, f), f)))
            rows.append(row)
    return rows


def compare(a, b, seeds, margin=20):
    """a against b, paired by training seed, in points."""
    d = np.asarray(a)[seeds] - np.asarray(b)[seeds]
    v = "supported" if (d > 0).all() and d.mean() >= margin else "not supported" if (d < 0).all() and d.mean() <= -margin else "inconclusive"
    flips = np.array([[1 if k >> i & 1 else -1 for i in range(len(d))] for k in range(2 ** len(d))])
    return {"difference_by_seed": d.tolist(), "mean": float(d.mean()), "verdict": v, "sign_flip_p": float(np.mean(abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-9))}


def phase4(st):
    sets = {"P4-H1 pure delay (9, 12, 15 ms)": ["delay_9ms", "delay_12ms", "delay_15ms"],
            "P4-H2 one slow joint group (6 Hz)": [f"{g}@6Hz" for g in cells.GROUPS]}
    out = {}
    for h, cs in sets.items():
        out[h] = {}
        for bar_name, bar in BARS.items():
            m = {f: np.mean([st.success(c, f, bar) for c in cs], 0) for f in FAM}
            out[h][f"bar {bar_name} m/s"] = {"mean_success_by_seed": {f: v.tolist() for f, v in m.items()},
                                             "wide vs ideal": compare(m["wide"], m["ideal"], [0, 2, 3, 4]),
                                             "wide+ideal vs ideal (secondary)": compare(m["wide+ideal"], m["ideal"], [0, 2, 3, 4])}
    return out


def shapley(st, fc, bar=1.0):
    """Share of the loss (ideal minus all-slow success, in points) credited to each group, for all 15 policies."""
    G = cells.GROUPS
    loss = {(): np.zeros(15)}
    base = st.success("ideal", bar=bar)
    for n in range(1, 5):
        for c in combinations(G, n):
            loss[c] = base - st.success(cells.slow(c, fc).name, bar=bar)
    out = {}
    for g in G:
        rest = [x for x in G if x != g]
        out[g] = sum(math.factorial(n) * math.factorial(3 - n) / 24 * (loss[tuple(x for x in G if x in c or x == g)] - loss[c])
                     for n in range(4) for c in combinations(rest, n))
    total = sum(out.values())
    assert np.allclose(total, loss[tuple(G)])
    return out, total


def study_5a(st):
    G, res = cells.GROUPS, {}
    for bar_name, bar in BARS.items():
        for fc in (10.0, 6.0):
            sh, total = shapley(st, fc, bar)
            res[f"shapley {fc:g} Hz, bar {bar_name}"] = {"points_by_group": {g: dict(zip(policies.NAMES, v.round(2).tolist())) for g, v in sh.items()},
                                                         "total_loss": dict(zip(policies.NAMES, total.round(2).tolist()))}
        sh, _ = shapley(st, 10.0, bar)
        top = {s: max(G, key=lambda g: sh[g][s]) for s in EV["ideal"]}
        hips = [t == "hips" for t in top.values()]
        res[f"H1, bar {bar_name}"] = {"largest_share": top, "verdict": "supported" if all(hips) else "not supported" if not any(hips) else "inconclusive"}
    # protocol section 5, items 2 and 5: what 5C must test
    ok = [FAM.index(f) * 5 + s for f in FAM for s in EV[f]]
    mean = lambda c: float(st.success(c)[ok].mean())
    single = {fc: {g: mean(f"{g}@{fc}Hz") for g in G} for fc in (10, 6)}
    pairs = {"+".join(p): mean(f"{'+'.join(p)}@10Hz") for p in combinations(G, 2)}
    own = {fc: {s: min(G, key=lambda g: st.success(f"{g}@{fc}Hz", "wide")[s]) for s in range(5)} for fc in (10, 6)}
    res["selection for 5C"] = {"mean success, 13 evaluable policies": {"single": single, "pairs at 10 Hz": pairs},
                               "worst_single": {fc: min(v, key=v.get) for fc, v in single.items()}, "worst_pair_10hz": min(pairs, key=pairs.get),
                               "wide_own_worst_group": own}
    return res


def study_5b(st):
    res = {}
    for c in st.names:
        geo, _, rest = c.partition("_")
        if geo == "rotary" or c == "ideal":
            continue
        rest = rest.removesuffix("_v2")                      # corrected added-inertia cells (protocol Amendment 4)
        twin = f"rotary_{rest}" if f"rotary_{rest}" in st.raw else "rotary_T100_winf"
        res[f"{c} minus {twin}"] = {f: {"by_seed": (st.success(c, f) - st.success(twin, f)).tolist(), "mean_evaluable": float(ev(st.success(c, f) - st.success(twin, f), f).mean())} for f in FAM}
    return res


def write(study, st, extra, ideal="ideal"):
    rows = table(st, ideal)
    with open(st.dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    (st.dir / "summary.json").write_text(json.dumps({"study": study, "episodes": len(st.names) * 15 * len(st.starts), "results": extra}, indent=1))
    return rows


def show(rows):
    for r in rows:
        print(f"{r['condition']:32s} {r['family']:11s} {r['success_mean_evaluable']:5.0f} [{r['success_ci_low']:3.0f},{r['success_ci_high']:4.0f}] "
              f"{'/'.join(f'{r[f"success_s{i}"]:.0f}' for i in range(5)):20s} surv {'/'.join(f'{r[f"survival_s{i}"]:.0f}' for i in range(5)):20s} {r['label']}{' *' if r['speed_bar_dependent'] else ''}")


if __name__ == "__main__":
    s = sys.argv[1]
    if s == "phase4":
        st = Study(s, cells.study_phase4()); extra = phase4(st); rows = write(s, st, extra)
    elif s == "5a":
        st = Study(s, cells.study_5a()); extra = study_5a(st); rows = write(s, st, extra)
    elif s == "5b":
        st = Study(s, cells.study_5b()); extra = study_5b(st)
        rows = write(s, st, extra, "rotary_T100_winf")      # rotary knee without a speed limit = Humanoid-v5's own knee
    show(rows)
    print(json.dumps(extra, indent=1)[:6000])
