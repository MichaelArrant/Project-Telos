"""Applies the rules of protocol Amendment 3 to the time-step check. Called by `timestep_check.py analyze`."""
import csv
import json
from itertools import combinations

import numpy as np

import policies
import timestep_check as T
from analyze import label

FAM = list(policies.RUNS)
IDX = {f: [i for i, n in enumerate(T.NAMES) if n.rsplit("_s", 1)[0] == f] for f in FAM}
BOOT = np.random.default_rng(0).integers(0, len(T.STARTS), (10000, len(T.STARTS)))


def load():
    raw = {}
    for c in T.CONDS:
        for step in T.STEPS:
            d = json.loads((T.OUT / f"{c.name}__{step}.json").read_text())
            assert d["policies"] == T.NAMES and d["start_states"] == T.STARTS
            raw[c.name, step] = {k: np.array(v, float) for k, v in d["metrics"].items()}
            assert raw[c.name, step]["speed"].shape == (13, 100)
    return raw


def interval(x):
    """x: [policy][start state] in points. Mean and 95% interval over start states."""
    x = x.mean(0)
    return [float(x.mean()), *(float(v) for v in np.quantile(x[BOOT].mean(1), [.025, .975]))]


def analyze(raw, bar):
    S = {k: 100. * ((m["survived"] == 1) & (m["speed"] >= bar)) for k, m in raw.items()}
    ref = T.REF.name
    deg = {(c.name, s): S[ref, s] - S[c.name, s] for c in T.CONDS[1:] for s in T.STEPS}
    out = {"conditions": {}, "orders": [], "labels": {}}
    for c in T.CONDS[1:]:
        n = c.name
        D = deg[n, "0.3ms"] - deg[n, "3ms"]
        m, lo, hi = interval(D)
        v = "consistent" if abs(m) <= 5 and lo >= -10 and hi <= 10 else "material" if lo > 5 or hi < -5 else "unresolved"
        fam = {}
        for f in FAM:
            x = interval(D[IDX[f]])
            fam[f] = {"D": x, "material": x[1] > 5 or x[2] < -5}
            lab = {}
            for s in T.STEPS:
                drop = np.zeros(5); drop[policies.EVALUABLE[f]] = deg[n, s][IDX[f]].mean(1)
                lab[s] = label(drop, f)
            out["labels"][f"{n} | {f}"] = {**lab, "material": set(lab.values()) == {"robust", "not robust"}, "changed": len(set(lab.values())) > 1}
        out["conditions"][n] = {"degradation 3 ms": interval(deg[n, "3ms"]), "degradation 0.3 ms": interval(deg[n, "0.3ms"]), "D": [m, lo, hi], "rule 1": v, "families": fam,
                                "D by policy": dict(zip(T.NAMES, D.mean(1).tolist()))}

    def order(name, study, a, b):
        """a, b: step -> [policy][start] success"""
        x = {s: interval(a[s] - b[s]) for s in T.STEPS}
        flip = x["3ms"][0] * x["0.3ms"][0] < 0
        out["orders"].append({"comparison": name, "study": study, **x, "order changes": flip, "material": flip and all(v[1] > 0 or v[2] < 0 for v in x.values())})
    pick = lambda n, ix: {s: S[n, s][ix] for s in T.STEPS}
    for study, cs in (("5A", T.STUDY_A), ("5B", T.KNEES)):
        for a, b in combinations(cs, 2):
            for f, ix in {**IDX, "all policies": list(range(13))}.items():
                order(f"{a.name} - {b.name} | {f}", study, pick(a.name, ix), pick(b.name, ix))
    pair = {f: [T.NAMES.index(f"{f}_s{i}") for i in (0, 2, 3, 4)] for f in ("wide", "ideal")}
    for c in T.CONDS[1:]:
        order(f"wide - ideal | {c.name}", "5A" if c in T.STUDY_A else "5B", pick(c.name, pair["wide"]), pick(c.name, pair["ideal"]))
    out["verdict"] = {}
    for study, cs in (("5A", T.STUDY_A), ("5B", T.STUDY_B)):
        names = [c.name for c in cs]
        bad = [f"{n}: {out['conditions'][n]['rule 1']} (rule 1)" for n in names if out["conditions"][n]["rule 1"] != "consistent"]
        bad += [f"{n}, {f}: family (rule 2)" for n in names for f in FAM if out["conditions"][n]["families"][f]["material"]]
        bad += [f"{o['comparison']}: reversal (rule 3)" for o in out["orders"] if o["study"] == study and o["material"]]
        bad += [f"{k}: label flip (rule 4)" for k, v in out["labels"].items() if v["material"] and k.split(" | ")[0] in names]
        out["verdict"][study] = {"consistent": not bad, "problems": bad}
    return out


def main():
    raw = load()
    res = {f"bar {b} m/s": analyze(raw, b) for b in (1.0, .75)}
    (T.OUT / "summary.json").write_text(json.dumps(res, indent=1))
    with open(T.OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ("survived", "speed", "sat_cmd", "sat_act", "track_err", "knee_cut_fraction")
        w.writerow(["condition", "step", "family", "walking_success"] + list(keys) + ["speed_of_survivors"])
        for (c, s), m in raw.items():
            for fam, ix in {**IDX, "all": list(range(13))}.items():
                up = m["survived"][ix] == 1
                w.writerow([c, s, fam, round(100 * float((up & (m["speed"][ix] >= 1)).mean()), 2)] + [round(float(m[k][ix].mean()), 4) for k in keys]
                           + [round(float(m["speed"][ix][up].mean()), 4) if up.any() else ""])
    f3 = lambda x: f"{x[0]:6.1f} [{x[1]:6.1f},{x[2]:6.1f}]"
    for bar, r in res.items():
        print("==", bar)
        for n, c in r["conditions"].items():
            print(f"{n:22s} 3ms {f3(c['degradation 3 ms'])}  0.3ms {f3(c['degradation 0.3 ms'])}  D {f3(c['D'])} {c['rule 1']:11s}", " ".join(f"{f}:{f3(v['D'])}{'!' if v['material'] else ''}" for f, v in c["families"].items()))
        for o in r["orders"]:
            if o["order changes"]:
                print("order changes:", o["comparison"], f3(o["3ms"]), "->", f3(o["0.3ms"]), "MATERIAL" if o["material"] else "tie")
        for k, v in r["labels"].items():
            if v["changed"]:
                print("label:", k, v["3ms"], "->", v["0.3ms"])
        print(json.dumps(r["verdict"], indent=1))
