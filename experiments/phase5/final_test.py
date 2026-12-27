"""5C: the one-time test on set F (protocol section 5) and the hypothesis verdicts (section 6).

    python experiments/phase5/final_test.py select    # from 5A, writes results/phase5/5c/selected.json; commit it before the run
    python experiments/phase5/final_test.py run       # once; refuses if selected.json is not committed
    python experiments/phase5/final_test.py analyze
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cells
import model as M
import policies
import seeds
import sweep
from analyze import BARS, DIR, EV, FAM, Study, compare, ev, label, show, write

OUT, SEL = DIR["5c"], DIR["5c"] / "selected.json"
KNEES = [f"{g}_T100_w25" for g in M.GEOMETRIES]
COMBINED = [f"{k}_mixed" for k in KNEES]


def select():
    s = json.loads((DIR["5a"] / "summary.json").read_text())["results"]["selection for 5C"]
    OUT.mkdir(parents=True, exist_ok=True)
    SEL.write_text(json.dumps({"single_10hz": s["worst_single"]["10"], "single_6hz": s["worst_single"]["6"], "pair_10hz": s["worst_pair_10hz"],
                               "wide_own_worst_group": s["wide_own_worst_group"]}, indent=1))
    print(SEL.read_text())


def conditions():
    s = json.loads(SEL.read_text())
    allg = tuple(cells.GROUPS)
    out = [M.Condition("ideal"), cells.slow(allg, 10.), cells.slow(allg, 6.), cells.slow((s["single_10hz"],), 10.), cells.slow((s["single_6hz"],), 6.),
           cells.slow(tuple(s["pair_10hz"].split("+")), 10.)]
    out += [cells.knee(g, 1., 25.) for g in M.GEOMETRIES] + [cells.knee(g, 1., 25., cells.MIXED, "_mixed") for g in M.GEOMETRIES]
    assert len({c.name for c in out}) == 12
    own = {(int(i), float(fc)): cells.slow((g,), float(fc)) for fc, d in s["wide_own_worst_group"].items() for i, g in d.items()}
    return out, own


def run():
    git = lambda *a: subprocess.run(["git", "-C", str(M.ROOT), *a], capture_output=True, text=True).stdout
    assert git("ls-files", str(SEL)) and not git("status", "--porcelain", str(SEL), "experiments/phase5"), "commit the selection and the code first"
    conds, own = conditions()
    starts = seeds.final_set()
    sweep.run(conds, starts, OUT, 1e9)
    path = OUT / "wide_own_worst.json"
    if not path.exists():
        have = {c.name for c in conds}
        with ProcessPoolExecutor(4) as ex:
            res = {}
            for (i, fc), c in own.items():
                if c.name not in have:
                    t = time.time()
                    res[f"wide_s{i} {c.name}"] = sweep.run_cell(ex, c, [f"wide_s{i}"], starts)
                    print(i, c.name, round(time.time() - t), "s", flush=True)
        path.write_text(json.dumps({"start_states": starts, "episodes": res}))


def analyze():
    conds, own = conditions()
    st = Study("5c", conds)
    assert st.starts == seeds.final_set()
    extra = json.loads((OUT / "wide_own_worst.json").read_text())["episodes"]
    sel, res = json.loads(SEL.read_text()), {}

    def own_success(i, fc, bar):
        c = own[i, fc].name
        if c in st.raw:
            return float(st.success(c, "wide", bar)[i])
        m = extra[f"wide_s{i} {c}"]
        return float(100 * np.mean((np.array(m["survived"][0]) == 1) & (np.array(m["speed"][0]) >= bar)))

    for name, bar in BARS.items():
        r = res[f"bar {name} m/s"] = {}
        for fc in (10., 6.):
            single = np.array([own_success(i, fc, bar) for i in range(5)]); al = st.success(f"all@{fc:g}Hz", "wide", bar)
            d = al - single
            r[f"H2 at {fc:g} Hz{'' if fc == 10 else ' (secondary)'}"] = {
                "own worst group": [own[i, fc].name for i in range(5)], "alone": single.tolist(), "all joints": al.tolist(), "alone minus all": (-d).tolist(),
                "verdict": "supported" if (d >= 20).sum() >= 4 else "not supported" if (d <= -20).sum() >= 4 else "inconclusive"}
        rot = st.success(KNEES[0], "ideal", bar)
        lp, lw = (ev(rot - st.success(k, "ideal", bar), "ideal") for k in KNEES[1:])
        r["H3"] = {"rotary": rot.tolist(), "lost by peak-matched (evaluable)": lp.tolist(), "lost by walking-matched (evaluable)": lw.tolist(),
                   "verdict": "supported" if (lp >= 20).all() and (lw < 10).all() else "not supported" if (lp < 10).all() or (lw >= 20).all() else "inconclusive"}
        h4 = {k: compare(st.success(k, "wide", bar), st.success(k, "ideal", bar), [0, 2, 3, 4]) for k in COMBINED}
        v = [x["verdict"] for x in h4.values()]
        r["H4"] = {"systems": h4, "verdict": "supported" if v.count("supported") >= 2 else "not supported" if v.count("not supported") >= 2 else "inconclusive"}
        # retraining trigger (section 8): wide loses >= 20 points in >= 4 of 5 seeds
        base = st.success("ideal", "wide", bar)
        trig = {c: (base - st.success(c, "wide", bar)).tolist() for c in COMBINED + [cells.slow((sel["single_10hz"],), 10.).name, cells.slow((sel["single_6hz"],), 6.).name,
                                                                                  cells.slow(tuple(sel["pair_10hz"].split("+")), 10.).name]}
        trig.update({f"own worst group {fc:g} Hz": (base - np.array([own_success(i, fc, bar) for i in range(5)])).tolist() for fc in (10., 6.)})
        r["retraining trigger"] = {c: {"points lost by seed": d, "met": bool(sum(x >= 20 for x in d) >= 4)} for c, d in trig.items()}
        r["labels of combined systems"] = {k: {f: label(st.success("ideal", f, bar) - st.success(k, f, bar), f) for f in FAM} for k in COMBINED}
    show(write("5c", st, res)); print(json.dumps(res["bar 1.0 m/s"], indent=1))


if __name__ == "__main__":
    {"select": select, "run": run, "analyze": analyze}[sys.argv[1]]()
