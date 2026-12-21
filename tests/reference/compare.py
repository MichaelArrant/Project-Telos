"""Step 3: compare our JAX SAC update with SB3's on the same case.

Two of our variants are compared with SB3:
  * ours.npz        SB3-compatible log-prob (log(1-a^2+1e-6)): must match SB3 to float32 precision.
  * ours_exact.npz  exact tanh correction: differs by design; the size of the difference is reported.

Pass criteria (SB3-compatible variant), all float32:
  * losses, temperature, critic targets and every gradient: max relative error < 2e-5
  * parameters after 3 Adam updates: >= 99.9% of elements within 1e-6 absolute, and none further than
    3 * lr (Adam's per-step bound). Adam divides by sqrt(v)+1e-8, so elements whose gradient is ~1e-8
    turn float32 rounding noise into steps of up to lr; that is expected, not an error.
Writes results/sac_validation/sb3_reference_comparison.json. Exit code 1 on failure.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RES = HERE.parents[1] / "results" / "sac_validation"
TOL_REL, TOL_ABS_PARAM, LR = 2e-5, 1e-6, 3e-4


def rel_err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12))


def group(k):
    parts = k.split(".")
    return ".".join(parts[:2]) if parts[0] in ("grad", "final") else "losses"


def compare(ours, sb3):
    res = {"groups": {}, "params": {}}
    for k in sorted(sb3.files):
        if k.startswith("final."):
            d = np.abs(ours[k].astype(np.float64) - sb3[k].astype(np.float64))
            p = res["params"].setdefault(group(k), {"n": 0, "n_close": 0, "max_abs": 0.0})
            p["n"] += d.size
            p["n_close"] += int((d <= TOL_ABS_PARAM).sum())
            p["max_abs"] = max(p["max_abs"], float(d.max()))
        else:
            g = res["groups"].setdefault(group(k), {"max_rel": 0.0, "worst": None})
            e = rel_err(ours[k], sb3[k])
            if e >= g["max_rel"]:
                g["max_rel"], g["worst"] = e, k
    for p in res["params"].values():
        p["frac_close"] = p["n_close"] / p["n"]
    return res


def main():
    sb3 = np.load(OUT / "sb3.npz")
    compat = compare(np.load(OUT / "ours.npz"), sb3)
    exact = compare(np.load(OUT / "ours_exact.npz"), sb3)
    ok_vals = all(g["max_rel"] < TOL_REL for g in compat["groups"].values())
    ok_params = all(p["frac_close"] >= 0.999 and p["max_abs"] <= 3 * LR for p in compat["params"].values())
    ok = ok_vals and ok_params
    print("SB3-compatible log-prob vs SB3")
    for g, v in compat["groups"].items():
        print(f"  {g:24s} max rel err {v['max_rel']:.2e}   (exact form: {exact['groups'][g]['max_rel']:.2e})")
    for g, v in compat["params"].items():
        print(f"  {g:24s} {v['frac_close']*100:7.3f}% within 1e-6, max abs {v['max_abs']:.1e}"
              f"   (exact form: {exact['params'][g]['frac_close']*100:.1f}%, max {exact['params'][g]['max_abs']:.1e})")
    print("PASS" if ok else "FAIL")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "sb3_reference_comparison.json").write_text(json.dumps(
        {"criteria": {"rel_values": TOL_REL, "abs_params": TOL_ABS_PARAM, "frac_params": 0.999, "max_param": 3 * LR},
         "pass": ok, "sb3_compatible": compat, "exact_logprob": exact}, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
