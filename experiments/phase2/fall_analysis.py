"""Phase 2, Stage 2C: why walking fails under slow actuators (D012 condition 8). CPU, frozen policies.

Re-runs, with full traces, every episode of the transition cells (the cells that received 100 seeds by
the Stage 2B rule), plus the nominal cell of each policy. Episodes are deterministic, so the outcomes
equal the sweep's (checked).

Mechanism evidence examined (correlational, not causal):
  M1 command frequency content: power share of the command above fc and above 5 Hz; fallers vs survivors
     in the same cell; and, across policies, nominal high-frequency share vs the policy's f_c50.
  M2 tracking error |u - a| per joint group, fall-aligned (last 2 s) vs survivor windows.
  M3 saturation: command saturation vs realized-activation saturation, fall-aligned.
  M4 startup vs mid-walk: fall-time distribution; share of falls in the first 2 s.
Output: results/phase2/falls/fall_analysis.json, docs/phase2/figures/p2_falls_*.png
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments/phase2"))
import actuator as A  # noqa: E402
from sweep import POLICIES, hf_share  # noqa: E402

OUT = ROOT / "results/phase2/falls"
FIG = ROOT / "docs/phase2/figures"
DT = 0.015
W = int(2.0 / DT)      # 2 s fall-aligned window, in policy steps


def trace(job):
    import gymnasium as gym
    from gait_analysis import load_actor, quat_pitch_yaw
    name, fc, seed, warm = job
    act = load_actor(*POLICIES[name])
    env = gym.make("Humanoid-v5")
    filt = A.FilteredActuators(env, fc, log=True)
    filt.reset_state()
    obs, _ = env.reset(seed=seed)
    d = env.unwrapped.data
    if warm:  # warm-start diagnostic (D012 cond. 4): activation starts at the first command
        a0, _ = act(obs)
        filt.a = np.asarray(a0, np.float64).copy()
    Z, P, VX = [], [], []
    term = trunc = False
    while not (term or trunc):
        a_cmd, _ = act(obs)
        obs, r, term, trunc, info = env.step(a_cmd.astype(np.float32))
        Z.append(d.qpos[2]); P.append(quat_pitch_yaw(d.qpos[3:7])[0]); VX.append(info["x_velocity"])
    u, a, _ = filt.traces()
    env.close()
    T = len(Z)
    # per policy step: command (held) and mean applied activation over the 5 substeps
    U = u[::5][:T]
    Aa = a.reshape(T, 5, 17).mean(1)
    return {"policy": name, "fc": fc, "seed": seed, "warm": warm, "survived": bool(trunc and not term), "T": T,
            "U": U.astype(np.float16), "A": Aa.astype(np.float16), "z": np.array(Z, np.float32),
            "pitch": np.array(P, np.float32), "vx": np.array(VX, np.float32)}


def win_stats(r, sl):
    U, Aa = r["U"][sl].astype(np.float32), r["A"][sl].astype(np.float32)
    err = np.abs(U - Aa) / A.CTRL_MAX
    return {"err": {g: float(err[:, i].mean()) for g, i in A.GROUPS.items()},
            "err_all": float(err.mean()),
            "sat_cmd": float(np.mean(np.abs(U) > 0.95 * A.CTRL_MAX)),
            "sat_act": float(np.mean(np.abs(Aa) > 0.95 * A.CTRL_MAX)),
            "hf_fc": hf_share(U.astype(np.float64), r["fc"], DT) if math.isfinite(r["fc"]) else None,
            "hf_5": hf_share(U.astype(np.float64), 5.0, DT)}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [(c[0], float(c[1])) for c in json.loads((ROOT / "results/phase2/sweep/rule_cells.json").read_text())]
    summ = json.loads((ROOT / "results/phase2/sweep/summary.json").read_text())
    sweep = {}
    for f in ("sweep_50.json", "sweep_extra.json"):
        for e in json.loads((ROOT / "results/phase2/sweep" / f).read_text())["episodes"]:
            sweep[(e["policy"], float(e["fc"]), e["seed"])] = e["survived"]
    jobs = [(p, fc, s, False) for p, fc in cells if math.isfinite(fc) for s in range(3000, 3100)]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(trace, jobs, chunksize=8))
    mism = sum(r["survived"] != sweep[(r["policy"], r["fc"], r["seed"])] for r in R)
    res = {"n_episodes": len(R), "outcome_mismatch_vs_sweep": int(mism), "cells": {}}

    # ---- M4 startup vs mid-walk, all cells
    falls = [r for r in R if not r["survived"]]
    ft = np.array([r["T"] * DT for r in falls])
    res["M4_fall_times"] = {"n_falls": len(falls), "frac_before_2s": float(np.mean(ft < 2.0)),
                            "frac_2_to_5s": float(np.mean((ft >= 2) & (ft < 5))), "frac_after_5s": float(np.mean(ft >= 5)),
                            "median_s": float(np.median(ft))}
    # per policy, per fc
    for p, fc in cells:
        if not math.isfinite(fc):
            continue
        cr = [r for r in R if r["policy"] == p and r["fc"] == fc]
        fl, sv = [r for r in cr if not r["survived"]], [r for r in cr if r["survived"]]
        entry = {"n": len(cr), "n_falls": len(fl), "fall_times_s": [round(r["T"] * DT, 3) for r in fl]}
        if len(fl) >= 3 and len(sv) >= 3:
            # windows: last 2 s before the fall; survivors: the same absolute time span as the matched fall time
            fw, sw = [], []
            for r in fl:
                lo = max(0, r["T"] - W)
                fw.append(win_stats(r, slice(lo, r["T"])))
            rng = np.random.default_rng(0)
            for r in sv:
                t_end = int(rng.choice([f["T"] for f in fl]))
                lo = max(0, t_end - W)
                sw.append(win_stats(r, slice(lo, t_end)))
            # whole-episode-start window (first 2 s) for fallers that lived >= 2 s and survivors
            def mean(lst, k, g=None):
                v = [x[k][g] if g else x[k] for x in lst if (x[k] if not g else x[k][g]) is not None]
                return float(np.mean(v)) if v else None
            entry["fallers_last2s"] = {"err_all": mean(fw, "err_all"), "sat_cmd": mean(fw, "sat_cmd"), "sat_act": mean(fw, "sat_act"),
                                       "hf_fc": mean(fw, "hf_fc"), "hf_5": mean(fw, "hf_5"),
                                       "err_group": {g: mean(fw, "err", g) for g in A.GROUPS}}
            entry["survivors_matched"] = {"err_all": mean(sw, "err_all"), "sat_cmd": mean(sw, "sat_cmd"), "sat_act": mean(sw, "sat_act"),
                                          "hf_fc": mean(sw, "hf_fc"), "hf_5": mean(sw, "hf_5"),
                                          "err_group": {g: mean(sw, "err", g) for g in A.GROUPS}}
            # first-second command HF share as an early predictor (both groups have >= 1 s of data if T >= 67)
            e1 = [(hf_share(r["U"][:134].astype(np.float64), 5.0, DT), r["survived"]) for r in cr if r["T"] >= 134]
            entry["first2s_hf5"] = {"fallers": float(np.mean([h for h, s in e1 if not s and h is not None])) if any(not s for _, s in e1) else None,
                                    "survivors": float(np.mean([h for h, s in e1 if s and h is not None])) if any(s for _, s in e1) else None,
                                    "n": len(e1)}
        res["cells"][f"{p}|{fc:g}"] = entry

    # ---- M1 across policies: nominal HF share (fc = inf cell of the 50-seed sweep) vs f_c50
    nom = json.loads((ROOT / "results/phase2/sweep/sweep_50.json").read_text())["episodes"]
    across = []
    for p, d in summ["policies"].items():
        v = [e["cmd_hf_share_above_5hz"] for e in nom if e["policy"] == p and not math.isfinite(float(e["fc"])) and e["cmd_hf_share_above_5hz"] is not None]
        j = [e["cmd_jerk"] for e in nom if e["policy"] == p and not math.isfinite(float(e["fc"]))]
        across.append({"policy": p, "nominal_hf_share_above_5hz": float(np.mean(v)), "nominal_cmd_jerk": float(np.mean(j)),
                       "f_c50": d["f_c50"], "f_c50_boot95": d["f_c50_boot95"]})
    x = np.array([a["nominal_hf_share_above_5hz"] for a in across]); y = np.array([a["f_c50"] for a in across])
    rx, ry = x.argsort().argsort(), y.argsort().argsort()
    res["M1_across_policies"] = {"rows": across, "spearman_hf5_vs_fc50": float(np.corrcoef(rx, ry)[0, 1]),
                                 "n_policies": len(across),
                                 "note": "6 policies; a rank correlation over 6 points is weak evidence"}

    # ---- warm-start diagnostic only if startup falls dominate (D012 cond. 4): rule fixed here: > 50% of falls < 2 s
    if res["M4_fall_times"]["frac_before_2s"] > 0.5:
        wj = [(p, fc, s, True) for p, fc in cells if math.isfinite(fc) for s in range(3000, 3050)]
        with ProcessPoolExecutor(4) as ex:
            WR = list(ex.map(trace, wj, chunksize=8))
        res["warm_start"] = {f"{p}|{fc:g}": {"survival_cold": float(np.mean([sweep[(p, fc, s)] for s in range(3000, 3050)])),
                                             "survival_warm": float(np.mean([r["survived"] for r in WR if r["policy"] == p and r["fc"] == fc]))}
                             for p, fc in cells if math.isfinite(fc)}
    else:
        res["warm_start"] = "not run: startup falls (< 2 s) are not the majority"

    # ---- fall-aligned curves for figures (mean over falls of each group, by policy family)
    curves = {}
    for fam, ps in (("ours", ["ours_s0", "ours_s1", "ours_s2"]), ("sb3", ["sb3_s0", "sb3_s1"]), ("base", ["base_s0"])):
        fr = [r for r in falls if r["policy"] in ps and r["T"] >= W]
        if not fr:
            continue
        E = np.stack([np.abs(r["U"][-W:].astype(np.float32) - r["A"][-W:].astype(np.float32)) / A.CTRL_MAX for r in fr])
        SC = np.stack([np.abs(r["U"][-W:]) > 0.95 * A.CTRL_MAX for r in fr])
        SA = np.stack([np.abs(r["A"][-W:]) > 0.95 * A.CTRL_MAX for r in fr])
        Zz = np.stack([r["z"][-W:] for r in fr])
        curves[fam] = {"n": len(fr), "t": (np.arange(-W, 0) * DT).tolist(),
                       "err": {g: E[:, :, i].mean((0, 2)).tolist() for g, i in A.GROUPS.items()},
                       "sat_cmd": SC.mean((0, 2)).tolist(), "sat_act": SA.mean((0, 2)).tolist(), "z": Zz.mean(0).tolist()}
    res["fall_aligned"] = curves
    res["wall_s"] = round(time.time() - t0, 1)
    res = augment(res)
    (OUT / "fall_analysis.json").write_text(json.dumps(res, indent=1))
    figures(res)
    print(json.dumps({k: v for k, v in res.items() if k in ("n_episodes", "outcome_mismatch_vs_sweep", "M4_fall_times", "warm_start", "wall_s")}, indent=1))
    print(json.dumps(res["M1_across_policies"], indent=1))


def augment(res):
    """Across-policy rank correlations with f_c50 for nominal command saturation and nominal survival, and
    the survivors' matched-window saturation per family (reference lines in the figure)."""
    summ = json.loads((ROOT / "results/phase2/sweep/summary.json").read_text())
    rows = res["M1_across_policies"]["rows"]
    for r in rows:
        c = summ["policies"][r["policy"]]["cells"]["inf"]
        r["nominal_sat_cmd"], r["nominal_survival"] = c["sat_cmd"], c["survival"]

    def rho(k):
        x = np.array([r[k] for r in rows]); y = np.array([r["f_c50"] for r in rows])
        return float(np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1])
    res["M1_across_policies"]["spearman_sat_cmd_vs_fc50"] = rho("nominal_sat_cmd")
    res["M1_across_policies"]["spearman_nominal_survival_vs_fc50"] = rho("nominal_survival")
    fam_of = {"ours": "ours_", "sb3": "sb3_", "base": "base_"}
    ref = {}
    for fam, pre in fam_of.items():
        v = [e["survivors_matched"] for k, e in res["cells"].items() if k.startswith(pre) and "survivors_matched" in e]
        if v:
            ref[fam] = {"sat_cmd": float(np.mean([x["sat_cmd"] for x in v])), "sat_act": float(np.mean([x["sat_act"] for x in v]))}
    res["survivor_reference"] = ref
    return res


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    gcol = {"abdomen": "#7a5195", "hips": "#1f5fbf", "knees": "#2e9e6a", "arms": "#c9611f"}
    fams = list(res["fall_aligned"])
    fig, ax = plt.subplots(3, len(fams), figsize=(4.2 * len(fams), 7.6), sharex=True, squeeze=False)
    for j, fam in enumerate(fams):
        c = res["fall_aligned"][fam]
        t = c["t"]
        for g, v in c["err"].items():
            ax[0, j].plot(t, v, color=gcol[g], lw=1.3, label=g)
        ax[0, j].set_title(f"{fam}: {c['n']} falls, tracking error |u − a| / 0.4", fontsize=8.5)
        ax[1, j].plot(t, np.array(c["sat_cmd"]) * 100, color="#555", lw=1.3, label="command saturated")
        ax[1, j].plot(t, np.array(c["sat_act"]) * 100, color="#1f5fbf", lw=1.3, label="realized activation saturated")
        rf = res.get("survivor_reference", {}).get(fam)
        if rf:
            ax[1, j].axhline(rf["sat_cmd"] * 100, color="#555", lw=0.8, ls=":", label="survivors, command (same cells)")
            ax[1, j].axhline(rf["sat_act"] * 100, color="#1f5fbf", lw=0.8, ls=":", label="survivors, activation")
        ax[2, j].plot(t, c["z"], color="#222", lw=1.3)
        ax[2, j].axhline(1.0, color="#c33", lw=0.8, ls="--")
        ax[2, j].set_xlabel("time before termination (s)")
    ax[0, 0].legend(fontsize=7, frameon=False)
    ax[1, 0].legend(fontsize=7, frameon=False)
    ax[0, 0].set_ylabel("tracking error")
    ax[1, 0].set_ylabel("actuators at ±95% (%)")
    ax[2, 0].set_ylabel("torso height (m); fall = 1.0")
    fig.suptitle("Fall-aligned averages over the transition cells (Stage 2C)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "p2_falls_aligned.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ft = []
    for k, e in res["cells"].items():
        ft += e["fall_times_s"]
    ax[0].hist(ft, bins=np.arange(0, 15.5, 0.5), color="#1f5fbf")
    ax[0].axvline(2, color="#999", lw=0.8)
    ax[0].set_xlabel("fall time (s) — all falls in the transition cells")
    ax[0].set_ylabel("falls")
    rows = res["M1_across_policies"]["rows"]
    for r in rows:
        ax[1].plot(r["nominal_hf_share_above_5hz"] * 100, r["f_c50"], "o", color="#1f5fbf")
        ax[1].errorbar(r["nominal_hf_share_above_5hz"] * 100, r["f_c50"],
                       yerr=[[r["f_c50"] - r["f_c50_boot95"][0]], [r["f_c50_boot95"][1] - r["f_c50"]]], color="#1f5fbf", lw=0.8)
        ax[1].annotate(r["policy"], (r["nominal_hf_share_above_5hz"] * 100, r["f_c50"]), fontsize=7, xytext=(4, 2),
                       textcoords="offset points")
    ax[1].set_xlabel("command power above 5 Hz, nominal actuators (%)")
    ax[1].set_ylabel("f_c50 (Hz)")
    ax[1].set_title(f"Spearman ρ = {res['M1_across_policies']['spearman_hf5_vs_fc50']:.2f} (n = 6, weak evidence)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "p2_falls_times_hf.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        r = augment(json.loads((OUT / "fall_analysis.json").read_text()))
        (OUT / "fall_analysis.json").write_text(json.dumps(r, indent=1))
        figures(r)
        print({k: v for k, v in r["M1_across_policies"].items() if k.startswith("spearman")}, r["survivor_reference"])
    else:
        main()
