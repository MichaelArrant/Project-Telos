"""Build docs/phase1/raw_data/: spreadsheet-friendly summary tables of every Phase 1 run and evaluation,
computed straight from the raw files in runs/ and results/ (nothing is retyped by hand).

    .venv/Scripts/python.exe experiments/build_raw_data_index.py

Outputs (all CSV, open in Excel):
  runs_index.csv               one row per training run: experiment id, config, steps, wall time, raw-file paths
  late_window_survival.csv     per humanoid run: mean in-training eval survival/speed over 1.5-3M (or 0.5-1M for 1M runs)
  final_validation_e030.csv    E030: 100 reserved seeds, CPU and MJX
  heldout_e015_e021.csv        E015/E021: seeds 5000-5049, CPU and MJX
  bandwidth_e028.csv           E028: survival/speed per policy and cutoff frequency
  file_inventory.csv           every file under runs/ and results/ with size and whether it is in git
"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/phase1/raw_data"

RUNS = {  # run folder -> (experiment, short description)
    "sac_nominal_s0": ("E003", "SB3 SAC, CPU, seed 0, 1M steps"),
    "sac_nominal_s0_3m": ("E004", "SB3 SAC, CPU, seed 0, 3M steps (reference)"),
    "sac_nominal_s1_3m": ("E005", "SB3 SAC, CPU, seed 1, 3M steps (reference)"),
    "mjx_ppo_brax_50m_s0": ("E008", "Brax PPO on Brax humanoid (MJX), infrastructure test only"),
    "sac_jax_pendulum_s0": ("E010", "JAX SAC Pendulum sanity, seed 0"),
    "sac_jax_pendulum_s1": ("E010", "JAX SAC Pendulum sanity, seed 1"),
    "sac_jax_pendulum_s2": ("E010", "JAX SAC Pendulum sanity, seed 2"),
    "sac_jax_pendulum_s0_repeat": ("E010", "Pendulum same-seed repeat (GPU nondeterminism)"),
    "sac_jax_pendulum_s0_det_a": ("E010", "Pendulum with deterministic GPU ops, run A"),
    "sac_jax_pendulum_s0_det_b": ("E010", "Pendulum with deterministic GPU ops, run B"),
    "failed_oom_sac_jax_hum_base_s0": ("E012", "FAILED launch 1: GPU out of memory"),
    "failed_donate_sac_jax_hum_base_s0": ("E012", "FAILED launch 2: buffer donated twice"),
    "failed_oom2_sac_jax_hum_base_s0": ("E012", "FAILED launch 3: GPU out of memory (lax.cond copy)"),
    "sac_jax_hum_base_s0": ("E013", "JAX SAC, 256 MJX envs, SB3 settings, seed 0"),
    "sac_jax_hum_base_s1": ("E013", "JAX SAC, 256 MJX envs, SB3 settings, seed 1"),
    "sac_jax_hum_base_s2": ("E013", "JAX SAC, 256 MJX envs, SB3 settings, seed 2"),
    "sac_jax_hum_env32_s0": ("E014", "32 MJX envs, seed 0, 1.5M"),
    "sac_jax_cpu1env_s0": ("E017", "JAX SAC on 1 CPU env (SB3 data regime), seed 0, 1M"),
    "sac_jax_hum_lsmax0_s0": ("E019", "256 envs + std cap, seed 0"),
    "sac_jax_hum_lsmax0_s1": ("E019", "256 envs + std cap, seed 1"),
    "sac_jax_hum_lsmax0_s2": ("E022", "256 envs + std cap, seed 2"),
    "sac_jax_hum_env32_lsmax0_s0": ("E023", "32 envs + std cap, seed 0"),
    "sac_jax_hum_lsmax0_mreg_s0": ("E025", "FROZEN BASELINE: 256 envs + std cap + pre-tanh penalty, seed 0 (reference)"),
    "failed_oom_sac_jax_hum_env32_burst256_s0": ("E027", "FAILED first launch: GPU out of memory"),
    "sac_jax_hum_env32_burst256_s0": ("E027", "32 envs, updates in bursts of 256, seed 0, 1.5M"),
    "sac_jax_hum_pilot_p2_explore_s0": ("P2", "Pilot: E025 + target entropy 0 + initial alpha 1e-3, 1M"),
    "sac_jax_hum_pilot_p1_obsnorm_s0": ("P1", "Pilot: E025 + observation normalization, 1M"),
    "sac_jax_hum_lsmax0_mreg_s1": ("E029", "FROZEN BASELINE, seed 1"),
    "sac_jax_hum_lsmax0_mreg_s2": ("E029", "FROZEN BASELINE, seed 2"),
}


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    return set(out)


def wcsv(name, rows, header):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    git = tracked()

    # runs index
    idx = []
    for run, (exp, desc) in RUNS.items():
        d = ROOT / "runs" / run
        if not d.exists():
            idx.append([run, exp, desc, "MISSING"] + [""] * 9); continue
        cfg = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
        summ = json.load(open(d / "run_summary.json")) if (d / "run_summary.json").exists() else {}
        flat = {**cfg, **cfg.get("args", {}), **cfg.get("train", {}), **cfg.get("sac", {})} if isinstance(cfg, dict) else {}
        if run.startswith("sac_nominal"):
            flat.setdefault("num_envs", 1)
        ck = sorted((d / "checkpoints").glob("*")) if (d / "checkpoints").exists() else []
        wall = summ.get("wall_time_s") or summ.get("wall_s") or summ.get("total_wall_s")
        if wall is None and "wall_time_h" in summ:
            wall = summ["wall_time_h"] * 3600
        if wall is None and run == "sac_nominal_s0":
            wall = 3.53 * 3600  # E003: run predates run_summary.json; wall time from EXPERIMENT_LOG
        idx.append([run, exp, desc, flat.get("seed", ""), flat.get("num_envs", flat.get("n_envs", "")),
                    summ.get("env_steps", summ.get("steps", flat.get("total_steps", flat.get("steps", "")))),
                    f"{wall / 3600:.2f}" if isinstance(wall, (int, float)) else "",
                    flat.get("log_std_max", ""), flat.get("mean_reg", ""),
                    len(ck), "yes" if any(str(c.relative_to(ROOT)).replace("\\", "/") in git for c in ck) else "local only",
                    ";".join(sorted(p.name for p in d.iterdir() if p.is_file())),
                    f"runs/{run}/"])
    wcsv("runs_index.csv", idx, ["run", "experiment", "description", "seed", "num_envs", "env_steps", "wall_h",
                                 "log_std_max", "mean_reg", "n_checkpoints", "final_ckpt_in_git", "raw_files", "folder"])

    # late-window in-training survival
    late = []
    for run, (exp, desc) in RUNS.items():
        p = ROOT / "runs" / run / "evals.csv"
        if not p.exists() or not run.startswith(("sac_jax_hum", "sac_nominal", "sac_jax_cpu")):
            continue
        r = rows(p)
        if not r:
            continue
        stepk = "env_steps" if "env_steps" in r[0] else "step"
        spk = "speed_mean" if "speed_mean" in r[0] else "x_speed_mean"
        x = np.array([float(a[stepk]) for a in r]); s = np.array([float(a["survival_rate"]) for a in r])
        v = np.array([float(a[spk]) for a in r])
        lo, hi = (1.5e6, 3.1e6) if x.max() > 2e6 else (0.5e6, 1.1e6)
        m = (x >= lo) & (x <= hi)
        row = [run, exp, "MJX in-training" if run.startswith("sac_jax_hum") else "CPU", f"{lo / 1e6:.1f}-{min(hi, x.max()) / 1e6:.1f}M",
               int(m.sum()), f"{s[m].mean():.3f}", f"{v[m].mean():.3f}", f"{s[-1]:.2f}", f"{v[-1]:.3f}"]
        pc = ROOT / "runs" / run / "evals_cpu.csv"
        if pc.exists():
            rc = rows(pc); xc = np.array([float(a["env_steps"]) for a in rc])
            sc = np.array([float(a["survival_rate"]) for a in rc]); mc = xc >= lo
            row += [f"{sc[mc].mean():.3f}"]
        else:
            row += [""]
        late.append(row)
    wcsv("late_window_survival.csv", late, ["run", "experiment", "eval_simulator", "window", "n_evals",
                                            "mean_survival", "mean_speed_mps", "final_survival", "final_speed_mps",
                                            "mean_survival_cpu_watcher"])

    # E030 / E015 / E021
    def summ_rows(folder, pattern_map):
        out = []
        for label, (sim, f) in pattern_map.items():
            p = ROOT / folder / f
            if p.exists():
                s = json.load(open(p))["summary"]
                out.append([label, sim, s["n_episodes"], s["survival_rate"], round(s["mean_x_speed_mps"]["mean"], 3),
                            round(s["return"]["mean"], 1), f"{folder}/{f}"])
        return out
    hdr = ["policy", "simulator", "episodes", "survival", "speed_mps", "return_mean", "raw_file"]
    e030 = {}
    for s in (0, 1, 2):
        for sim in ("cpu", "mjx"):
            e030[f"ours_s{s} ({sim})"] = (sim, f"{sim}_jax_capreg_s{s}.json")
    for s in (0, 1):
        for sim in ("cpu", "mjx"):
            e030[f"sb3_s{s} ({sim})"] = (sim, f"{sim}_sb3_s{s}.json")
    wcsv("final_validation_e030.csv", summ_rows("results/stage2/validation", e030), hdr)
    ho = {}
    for sim in ("cpu", "mjx"):
        for s in (0, 1, 2):
            ho[f"jax_base_s{s} ({sim})"] = (sim, f"{sim}_sac_jax_hum_base_s{s}.json")
        for s in (0, 1):
            ho[f"sb3_s{s} ({sim})"] = (sim, f"{sim}_sac_nominal_s{s}_3m.json")
    wcsv("heldout_e015_e021.csv", summ_rows("results/stage2/heldout", ho), hdr)

    # E028
    d = json.load(open(ROOT / "results/stage2/bandwidth/e028_bandwidth.json"))
    bw = [[pol, fc, v["survival"], round(v["speed"], 3), round(v["sat"], 3), round(v["mean_len"], 1)]
          for pol, per in d["summary"].items() for fc, v in per.items()]
    wcsv("bandwidth_e028.csv", bw, ["policy", "cutoff_hz", "survival", "speed_mps", "saturation", "mean_episode_steps"])

    # file inventory
    inv = []
    for top in ("runs", "results", "data"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(ROOT)).replace("\\", "/")
                inv.append([rel, p.stat().st_size, "git" if rel in git else "local only"])
    wcsv("file_inventory.csv", inv, ["path", "bytes", "where"])
    loc = sum(b for _, b, w in inv if w == "local only"); g = sum(b for _, b, w in inv if w == "git")
    print(f"runs_index {len(idx)}, late {len(late)}, inventory {len(inv)} files: git {g / 1e6:.0f} MB, local only {loc / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
