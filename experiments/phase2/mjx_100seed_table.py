"""E034: the 100-seed CPU vs MJX survival table for the three cells that missed the +-5-point bar.
Combines seeds 3000-3049 and 3050-3099 (was first computed inline)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/phase2"
cpu = [e for f in ("sweep_50.json", "sweep_extra.json") for e in json.loads((R / "sweep" / f).read_text())["episodes"]]
for fc in (15, 10, 8):
    c = [e["survived"] for e in cpu if e["policy"] == "ours_s0" and float(e["fc"]) == fc]
    m = [e["survived"] for s in ("", "_extra")
         for e in json.loads((R / f"verification/mjx/ours_s0_fc_{fc}{s}.json").read_text())["episodes"]]
    print(f"{fc:>2} Hz: CPU {np.mean(c):.0%} (n={len(c)})  MJX {np.mean(m):.0%} (n={len(m)})")
