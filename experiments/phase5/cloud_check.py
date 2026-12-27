"""Does this machine reproduce the PC's saved E3 results? 4 conditions x the 100 E3 start states (already spent)."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cells
import model as M
import sweep

CASES = [("ideal_s0", "ours_s0", M.INF), ("wide_s0", "p3_wide_s0", 6.0), ("wide_s1", "p3_wide_s1", 10.0), ("ideal_s2", "ours_s2", 12.0)]

if __name__ == "__main__":
    e3 = json.loads((M.ROOT / "results/followup/e3/episodes.json").read_text())
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for new, old, fc in CASES:
            cond = M.Condition("ideal") if fc == M.INF else cells.slow(tuple(cells.GROUPS), fc)
            r = list(ex.map(sweep.episode, [(cond, new, s) for s in e3["seeds"]], chunksize=25))
            pc = {e["seed"]: e for e in e3["episodes"] if e["policy"] == old and float(e["fc"]) == fc}
            pc = [pc[s] for s in e3["seeds"]]
            f = lambda x: [round(100 * float(np.mean([e["survived"] for e in x]))), round(100 * float(np.mean([e["survived"] and e["speed"] >= 1 for e in x]))),
                           round(float(np.mean([e["speed"] for e in x if e["survived"]] or [np.nan])), 3)]
            rows.append({"policy": new, "bandwidth_hz": cells.w(fc), "pc [survival %, success %, speed]": f(pc), "cloud": f(r)})
            print(rows[-1], flush=True)
    (M.ROOT / "results/phase5/verification/cloud_vs_pc.json").write_text(json.dumps(rows, indent=1))
