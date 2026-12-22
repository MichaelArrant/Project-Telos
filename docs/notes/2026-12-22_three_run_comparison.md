# Comparison of the three scheduled runs (D008), 2026-12-22

The rules were set before each run (`experiments/d007_decide.py`; numbers in `results/stage2/d007_summary.json`). Survival and speed are means over the 1.5–3M step window on the MJX dev-seed evals. "Passes" counts how many of the last 10 checkpoints met 100% survival and ≥ 1 m/s on CPU MuJoCo, seeds 1000–1009. Saturation is measured at the final checkpoint on CPU, seeds 1000–1009.

| Run | Config | Seed | Survival 1.5–3M | Speed | Passes | Final sat. | GPU-h | Pre-set verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 256 envs | 0 / 1 / 2 | 66 / 76 / 76% | 0.80 / 0.89 / 0.97 | 2 / – / 4 | 34–47% | 1.6 | – |
| E019 | 256 + std cap | 0 / 1 | 80 / 87% | 1.30 / 0.83 | 3 / 6 | 46% (s0) | 1.6 | helps survival, not passes or speed |
| **E022** | 256 + std cap | 2 | 85% | 0.92 | 3/10 | 20% | 1.58 | **does NOT help** (passes 3 vs 4) |
| **E023** | 32 envs + std cap | 0 | 89% | 1.17 | 6/10 | 24% | 2.70 | **does NOT reach SB3 bar** (94%, 1.19) |
| **E025** | 256 + std cap + pre-tanh penalty 1e-3 | 0 | 89% | 1.06 | 6/10 | 20% | 1.67 | **HELPS** |
| SB3 | 1 env, CPU | 0 / 1 | 96 / 94% | 1.19 / 1.27 | 8, 9 /10 | 13 / 16% | 13.4 (CPU) | reference |

## What it says

1. **The std cap** helped survival on all three seeds (+14, +11 and +9 points). It never raised passes or speed reliably, so it is a partial fix.
2. **Fewer envs and the penalty each close about the same part of the remaining gap on seed 0.** Both reach 89% survival and 6/10 passes. The penalty does it at 256-env cost (1.67 h vs 2.70 h). It also halves saturation (46% → 20%) and keeps the pre-tanh means small (|mu| 1.28 vs 2.02).
3. **Saturation is partly a cause of falls, not only a consequence.** Lowering saturation by intervention (E025) cut falls on the same seed. This adds to E026, where saturation rose about 1 s before mid-walk falls. Evidence: one seed, so suggestive only.
4. **Nothing we tried changes gait quality.** E023 and E025 are as stiff and jittery as the rest, and as SB3: knee bend 3–6°, 86–92% of command energy above 5 Hz, ~30 contact toggles/s. That is a property of the Humanoid-v5 reward plus SAC, not of our implementation. Smoothness methods (CAPS and others) are flagged for Phase 2 review, not done.
5. **Still short of the Phase 1 bar as a config.** No JAX setup yet gives SB3-level reliability across seeds. Best candidate: 256 envs + cap + penalty. It is one seed; to confirm it needs 2 more seeds. **Not launched (Michael's hold).**

## Unsuccessful / negative results today
- E022: the rule says "does not help".
- E023: missed the bar narrowly.
- E027: first launch failed with a GPU OOM in new code; see EXPERIMENT_LOG.

## Parallelism (E027)
Seed 0, survival over 1.0–1.5M:
- 256 envs: 46%.
- 32 envs (E014): 71%.
- **32 envs updating in bursts of 256: 67%.**

The pre-set cutoff was ≥ 65%, so the **env count itself matters, not the burst size**. That makes "smaller bursts" an unlikely cheap fix. One seed, and a narrow margin. Next test per the rule: 256 envs with a 32-env-like update schedule. Not launched (hold).

## Where Phase 1 stands
- **Best candidate: 256 envs + std cap + pre-tanh penalty.** 1.7 h per run, 89% late survival, 6/10 passes, final checkpoint passes. Saturation is close to SB3. Unproven beyond seed 0.
- **Not yet at SB3 reliability:** 89% vs 94–96% late survival, and 6/10 vs 8–9/10 passes.
- **Options for the review with Michael:**
  - (1) confirm the best candidate on 2 more seeds (~3.4 GPU-h), then validate on the reserved seeds;
  - (2) also try FastSAC's other changes;
  - (3) accept SB3 or the current best with documented variance.
- All three need his go. Hold in force.
