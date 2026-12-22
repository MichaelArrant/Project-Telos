# Is the parallel degradation the env count itself, or how experience is collected and used? (D008 item 1)

## What changes when we go from 1 env (SB3) to 256 MJX envs at UTD 1

Per vector step, our loop (`src/telos_sac/train.py`) collects one transition from each of N envs, all with the same policy. It then does G = N gradient updates in a row.

| quantity | SB3, 1 env | ours, 32 envs (E014) | ours, 256 envs (baseline) |
|---|---|---|---|
| total updates per transition (UTD) | 1 | 1 | 1 |
| transitions collected per policy version | 1 | 32 | 256 |
| updates in one burst, with no new data in between | 1 | 32 | 256 |
| distinct episodes running at once (state diversity of fresh data) | 1 | 32 | 256 |
| age of the oldest buffer data, in gradient updates (1M buffer) | 1M | 1M | 1M |
| age of the oldest buffer data, in *policy versions* | 1M | ~31k | ~3.9k |

N moves several things at once:

- **(a) Burst size and staleness.** This is the update frequency relative to collection: how many updates run on a buffer that the newest policy has not yet added to.
- **(b) Data per policy version.** The first update after a burst trains on 256 transitions produced by a policy that is 256 updates old.
- **(c) State diversity of incoming data.** More parallel episodes means less correlated fresh data.
- **(d) Policy versions in the buffer.** A 1M buffer holds far fewer distinct policies at N = 256, so the data is more on-policy.

UTD is identical across all three, so "fewer updates" is not the difference. Total updates are equal at equal steps.

## What we already know

| run | env count | burst | survival over 1.0–1.5M |
|---|---|---|---|
| E017 (ours, 1 CPU env) | 1 | 1 | ~ SB3 (to 1M) |
| E014 (seed 0) | 32 | 32 | 71% |
| baseline, 3 seeds | 256 | 256 | 43–54% |
| SB3, 2 seeds | 1 | 1 | 83–88% |

Survival degrades smoothly as N grows, but (a)–(d) all grow with N. So these runs alone cannot say which one matters.

## What the literature says

- **Raffin, "Getting SAC to work on a massive parallel simulator"** (araffin.github.io/post/sac-massive-sim and /tune-sac-isaac-sim)
  - Tuned massively parallel SAC uses a replay ratio well below 1 (~0.03 at 1024 envs), policy delay 8 and γ ≈ 0.98.
  - Fewer, less frequent updates per transition helped. This points away from "more updates" being the fix, and toward the update schedule mattering.
- **Parallel Q-Learning** (Li et al., ICML 2023, arXiv:2307.12983)
  - Decouples data collection, critic and actor updates.
  - Reports that buffer turnover and update-to-data balance drive performance at scale.
  - Reports that SAC lagged DDPG with many envs.
- **FastSAC** (arXiv:2512.01996)
  - Large batches, critic LayerNorm, std cap and low initial temperature for thousands of envs.
  - These are architecture and hyperparameter changes. They are parked until the three queued runs are compared (Michael, 2026-12-22).

## E027: separate burst size from env count (queued, runs after E025)

**One change from E014.** Keep 32 envs, seed 0, 1.5M steps and SB3 defaults (no cap). Collect 8 vector steps (256 transitions) with a fixed policy, then do 256 updates (`--collect-per-update 8`, new code path; the default path is unchanged).

- That gives E014's env count and state diversity (c).
- It also gives the 256-env baseline's burst size, data per policy version and policy versions in the buffer: (a), (b) and (d).
- UTD stays at 1.

**Smoke test:** Pendulum, 8 envs, CPU. K = 1 and K = 4 both solve it (eval return −148 for both), with the same number of updates.

**Implementation note.** The new path is a separate jitted function, used only when K > 1. Runs with the default (K = 1) still trace the original code, so E023 and E025 are unaffected.

`chunk_vec_steps` is 248 instead of 250 because it must be a multiple of 8. Evals land on chunk boundaries, every 7,936 instead of 8,000 transitions, which is negligible.

### Pre-set decision rule (written before the run)

Metric: mean in-training eval survival over 1.0–1.5M, the same as the D004/E014 rule.

| E027 result | Reading |
|---|---|
| ≤ 59% (the midpoint between the 256-env mean of 47% and E014's 71%) | **Burst size / staleness explains most of the env-count effect.** Fix direction: change the update schedule (interleave or split updates, lower replay ratio as Raffin did), not the env count. |
| ≥ 65% | **Env count / state diversity is what matters, not the burst.** The 256-env runs suffer from (c) or something else tied to N. Next: test N = 256 with an update schedule that matches 32 envs. |
| in between | Inconclusive on one seed. Run seed 1 of both E014 and E027 before concluding. |

**Caveats:**
- E014 is itself one seed, and the 256-env seeds spread 43–54%. A single E027 seed can only show a large effect. A second seed pair is the planned follow-up if the result is borderline.
- This run separates (c) from (a), (b) and (d), but not (a), (b) and (d) from each other.

**Cost:** ~1.4 GPU-h (E014 took 1.38 h for the same steps). It runs after the three Michael-approved runs. Total queue ETA is about 3:15 PM CT.
