# Overnight plan, 2026-12-22 (D005). Written before launch

**Mandate (Michael, ~11:51 PM):** "you figure out some kind of set of experiments to run overnight. Just try to be done by... 8 a.m." Plus: set up a watchdog. Earlier: fix and verify the setup first; no FastSAC engineering before his review of Stage 2.

**Guardrails**
- One change per run. Config-level setup checks only.
- One GPU job at a time.
- Stay well under the 25 GPU-h cap: about 9.4 h used plus ~1.6 h for E014 so far. Tonight adds at most ~6.5 h.
- No job starts unless it can finish by 07:00 CST. This leaves an hour for evals and the summary.

**Watchdog**
- `experiments/run_stage2_queue.sh` runs detached in WSL (setsid). A Windows keepalive holds WSL open.
- A heartbeat line is written every 5 min to `runs/logs/overnight_heartbeat.log`.
- Each job's exit code goes to `runs/logs/stage2_chain.log`. A failed job is logged and the queue moves on.
- CPU evals of each run's last 10 checkpoints run automatically after it.
- The coordinator checks in at 2, 4, 6 and 7:30 AM.

## Queue

Step 0. E014 finishes (32 envs, seed 0, 1.5M). `experiments/e014_decide.py` applies the D004 rule: survival averaged over 1.0–1.5M must beat every 256-env seed AND be at least SB3's lower seed.

**If HELPS:**
1. E018: 32 envs, seed 1, 1.5M (~100 min)
2. E018: 32 envs, seed 2, 1.5M (~100 min)
3. E017: our learner on 1 CPU env, seed 0, 1M (~135 min), if time allows
4. E019: log-std cap, seed 0 (~110 min), if time allows

**If NO:**
1. E017: our learner on 1 CPU env, seed 0, 1M (~135 min)
2. E019: 256 envs, `--log-std-max 0`, seed 0, 3M (~110 min)
3. E019: the same, seed 1 (~110 min)

## Why these, in this order

- **E018** gives the fix more seeds if 32 envs helps. This was Michael's card choice.
- **E017** is the cleanest code-vs-setup split. It is our exact JAX SAC update code, fed the way SB3 is fed: 1 CPU Gymnasium env, 1 update per transition, the same warm-up and the same evals.
- **E019** is the setup difference most directly flagged in the literature. FastSAC (arXiv:2512.01996 §2.1) says the e^2 std bound combined with a large initial α "sometimes causes instability due to excessive exploration". We use SB3's bound (log-std ≤ 2). E019 caps it at 0 (std ≤ 1, FastSAC's value) and changes nothing else. Seeds 0 and 1 are compared against the same seeds of the 256-env baseline.

## Decision rules, fixed now

- **E018:** 32 envs is confirmed as a fix if, across seeds 0–2, the mean survival over 1.0–1.5M beats the 256-env seeds' mean over the same window in at least 2 of 3 seed pairs.
- **E017:** our learner "matches SB3 in SB3's regime" if its mean in-training eval survival over 0.5–1.0M is ≥ 70% and its mean return over 0.5–1.0M is within 15% of the SB3 seeds' mean over the same window.
  - If so, the code is fine and the gap comes from the MJX/parallel setup.
  - If not, the learner is suspect.
  - SB3 reference values are computed in the morning from `runs/sac_nominal_s{0,1}_3m/evals.csv`.
- **E019:** the cap "helps" if, for both seeds, the mean eval survival over 1.5–3M beats the same seed's 256-env baseline over the same window, and the fraction of passing late checkpoints (CPU, last 10) is no lower.

One run per arm is a screen, not proof. Anything promising gets more seeds only with Michael's OK.
