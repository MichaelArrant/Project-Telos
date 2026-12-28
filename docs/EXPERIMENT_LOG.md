# Experiment log

Append-only, dated record of every Telos experiment: what was run, why, exact commands, versions, seeds, configs and results. Oldest first. Never edit a past entry; add a correction entry instead. Any failure or odd result gets a failure analysis (symptom, hypotheses, evidence, cause, fix).

**Roles.** Michael Arrant orchestrates the project and makes the decisions. Claude, an AI coding agent, wrote the code and kept this log while helping conduct the experiments, with Michael's explicit permission and under Michael's direction. Where an entry says "I" or "my", it is Claude writing in that assisting role.

Times are local (US Central, UTC-6). Commands run from the repo root with `.venv` (see `requirements-lock.txt`).

---

## 2026-12-20 — E001: fixed-seed evaluation script and sanity checks

**Why.** The outline's evaluation protocol requires fixed evaluation seeds, survival and forward progress, not just return. Phase 1 needs this before any baseline result means anything.

**What.** `experiments/evaluate.py` (commit `38a214b`). One deterministic episode per seed, seeds 1000–1009 (disjoint from training seeds). Per episode: return, length, survived (time limit reached without the unhealthy termination), fall time, x distance, mean x speed, and the four Humanoid-v5 reward components (`reward_survive`, `reward_forward`, `reward_ctrl`, `reward_contact`). Termination and truncation are recorded separately, as the outline asks.

**Environment.** Python 3.11.2, gymnasium 1.4.0, mujoco 4.2.0, stable-baselines3 2.9.2, torch 2.16.0+cu132, numpy 2.4.6, Windows 10. Humanoid-v5: dt 0.015 s (frame_skip 5), max 1000 steps.

**Commands.**
```
python experiments/evaluate.py --zero   --out results/sanity/eval_zero.json
python experiments/evaluate.py --random --out results/sanity/eval_random.json
python experiments/evaluate.py --model ../MuJoCo-Experiments/humanoid-v5-sac-expert.zip --out results/sanity/eval_pretrained_ref.json
python experiments/evaluate.py --model ../MuJoCo-Experiments/humanoid-v5-sac-expert.zip --out results/sanity/eval_pretrained_ref_repeat.json
```
(The pretrained checkpoint is read in place from the old folder; nothing there was modified.)

**Results** (10 seeds, deterministic):

| policy | survival | return mean ± std | length | x distance | speed |
|---|---|---|---|---|---|
| zero commands | 0% | 197.1 ± 3.0 | 40 | 0.00 m | 0.00 m/s |
| uniform random | 0% | 91.4 ± 11.6 | 20 | −0.05 m | −0.18 m/s |
| pretrained SAC reference (not a Telos baseline) | 100% | 8121.6 ± 44.4 | 1000 | 42.97 m | 2.86 m/s |

**Reproducibility check.** The pretrained reference was evaluated twice; all 10 per-episode records were identical (`a == b` → True). The script is deterministic for a fixed policy and seed list.

**Notes.** Zero commands survive longer than random ones (40 vs 20 steps), so random flailing speeds up the fall. Expected, not treated as an anomaly. The pretrained reference sets a rough upper target: a competent nominal policy should survive all 10 seeds and move forward at a sustained speed.

## 2026-12-20 — E002: training script smoke test

**Why.** Verify the training pipeline end to end (config capture, CSV logging, periodic fixed-seed eval, checkpoints) before spending hours of compute.

**What.** `experiments/train_sac.py` (commit `38a214b`). SB3 SAC, default hyperparameters except `learning_starts=10000` (rl-baselines3-zoo value for MuJoCo). Ideal actuation, only a `Monitor` wrapper. Every `--eval-every` steps it saves a checkpoint and runs `evaluate.py`'s fixed-seed evaluation, appending to `evals.csv`. Run folders are never overwritten.

**Command.** `python experiments/train_sac.py --run-name smoke_test --steps 3000 --learning-starts 1000 --eval-every 1500`

**Result.** Completed in ~26 s. All outputs present (`config.json`, `progress.csv`, `evals.csv`, `evals/step_*.json`, checkpoints, `final_model.zip`). Recorded hyperparameters: lr 3e-4, buffer 1e6, batch 256, tau 0.005, gamma 0.99, train_freq 1, gradient_steps 1, ent_coef auto (target entropy −17), net [256, 256], device cuda (RTX 2080 SUPER). Eval at 3k steps: 0% survival, return 316, as expected this early. Smoke-test output is gitignored (`runs/smoke*/`).

## 2026-12-20 — E003: nominal SAC baseline, seed 0 (started)

**Why.** Phase 1 / objective O1: a reproducible nominal SAC policy, frozen before any actuator model is added (Phase 2 not started).

**Command** (started 16:53, detached, PID 23216):
```
python -u experiments/train_sac.py --run-name sac_nominal_s0 --seed 0 --steps 1000000
```
Output in `runs/sac_nominal_s0/`; console log in `runs/logs/sac_nominal_s0.out.txt`. Config identical to E002 except `learning_starts=10000`, `eval_every=50000`, 1M steps. Code at commit `38a214b`.

**Expectation.** ~4 h based on the device benchmark (69 steps/s on GPU after learning starts). Acceptance criteria for "competent" are not yet set (Gate 1); proposed: 100% survival on the 10 eval seeds and mean forward speed of at least 1 m/s. To be confirmed by Michael.

**Results.** Pending.

## 2026-12-20 — Note: commit hashes changed by rebase

The push was rejected because GitHub had a newer commit (`c7500c6`, README title edit made on GitHub). The three local commits were rebased onto it with no conflicts (README was not touched locally). That rewrote their hashes: code commit `38a214b` cited in E001–E003 is now `75ba72c` with identical file contents. `runs/sac_nominal_s0/config.json` was written before the rebase and still records `38a214b`; read it as `75ba72c`. Throughput check at ~22.5k steps: ~80 env steps/s on GPU, in line with the benchmark.

## 2026-12-20 — E003 results: nominal SAC baseline, seed 0 (did not meet proposed bar)

**Run.** Finished at about 20:25, 1M steps in 3.53 h (~79 steps/s including evals). No errors (stderr empty). Outputs are committed in `runs/sac_nominal_s0/` (config, `progress.csv`, `evals.csv`, per-step eval JSON) and `runs/logs/`. Checkpoints and `final_model.zip` are local only (gitignored).

**Fixed-seed evaluation over training** (10 seeds, deterministic; full table in `runs/sac_nominal_s0/evals.csv`):

| step | survival | return | x distance | speed |
|---|---|---|---|---|
| 300k | 0% | 2018 | 2.4 m | 0.44 m/s |
| 600k | 100% | 5239 | 5.7 m | 0.38 m/s |
| 750k | 100% | 5427 | 8.5 m | 0.57 m/s |
| 900k | 100% | 5481 | 9.2 m | 0.61 m/s |
| 1M (final) | 90% | 5132 | 8.8 m | 0.63 m/s |
| pretrained reference | 100% | 8122 | 43.0 m | 2.86 m/s |

Survival was unstable between checkpoints (700k 40%, 800k 60%). At 1M, seed 1001 fell at step 341.

### Failure analysis

**Symptom.** The policy learned to stay upright but not to walk. Final speed was 0.63 m/s against the proposed bar of 1 m/s (and 2.86 m/s for the reference). One of the 10 eval seeds fell. Return plateaued around 5100–5500 after 600k steps.

**Evidence (reward components, eval mean per episode).**

| | survive | forward | ctrl | contact |
|---|---|---|---|---|
| 600k | 5000 | 478 | −126 | −113 |
| 900k | 5000 | 771 | −143 | −148 |
| 1M | 4670 | 735 | −132 | −141 |
| reference | 5000 | 3576 | −184 | −270 |

The healthy bonus (5 per step, 5000 per full episode) is about 90% of this policy's return. The whole gap to the reference is in `reward_forward` (735 vs 3576). Training-episode return from `progress.csv` matches the eval numbers (~5000–5200 at 1M, episode length ~950), so the eval isn't misreporting. The entropy coefficient settled at ~0.016 (no collapse to 0 and no blow-up).

**Hypotheses.**
1. *Budget too short (most likely).* Forward reward was still rising (196 at 300k, 478 at 600k, 771 at 900k). For Humanoid, SAC usually needs well over 1M steps to move from "stand and drift" to a fast gait; the original SAC paper trains Humanoid for ~10M steps. Our own benchmark data can't rule this in or out beyond 1M.
2. *Seed variance.* A single seed can settle in a slow-gait local optimum. The protocol needs ≥3 seeds anyway. Untested.
3. *Eval/pipeline bug.* Ruled out: the same eval script gives the pretrained policy 100% survival and 2.86 m/s, and training-episode stats agree with the eval numbers.
4. *Hyperparameters (SB3 defaults, 256x256).* Possible, but there's no evidence for it yet. Changing them before testing hypotheses 1–2 would confound the comparison.

**Cause.** Not established. The data fit a local optimum where the policy survives and drifts forward slowly (hypothesis 1 or 2). It isn't a code defect.

**Proposed next step (needs Michael's OK, long run).** Extend the budget: a fresh seed-0 run to 3M steps (~10.5 h at 79 steps/s) with the same config, reusing the 1M-step curve as a prefix check. Alternatives: (a) seeds 1 and 2 at 1M (~7 h) to test hypothesis 2; (b) accept a lower bar. I don't recommend (b), because the outline asks for a competent policy before Phase 2. Best interim checkpoint for now: 900k (100% survival, 0.61 m/s).

## 2026-12-20 — E004: nominal SAC seed 0, 3M steps (started)

**Why.** Tests E003 hypothesis 1 (budget too short). Michael approved the 3M-step run at 21:51 ("Send it") and asked for compute time to be logged for everything.

**Change before launch.** `train_sac.py` now writes `run_summary.json` (start/finish, wall time, eval+checkpoint time, training time, steps/s, device). Commit `05b9c93`. Training logic and hyperparameters are unchanged from E003. Checked with a 2k-step smoke run (`runs/smoke_test2`, gitignored), which wrote the summary correctly. Added `docs/COMPUTE_LOG.md`, an append-only compute ledger, backfilled for E001–E003.

**Command** (started 21:51:58, detached, PID 22604):
```
python -u experiments/train_sac.py --run-name sac_nominal_s0_3m --seed 0 --steps 3000000
```
Same seed and config as E003, so its first 1M steps should roughly track E003's curve. They won't match bit for bit, because GPU nondeterminism is not controlled. That is a check, not an assumption.

**Expectation.** ~10.5 h at ~79 steps/s, finishing around 08:30 on 12-21. Replay buffer (1M) is unchanged, so after 1M steps the oldest transitions get overwritten. Success = proposed bar (100% survival on eval seeds, ≥ 1 m/s), still not confirmed by Michael.

**Results.** Pending.

## 2026-12-20 — E005: nominal SAC seed 1, 3M steps, in parallel with E004 (started)

**Why.** Michael approved this at 22:25. If 3M steps fixes the gait, the protocol needs ≥3 seeds at that budget anyway. If it doesn't, seed 1 tests E003 hypothesis 2 (seed variance). Seed 2 is on hold until E004/E005 show the budget is right.

**Command** (started 22:25:34, detached, PID 15144; code commit `fdd22ab`, training code identical to `05b9c93`):
```
python -u experiments/train_sac.py --run-name sac_nominal_s1_3m --seed 1 --steps 3000000
```

**Parallel-run throughput check.** Stop rule set beforehand: stop seed 1 if seed 0 slows by more than ~20%.

| | seed 0 (E004) | seed 1 (E005) | GPU |
|---|---|---|---|
| E004 alone (677 s window before launch) | 79.3 steps/s | — | 39%, 660 MB |
| both running (~5 min window, ~9 min after launch) | 64.6 steps/s (−18.5%) | 67.6 steps/s | 53%, 863 MB |

Combined throughput: 132 steps/s, against 79 for one run (+67%). Within the stop rule, so both continue. Revised ETAs: E004 around 10:50 and E005 around 11:00 on 12-21 (was 08:30 for E004 alone).

**Side finding (E004 reproducibility).** E004's evals at 50k and 100k steps match E003's exactly (return 448.6 / 774.04, same std, length, distance). With the same seed and config, SB3 SAC on this GPU looks bit-for-bit reproducible, at least that far. This contradicts the E004 note that assumed GPU nondeterminism. I'll confirm with E004's 1M eval against E003's final eval (90%, 5131.56).

**Results.** Pending.

## 2026-12-20 — Decision D001: move training to GPU-batched simulation (MJX)

**Decision (Michael, 22:54):** "we will almost certainly exclusively use that", meaning MuJoCo MJX, which runs many humanoid copies in parallel on the GPU. Context: Michael wants many runs/environments in parallel. The SB3 setup runs one env per process at ~79 steps/s, with about 1 CPU core and ~40% of the GPU per run, so it tops out around 5–6 parallel runs on this PC.

**Implications.**
- This changes the outline's stated training stack (SB3 SAC on Windows). The outline and README need updating once MJX feasibility is measured.
- MJX/JAX GPU runs only on Linux, so it runs inside WSL2 (distro Ubuntu-22.04, Python 3.10.12; the 2080 SUPER is visible there, driver 616.56). The default `Ubuntu` distro has Python 3.14 but no `python3-venv`, and installing it needs sudo.
- E003–E005 (SB3) become the CPU reference for the nominal task. The Phase 1 baseline has to be re-established on the MJX stack and checked against the same model and evaluation protocol.

**Status.** JAX (CUDA 12) + mujoco + mujoco-mjx install in progress in WSL at `~/telos-mjx` (~5.5 GB downloaded at 22:53). Next: benchmark batched Humanoid physics throughput on the 2080 SUPER.

## 2026-12-20 — Note: published stock-SAC Humanoid numbers (context for E003)

The RL Baselines3 Zoo benchmark (`benchmark.md` in DLR-RM/rl-baselines3-zoo) reports stock SB3 SAC on Humanoid-v3 at **2M steps: mean return ~6232 (std ~280)**. A 2026 paper (ControlHarbor, arXiv 2611.16867) trained SAC for 1.8M steps and reports a single-seed return of 5579. Rough conversion: with ~5000 of the return coming from the healthy bonus and ~300 lost to penalties, 6232 implies a forward reward of ~1500, i.e. **~1.2 m/s**. Forward reward is 1.25 × x-velocity per step. Humanoid-v3 and v5 share the same reward structure. This is an estimate, not a v5 measurement.

**Implications.** E003's 900k checkpoint (return 5481, 0.61 m/s) is consistent with the published stock-SAC curve at that point; it is not abnormally bad. This strengthens E003 hypothesis 1 (budget too short). The proposed 1 m/s bar is about what stock SAC reaches at ~2M steps. The pretrained reference (8122, 2.86 m/s) is well beyond stock SAC at that budget and shouldn't be used as the bar for a stock baseline.

## 2026-12-20 — E006: MJX setup and batched-physics benchmark

**Setup.** WSL2 distro Ubuntu-22.04, venv `~/telos-mjx` (~5.9 GB with CUDA libs). Install took about 30 min, mostly downloading at ~1.7 MB/s.
- jax / jaxlib / jax-cuda12-plugin 0.6.2, mujoco 3.17.0, mujoco-mjx 3.17.0 (later also brax 0.14.1, flax 0.10.7, optax 0.2.9, pinned with a constraints file so the working JAX wasn't upgraded).
- `jax.default_backend()` = gpu, device cuda:0 (RTX 2080 SUPER).
- Note: Python 3.10 caps JAX at 0.6.x. The Windows side uses mujoco 4.2.0, so CPU-vs-MJX comparisons span two MuJoCo versions. Record this with any cross-simulator result.

**Benchmark.** `experiments/mjx/bench_mjx_physics.py`: loads Gymnasium's exact `humanoid.xml`, steps N copies with random constant controls (5 physics steps = 1 env step, 15 ms), and reports throughput and the number of copies whose state went non-finite. MJX can't use the model's PGS/RK4 settings, so the run uses Newton solver + Euler integrator. The two SB3 runs (E004/E005) were sharing the GPU throughout, so all numbers are slightly pessimistic.

### Failure analysis: NaNs in the first benchmark

**Symptom.** First sweep (Newton, iterations=1, ls_iterations=4): 5.6k–45k env steps/s, but `state_finite = false` at every batch size. With per-copy counting: 100/256 and 1420/4096 copies (~35–39%) non-finite after 100 env steps.

**Hypotheses.** (1) The perturbed free-joint quaternion isn't re-normalized (MJX doesn't normalize; CPU MuJoCo does). (2) The solver budget (1 Newton iteration) is too small for this model, which has all-pairs contacts (every geom contype/conaffinity 1, up to 138 contacts) and was tuned for PGS with 50 iterations. (3) An MJX bug.

**Evidence.**
- `experiments/mjx/diag_nan.py`, single copy, one control vector, 500 physics steps: no NaNs in CPU MuJoCo or MJX at iterations 1, 4 or 50. So the problem isn't universal. It depends on the control/initial state.
- Re-normalizing the quaternion (fix for hypothesis 1): still 100/256 and 1420/4096 non-finite. Hypothesis 1 rejected.
- Raising solver iterations to 4 (ls 8) or 10 (ls 20) with batch 256: 0/256 non-finite. Supports hypothesis 2.

**Cause.** Solver under-iteration: with 1 Newton iteration, the contact solve for this model's dense self-contacts diverges for a sizeable fraction of random control inputs. Hypothesis 3 not supported. Brax/Playground humanoids get away with 1 iteration because their models use reduced contact sets. Ours is the stock Gymnasium model.

**Fix.** Use iterations=4, ls_iterations=8 for the stock model. The quaternion re-normalization is kept because it's correct anyway. Cost: about 3x slower per step than the (invalid) 1-iteration numbers.

**Valid results** (iterations 4, ls 8, 100 env steps per copy; `results/mjx/bench_physics_iter4.json`):

| copies | env steps/s | physics steps/s | non-finite | compile |
|---|---|---|---|---|
| 256 | 5,422 | 27,112 | 0 | 33 s |
| 1,024 | 11,295 | 56,477 | 0 | 33 s |
| 4,096 | 15,950 | 79,751 | 0 | 35 s |
| 8,192 | 18,404 | 92,019 | 0 | 34 s |

For comparison: SB3 SAC trains at ~79 env steps/s (E003), and raw CPU stepping of Humanoid-v5 is ~2,900 env steps/s per core. GPU physics at 8,192 copies is ~6x one CPU core's raw stepping, but ~230x the current *training* throughput. Training-loop throughput on MJX is measured separately (E007). Open option: a reduced contact set (feet–floor only, like Brax) could allow 1 iteration and ~2–3x more throughput, but it changes the dynamics and would need its own validation.

**Compute.** Install ~30 min (network). Benchmarks + diagnostics ~10 min of GPU time.

## 2026-12-20 — E007: MJX + Brax PPO training smoke test

**Why.** Check the full GPU training loop end to end on this PC and measure training throughput, not just physics throughput. Not a baseline: different algorithm (PPO) and Brax's own humanoid model and reward, so the numbers aren't comparable to the SB3 runs.

**Script.** `experiments/mjx/train_brax_ppo_smoke.py`: Brax `humanoid` env with `backend="mjx"`, PPO with the Brax humanoid example hyperparameters (2048 envs, batch 1024, 32 minibatches, unroll 10, 8 updates/batch, discount 0.97, lr 3e-4, entropy 1e-3, reward scaling 0.1, observation normalization). Env dt 0.015 s. `XLA_PYTHON_CLIENT_MEM_FRACTION=.6` so the SB3 runs keep GPU memory. The SB3 runs E004/E005 were training on the same GPU throughout.

**Attempt 1 (`runs/smoke_mjx_ppo_tiny`, 1M steps, 3 evals, 550 s cap).** Only the step-0 eval (at 108 s) was logged before the cap. The tool call was interrupted by Michael midway; the process kept running and hit its cap. Why no training eval appeared within ~550 s while attempt 2 reached its first one at 226 s is **unexplained**. Candidates: a different `num_evals` changes the jitted training-epoch length and compile, or more GPU contention at the time. Not investigated further, because attempt 2 superseded it. Noted so it isn't forgotten if slow starts recur.

**Attempt 2 (`runs/smoke_mjx_ppo_5m`, 5M requested → 6.55M actual, Brax rounds up to whole epochs).** Completed, exit 0, wall 322.5 s (23:26–23:31).

| env steps | wall | eval return | episode length |
|---|---|---|---|
| 0 | 107 s | 85 | 17 |
| 1.31M | 226 s | 359 | 71 |
| 2.62M | 250 s | 484 | 93 |
| 3.93M | 273 s | 576 | 111 |
| 5.24M | 297 s | 692 | 129 |
| 6.55M | 321 s | 884 | 161 |

**Throughput.** Steady state ≈ 1.31M steps per ~23.7 s ≈ **55,000 env steps/s of PPO training**, about 700x SB3 SAC's 79 steps/s. Overall 15.5k steps/s including ~3.7 min of startup/JIT compile. The compile overhead is fixed per run, so it matters less for longer runs. Brax's humanoid trains faster than the stock-model physics benchmark (E006, 18k/s at 8192 copies) because Brax's model uses a reduced contact set and fewer solver iterations.

**Learning.** Return and episode length rising steadily. Not yet walking: at 6.55M steps episodes last 161 steps (falls within ~2.4 s). Brax humanoid PPO typically needs tens of millions of steps, which here means minutes, not hours. Note: Brax's `episode_x_velocity` metric is summed over the episode, not a speed. Per-step mean ≈ 71.7 / 161 ≈ 0.45 m/s.

**Odd result / caveat.** Brax prints a warning that its environments are no longer actively maintained, and points to MuJoCo Playground. For the real MJX baseline, use either our own MJX env wrapping the stock Humanoid-v5 model (comparable with the SB3 runs) or a Playground env. Don't build on Brax's `envs`.

**Compute.** 322.5 s (attempt 2) + ~9 min (attempt 1, capped).

## 2026-12-21 — E008: Brax PPO on MJX humanoid, 50M steps, seed 0

**Why.** Michael approved at 00:23 ("Try it"): see whether GPU-batched PPO actually learns to walk, and how long it takes. Same script and config as E007 (`experiments/mjx/train_brax_ppo_smoke.py`), Brax `humanoid` env (backend mjx), seed 0. Again not comparable with the SB3 runs (different algorithm, model and reward implementation). SB3 runs E004/E005 shared the GPU throughout.

**Command** (WSL, started 00:24, finished 00:38:57):
```
XLA_PYTHON_CLIENT_MEM_FRACTION=.6 ~/telos-mjx/bin/python experiments/mjx/train_brax_ppo_smoke.py --steps 50000000 --num-evals 11 --out runs/mjx_ppo_brax_50m_s0
```

**Results** (Brax eval: 128 deterministic episodes per eval; speed = episode forward-velocity sum ÷ length):

| env steps | wall | eval return | ± std | episode length | mean speed |
|---|---|---|---|---|---|
| 0 | 107 s | 85 | 16 | 17 | 0.10 m/s |
| 10.5M | 347 s | 1,856 | 917 | 320 | 0.70 m/s |
| 21.0M | 493 s | 4,641 | 2,100 | 625 | 2.00 m/s |
| 31.5M | 634 s | 5,832 | 2,601 | 680 | 2.93 m/s |
| 41.9M | 778 s | 8,333 | 2,448 | 865 | 3.78 m/s |
| 52.4M | 923 s | 9,714 | 2,166 | 930 | 4.43 m/s |

**Compute.** 924.4 s wall (15.4 min), 54,087 env steps/s overall (including ~1.8 min compile). Params saved to `runs/mjx_ppo_brax_50m_s0/params.pkl` (local; folder not committed). Numbers above copied from its `progress.json` / `run_summary.json`.

**Interpretation.**
- The GPU loop learns: in 15 minutes it goes from falling in 17 steps to mostly surviving (mean length 930/1000) and moving forward fast. SB3 SAC needs ~12 h for 3M steps.
- **Odd result, flagged, not yet explained:** the mean speed of 4.4 m/s is well above the pretrained SB3 reference (2.86 m/s), and the return std is large (~2,200), so some episodes still fall. Hypotheses: (1) Brax's humanoid model and contact set differ from Gymnasium's and allow faster, possibly unnatural gaits (lunging, diving); (2) the speed definition differs from ours (Brax uses center-of-mass velocity, our eval uses x_position of the root body); (3) a real fast running gait. Not checked: no video, and the policy isn't evaluated with our fixed-seed protocol. **Don't treat this as a walking baseline until it's rendered and evaluated on the stock Humanoid-v5 model.**
- Still true from E007: Brax's `envs` are unmaintained. The real MJX baseline should use the stock Humanoid-v5 model in MJX (or a Playground env) and our evaluation protocol.

**Side note (E004 reproducibility, confirmed further).** E004's evals at 550k/600k/650k match E003 exactly (4183.29 / 5239.27 / 5304.96). Same-seed SB3 SAC on this GPU is bit-for-bit reproducible at least to 650k. E004/E005 slowed while sharing the GPU with E006–E008 (E004 reached 650k at 9,723 s vs 8,207 s for E003).

## 2026-12-21 — E009: checking the E008 gait, MJX Humanoid-v5 environment, cross-simulator validation

**Why.** Michael (00:49) asked for ~2 more hours of progress without going too far and without overloading the PC. Plan steps 1–3: render the E008 policy, build our own MJX version of Humanoid-v5, port the fixed-seed evaluation to MJX. No training runs.

### E008 gait check (resolves the E008 "odd result")

`experiments/mjx/rollout_brax_policy.py` rolled out the E008 policy deterministically for 5 seeds (1000–1004) and measured speed independently of Brax's metric, from root-body x displacement:

| seed | length | fell | return | root distance | root speed | Brax COM speed | torso z range |
|---|---|---|---|---|---|---|---|
| 1000 | 1000 | no | 10750 | 69.96 m | 4.66 m/s | 4.66 | 1.12–1.39 |
| 1001 | 1000 | no | 10728 | 69.71 m | 4.65 m/s | 4.65 | 1.12–1.40 |
| 1002 | 1000 | no | 10627 | 68.42 m | 4.56 m/s | 4.57 | 1.13–1.39 |
| 1003 | 1000 | no | 10646 | 68.63 m | 4.58 m/s | 4.58 | 1.13–1.40 |
| 1004 | 1000 | no | 10694 | 69.26 m | 4.62 m/s | 4.62 | 1.13–1.41 |

Rendered with `experiments/render_trajectory.py` (new) to `results/videos/E008_brax_ppo_50m_seed1000.gif` (real time, every 3rd step). The frames show an upright torso with a fast, crouched, skipping/galloping run, one leg leading and arms raised.
- Hypothesis 2 (metric mismatch) **rejected**: root and COM speed agree.
- Diving/lunging **rejected**: torso height stays 1.12–1.41 m.
- Most consistent with **hypothesis 3 plus 1**: a real fast skipping gait on Brax's model. Note: Brax's healthy check only has a lower bound (z < 1.0), unlike Gymnasium's (1.0, 2.0). The larger Brax eval std in E008 comes from Brax's random resets; these 5 seeds didn't fall.
- Rendering bug fixed: planes are drawn at their finite XML size, so the runner appeared to leave the floor. The render script now enlarges plane geoms visually only.

### MJX Humanoid-v5 environment

`experiments/mjx/telos_humanoid_mjx.py` → `TelosHumanoidV5`, a Brax-compatible env (`brax.envs.base.Env`) built directly on MJX. It uses Gymnasium's own `humanoid.xml` and re-implements Humanoid-v5 exactly: 348-dim observation (qpos[2:], qvel, cinert[1:], cvel[1:], qfrc_actuator[6:], cfrc_ext[1:] via `mjx.rne_postconstraint`), reward (1.25·COM x-velocity + 5·healthy − 0.1·Σctrl² − min(5e-7·Σcfrc_ext², 10)), termination on torso z ∉ (1, 2), ±0.01 reset noise, frame_skip 5. Unavoidable differences: Newton solver (iterations 4, ls 8) instead of PGS-50; RK4 kept as in the XML; reset quaternion re-normalized. Not yet added: action scaling for PPO (Brax PPO outputs [−1, 1]; the env expects ±0.4), needed before training.

Installed in WSL venv for validation: gymnasium 1.4.0, imageio (pinned to keep jax 0.6.2 / mujoco 3.17.0).

### Validation 1: step-by-step against Gymnasium (same MuJoCo 3.17.0, same solver options)

`experiments/mjx/validate_mjx_env.py`: the MJX reset state is copied into Gymnasium's Humanoid-v5 (its model switched to the same Newton/RK4 options), then both get identical random actions. Output: `results/mjx/validate_env_rk4.json`.
- Observation at reset: max abs diff 1.1e-6.
- Every step until termination at step 21 (both terminated on the same step): reward identical to 5 decimals; qpos max diff ≤ 1.9e-6; all observation blocks relative diff ≤ 4e-6; every reward component diff ≤ 1.5e-6.
- Conclusion: observation, reward and termination match Gymnasium to float32 precision. Limitation: random actions fall in 21 steps, so the contact-heavy regime is only covered by Validation 2.

### Validation 2: fixed-seed evaluation on MJX vs CPU (the cross-simulator test)

`experiments/mjx/evaluate_mjx.py`: same protocol as `experiments/evaluate.py`. The 10 start states are taken from Gymnasium `reset(seed)` for 1000–1009 and copied into MJX, so both simulators start identically. Deterministic, 1000-step limit, 10 episodes in parallel on the GPU. The pretrained SB3 SAC actor was exported to numpy (`runs/reference/sac_expert_actor.npz`, local only) and re-implemented in JAX as 0.4·tanh(μ). Max action diff vs SB3 `predict` on a test input: 8.9e-8.

| policy | simulator | survival | return | length | distance | speed | forward / ctrl / contact |
|---|---|---|---|---|---|---|---|
| zero | CPU (E001) | 0% | 197.1 ± 3.0 | 40 | 0.00 m | 0.00 m/s | — |
| zero | MJX | 0% | 197.1 ± 3.0 | 40 | 0.00 m | 0.00 m/s | — |
| pretrained SAC | CPU (E001) | 100% | 8121.6 ± 44.4 | 1000 | 42.97 m | 2.86 m/s | 3576 / −184 / −270 |
| pretrained SAC | MJX | 100% | 8135.7 ± 48.5 | 1000 | 43.17 m | 2.88 m/s | 3592 / −184 / −273 |

**Result.** A policy trained on CPU MuJoCo (PGS, mujoco 4.2.0 at its training time) transfers to our MJX env (Newton, mujoco 3.17.0) with no measurable loss: all differences are under 0.5% and within the seed-to-seed spread. The MJX env is a faithful stand-in for Humanoid-v5, which is what lets GPU-trained and CPU-trained policies be compared on one protocol.

### Odd result: evaluation is slow (compile-dominated)

**Symptom.** The zero-policy eval took 440 s for 40 steps; the pretrained eval took 548 s for 1000 steps.
**Evidence/cause (likely, not fully measured).** Almost all of it is one-time JAX compilation. The step graph is RK4 (4 full forward passes) × 5 substeps × Newton solve × `rne_postconstraint`, plus a separately compiled start-state function. The difference between the two runs (~110 s for 960 more steps × 10 envs) puts actual stepping at roughly 0.1 s per batched step.
**Not yet fixed.** Options: enable JAX's persistent compilation cache so compile happens once per code version; or compile the eval loop as a single `lax.scan`/`while_loop`. Needed before evaluating many checkpoints.

**Compute.** Rollouts + render ~5 min; validation ~3 min; MJX evals ~17 min (mostly compile). All in WSL on the shared GPU, SB3 runs still going.

## 2026-12-21 — D002: SAC is the primary algorithm (Michael's decision)

**Decision (Michael, 15:06 UTC).** SAC remains the primary method. PPO is allowed only as a secondary comparison that does not substantially expand scope. The research question is unchanged. Reason given: a learning objective of Telos is a deep understanding of SAC (his previous project, MetaDrive, was PPO-focused). Going forward, the work should explain *why* the algorithms behave as they do, not just raise budgets: network architecture, reward components and exploitation, hyperparameter sensitivity, entropy temperature and exploration, sample vs wall-clock efficiency, critic convergence and stability, and why gaits emerge or fail. Significant methodological decisions go to Michael with the engineering rationale.

**Correction to the record.** E007/E008 used PPO because it is Brax's standard massively-parallel trainer and the quickest way to test MJX. That was my choice, made as an infrastructure smoke test, not a methodological decision. D001 (move training to MJX) still stands; the algorithm on MJX is now SAC.

**Reference to study.** Seo, Sferrazza et al., "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes", arXiv:2512.01996 (FastSAC). Stated changes vs standard SAC: average (not min) of the two target Qs; C51 distributional critic; LayerNorm; observation normalization; max pre-tanh std 1.0; initial α 0.001 with auto-tuning; target entropy 0 (locomotion); Adam lr 3e-4, weight decay 0.001, β2 0.95; γ 0.97; batch up to 8k; many parallel envs and several updates per sim step. The paper has no full hyperparameter table and gives ablation results only as figures. Code: github.com/amazon-far/holosoma.

## 2026-12-21 — E010: Telos SAC in JAX, Stage 0–1 (implementation and verification, no long training)

**Context.** Michael approved (15:23 UTC) our own JAX SAC on the validated MJX Humanoid-v5, built up incrementally. Plan: `docs/plans/2026-12-21_jax_sac_plan.md`. This entry covers Stages 0–1 only. No humanoid training was run.

**Code.** `src/telos_sac/`:
- `nets.py`: plain-JAX MLPs, PyTorch-default init, SB3 actor layout, log-std clipped to [-20, 2].
- `distributions.py`: tanh-Gaussian with reparameterisation and the log-det correction.
- `replay.py`: GPU ring buffer that stores terminated and truncated separately.
- `sac.py`: losses and one update in SB3's exact order.
- `envs.py`: Pendulum in JAX; Humanoid adapter with ±0.4 action scaling; vectorised time limit plus an auto-reset that keeps the true next observation.
- `train.py`: jitted lax.scan chunks, CSV logging of α, entropy, losses, Q stats and grad norms, deterministic eval.

**Design decision (documented, not yet reviewed by Michael): truncation handling.** Brax's AutoResetWrapper overwrites a finished episode's observation with the reset observation, and Brax SAC therefore drops time-limit transitions from the critic loss. Our wrapper stores the real next observation, so time-limit transitions bootstrap correctly (as SB3 does with `handle_timeout_termination`).

### Verification 1: 19 unit tests (`tests/test_sac_math.py`, float64, CPU), all pass

They cover:
- The stable tanh correction equals log(1 − tanh²u) to 1e-9 and stays finite at |u| = 30.
- The squashed density integrates to 1 within 1e-6 for 4 (mean, log-std) pairs.
- Log-prob matches the scipy change-of-variables formula to 1e-8.
- Reparameterisation gradients match central finite differences.
- A hand-worked Bellman target for 3 transitions is exact to 1e-10: a normal one, a terminated one (no bootstrap) and a truncated one (bootstraps).
- The "mean" target hook.
- The temperature gradient equals the analytic −(log π + H̄), and α rises when entropy < target and falls when above.
- Polyak after 200 steps matches the closed form to 1e-12.
- Replay wrap-around and flags; sampling never touches empty slots and is uniform (χ² p > 0.01).
- Time-limit truncation stores the true next observation while the carried state is reset.
- A whole update is deterministic.

### Verification 2: line-by-line against SB3's own SAC update (`tests/reference/`)

**Method.**
- One case at Humanoid size: obs 348, act 17, 256×256 networks, batch 256, 3 consecutive updates.
- The same initial weights, batches and reparameterisation noise are loaded into a real SB3 `SAC` model.
- SB3 runs `SAC.train()`'s steps with its own networks, distribution class, optimizers and `polyak_update`. The only change is that the noise is fixed instead of drawn.
- Losses, α, critic targets, all first-update gradients and all parameters after 3 updates are compared. Output: `results/sac_validation/sb3_reference_comparison.json`.

**First result: FAIL.** Critic targets differed by 6.9e-5 relative and actor gradients by 2.6e-4. 30% of actor parameters after 3 Adam steps differed by more than 1e-6 (max 1.0e-3).

**Failure analysis.**
- *Hypothesis 1: a bug in our actor loss or log-prob.* Tested by switching only the tanh correction to SB3's formula. Actor gradients then match to 5.0e-6, the actor loss matches exactly and the critic target to 1.5e-5.
- *Cause: a real difference in the objective, not a bug.* SB3 computes the correction as log(1 − a² + 1e-6). We use the exact form. They agree for unsaturated actions, but SB3's epsilon bounds the correction at log(1e-6) = −13.8 per dimension. A saturated action (|a| → 1) therefore gets a bounded log-prob in SB3, while the exact form keeps growing (≈ 2|u|). So SB3 penalises action saturation less through the entropy term.
- *Remaining parameter differences* (1 element in 65k, max 1.1e-5) come from Adam: it divides by √v + 1e-8, so elements whose gradient is ~1e-8 turn float32 rounding into steps of up to lr. This is expected.

**Fix and decision.**
- `SACConfig.logp_sb3_eps` added. The default is 1e-6 (SB3's form) so that the vanilla baseline is equation-for-equation SB3, which removes one confound from the GPU-vs-SB3 comparison. The exact form (0) is kept as a candidate ablation, since the humanoid saturates actions often (±0.4 limits). **Flagged for Michael.**
- New pass criteria: values and gradients < 2e-5 relative; ≥ 99.9% of parameters within 1e-6 after 3 updates; none further than 3·lr.

**Result: PASS.**
- Gradients 5.0e-6, 2.1e-6, 0 and 1.5e-5 for actor, critic, α and target.
- Losses 8.5e-6.
- Actor parameters 99.999% within 1e-6.
- Critic, target and log α parameters 100%.

### Verification 3: whole agent on Pendulum (JAX copy of Gymnasium Pendulum-v1)

SB3-default settings: 1 env, learning_starts 100, 20k steps, eval every 2k steps on 10 fixed starts.

| seed | first eval > −250 | final eval return | wall time |
|---|---|---|---|
| 0 | 4k steps | −148.7 | 37.8 s |
| 1 | 4k | −148.3 | 36.6 s |
| 2 | 4k | −156.0 | 37.0 s |

Pass criterion (> −250 within 20k steps on 3/3 seeds) met. −150 is the usual solved level for SAC on Pendulum. α falls from 1 to about 0.04–0.06 as expected for a 1-D action (target entropy −1). Throughput is about 700–850 updates/s at batch 256 with the GPU shared with the two SB3 runs. Results: `results/sac_validation/pendulum_sanity.json`.

### Odd result: same seed is not reproducible on GPU

**Symptom.** Re-running seed 0 gives an eval return of −1061.1 instead of −1059.0 at 2k steps, and the runs drift further apart afterwards (`runs/sac_jax_pendulum_s0_repeat`).

**Hypothesis.** Non-deterministic XLA GPU reductions (atomics), not RNG, because all randomness is explicit `jax.random`.

**Test.** Two runs with `XLA_FLAGS=--xla_gpu_deterministic_ops=true` give identical eval CSVs (`_det_a`, `_det_b`) at the same speed (34.6 s vs 37.8 s).

**Fix.** `train.py` now sets that flag by default and records it in `config.json`. Note that the flag also changed the trajectory relative to the non-deterministic runs (final −144.3), which is expected.

**Compute.** Unit tests ~25 s ×3 (CPU). SB3 reference ~2 min. Pendulum runs 7 × ~37 s on GPU. Total ~10 min.

## 2026-12-21 — D003: Stage 2 approved; Phase 1 acceptance criteria confirmed; held-out seeds

**Michael (15:30 UTC):**
- Stages 0, 1 and 2 are approved. The 25 GPU-hour cap is approved provisionally. **Stage 3 (the ablation campaign) needs a separate approval after Michael reviews the Stage 2 results.** Stage 3 should prioritise the FastSAC changes that the baseline results most strongly justify, not all of them.

**Phase 1 acceptance criteria (confirmed):**
1. 100% episode survival across the 10 fixed evaluation seeds.
2. Mean forward velocity ≥ 1 m/s.
3. Forward locomotion demonstrated by recorded video.
4. Reproducible across independent training seeds.
5. Comparable evaluation results on both simulation backends (MJX and CPU MuJoCo/Gymnasium).

**Guidance.** The 3x speed-up is a performance target, not proof of correctness. Differences from SB3 are to be investigated; matching returns alone do not validate the implementation.

**Held-out evaluation seeds (defined now, before any humanoid SAC training):**
- *Development seeds:* Gymnasium reset seeds 1000–1009. Used during training, for checkpoint selection and for all comparisons so far.
- *Held-out validation seeds:* Gymnasium reset seeds **5000–5049** (50 episodes). Used **only** for the final validation of a candidate configuration, never for selecting checkpoints, hyperparameters or ablations. Every use is logged.
- In-training MJX evaluation uses its own fixed JAX start keys and is for monitoring only.

## 2026-12-21 — E011: first humanoid smoke test of Telos SAC fails (NaN); GPU determinism flag breaks MJX; throughput

**Setup.** `runs/smoke_hum` (gitignored smoke run): 16 envs, UTD 1, learning_starts 4000, 16k steps. Run with `--xla_gpu_deterministic_ops=true`, which was then the default from E010. The two SB3 runs E004/E005 shared the GPU.

**Symptom.**
- Every training "episode" ended after 1 step (4000 episodes per 4000 steps).
- The evaluation returned NaN, length 1, 0% survival.
- About 113 env steps/s.

**Hypotheses.**
1. The determinism flag changes the numerics of MJX GPU kernels.
2. A bug in the new vectorised wrapper or reset.
3. Policy actions are NaN.

(3) is ruled out: it also happened during the random-action warm-up.

**Test** (`experiments/mjx/diag_det_flag_nan.py`, output `results/sac_validation/diag_det_flag_nan.txt`). The same script ran twice: 4 envs, zero actions, 3 wrapped steps plus one raw `env.step`.
- Without the flag: finite observations, reward ≈ 5.0, not terminated.
- With the flag: reward NaN, terminated, NaN torso height, even for the raw single-env step with no wrapper.

So (2) is ruled out and (1) is the cause. Our code did not cause the NaN. The deterministic-ops mode of this XLA/MJX version (jax 0.6.2, mujoco-mjx 3.17.0) breaks MJX physics. We did not look further into which op.

**Fix and decision.** Determinism is now opt-in (`--deterministic-gpu`), on for small tests and off for MJX. **Consequence:** MJX humanoid runs are reproducible statistically (across independent seeds, Michael's criterion 4), not bitwise. Same-seed reruns will differ slightly, as in E010.

**Throughput finding** (`experiments/mjx/bench_sac_env.py`, `results/sac_validation/bench_sac_env_contended.txt`, GPU shared with 2 SB3 runs):

| envs | env step (5 RK4 substeps + obs) | reset | step + reset (wrapper) |
|---|---|---|---|
| 16 | 89 ms (180 steps/s) | 5.5 ms | 92 ms (174/s) |
| 128 | ~120 ms (1,071/s) | 7.1 ms | 120 ms |
| 512 | 171 ms (2,995/s) | 11.7 ms | 177 ms (2,901/s) |

- An MJX step is latency-bound: about 90 ms regardless of batch size up to about 128 envs.
- Resetting every env on every step costs only 3–6%, so it was left as is.
- Compile time is about 110 s for a step, 40 s for a reset and about 150 s for the wrapped step.
- These numbers are ~2–3x slower than the E006 benchmark. Contention with the SB3 runs is the likely reason; this will be re-measured once they finish.

**Consequence for Stage 2.**
- With 16 envs (the plan's pilot setting), the env alone limits training to under 200 steps/s, which is no better than SB3.
- At UTD 1 the learner is limited to ~700–800 updates/s (E010). Throughput is therefore best with ~128–512 envs, where env time per transition is small, at an estimated ~450–650 env steps/s.
- Using more envs collects more transitions per policy version (more "policy lag" than SB3's 1 env). That is a methodological difference to keep in mind when comparing with SB3.
- The env count will be set after an uncontended re-measurement.

## 2026-12-21 — E004 / E005 results: SB3 SAC 3M steps, seeds 0 and 1 (CPU MuJoCo, stock hyperparameters)

**Finished.** Seed 0 at 11:16, seed 1 at 11:49 local (CST). Both took 13.4 h wall time (62.2 env steps/s overall), running in parallel on the shared GPU for the networks. Eval plus checkpoints took 0.27 h of that.

**Final checkpoint (3M), 10 dev seeds 1000–1009, deterministic:**

| seed | survival | return | speed | distance |
|---|---|---|---|---|
| 0 | 100% | 6,081 ± 28 | 1.16 m/s | 17.3 m |
| 1 | 100% | 6,442 ± 32 | 1.46 m/s | 21.9 m |

- **Phase 1 criteria 1 (survival) and 2 (≥ 1 m/s) are met by both seeds at 3M.** Criteria 3–5 (video, held-out seeds, the other simulator) have not been checked yet.
- **First checkpoint meeting criteria 1 and 2:** 1.65M for both seeds.
- **Checkpoint-to-checkpoint variability (odd result).** Over the last 10 evaluations (2.55–3M):
  - Seed 0: 8 of 10 pass; speed ranges 0.69–1.67 m/s; survival drops as low as 50%.
  - Seed 1: 9 of 10 pass; speed 1.36–1.71 m/s; survival as low as 70%.
  - So the policy keeps changing noticeably between 50k-step checkpoints, and a single checkpoint is a noisy pick. Likely causes: the constant learning rate of 3e-4 with no averaging, and the critic still adapting (critic loss is still about 8–10). Not investigated further. It is relevant to how the JAX baseline is judged: report the final checkpoint and the last-10 distribution, not the best checkpoint.
- **Same-seed reproducibility confirmed.** All 20 evaluations of E003 (1M run) are identical to E004's first 1M steps, bit for bit.

**Temperature, entropy and critic** (from SB3's `progress.csv`; entropy recovered from the logged temperature loss as H = L_α/log α + H̄):
- α falls from 1.0 to ≈ 0.02 within 50k steps, then drifts down to ≈ 0.010–0.017 by 1.5–3M.
- The policy entropy stays near the target of −17 throughout (−14.5 to −20). Exploration is therefore held at the target by α, and α itself becomes small.
- Actor loss ≈ −Q falls from −150 to −590 by 2.5M. With γ = 0.99, staying alive alone is worth ≈ 5/(1−0.99) = 500, while forward motion at 1.5 m/s adds ≈ 1.9/step ≈ 190 at most. **Most of the value the critic learns is the survival bonus.** This is consistent with E003's finding that ~90% of the return is the healthy reward, and with the slow appearance of forward speed (survival is learned by ~0.6M, speed ≥ 1 m/s only by ~1.65M). It is a hypothesis for Stage 3 and the reward analysis, not yet tested.

**Compute.** 2 × 13.4 h (parallel; total 26.8 run-hours, 13.4 h wall).

## 2026-12-21 — E012: Stage 2 launch failures (GPU memory), fixes; baseline running

**Setup.** `experiments/run_stage2_baseline.sh` is a detached chain: setsid/nohup in WSL, plus a Windows-side `wsl_keepalive.sh` that keeps the distro open. It trains seeds 0, 1 and 2 one after another. Each seed runs 3M steps with 256 envs, UTD 1 (256 updates per vector step), learning_starts 10k, a 1M buffer and an eval every 50k. Everything else uses SB3 defaults (E010). A GPU monitor writes every 10 s to `runs/logs/stage2_gpu_monitor.csv`.

**Why 256 envs.** E011 showed that an MJX step costs ~90–170 ms almost regardless of batch size, while the learner does ~700–1,700 updates/s. At UTD 1, the env cost per transition shrinks as the number of envs grows. I picked 256 as a middle value without a clean re-measurement, because I cut the uncontended benchmark short to start training.

**Agent stall (process issue, no data lost).** The agent session stopped after the 10:45 update and only resumed when Michael asked at 17:15. The SB3 runs finished normally at 11:16 and 11:49, but about 5.5 h of GPU time went unused. From now on, long jobs run detached so they don't depend on the agent session.

**Failure 1: out of GPU memory** (`runs/failed_oom_sac_jax_hum_base_s0`).
- *Symptom:* allocating 1.39 GB (one 1M×348 float32 array) failed with 6.8 GB already in use.
- *Hypothesis:* the jitted chunk's carry, which holds the 2.8 GB buffer, was not donated, so input and output both existed at once.
- *Fix:* `donate_argnums=0` on the chunk.

**Failure 2: "Attempt to donate the same buffer twice"** (`runs/failed_donate_...`).
- *Cause:* two leaves of the carry shared one device buffer, for example identical zero arrays from env reset or optimizer init.
- *Fix:* `dedupe_buffers()` copies only the duplicated leaves before each chunk.

**Failure 3: out of memory again, allocating 2.86 GB, the size of the whole buffer** (`runs/failed_oom2_...`).
- *Hypothesis:* `lax.cond(env_steps > learning_starts, train, no_train)` passed the buffer into an XLA conditional, which copied it.
- *Fix:* removed the conditional. Updates are always computed and kept only after learning_starts, using `jnp.where`. The extra work covers only the first 39 vector steps.

**The fixes don't change results.** A Pendulum run (seed 0, 4k steps) gives eval −153.065 ± 122.40 both before and after the fixes. Chunk throughput on Pendulum also went up, from 1,585 to 1,704 steps/s, earlier ~800.

**Launch 4 is running** (`runs/sac_jax_hum_base_s0`, started 17:54 CST):
- ~950–1,030 env steps/s at steady state, about 16x SB3's 62/s at the same UTD.
- GPU at 93% utilisation, 4.8 GB, 152 W, 64 °C.
- Compile plus the first chunk took ~7.5 min.

## 2026-12-21 — E013: Stage 2 seed 0 result (JAX SAC, MJX, 3M steps) and the gap to SB3

**Run.** `runs/sac_jax_hum_base_s0`: 3.008M env steps, 2.998M gradient updates, 256 envs, UTD 1, SB3 defaults.
- Wall time 6,141 s (1.71 h), against 48,117 s (13.4 h) for SB3 seed 0.
- 188 s compile plus first chunk. In-training evals took 2,652 s, 43% of the wall time (1,000 sequential MJX steps each, 59 evals). Training alone ran at ~950–1,030 env steps/s.
- GPU 92–95% utilisation, 4.8 GB of 8 GB, ~140–150 W, ≤ 66 °C.

**Phase 1 check on the CPU simulator** (Gymnasium Humanoid-v5, dev seeds 1000–1009, last 10 checkpoints; `experiments/stage2_eval.py`, `results/stage2/summary_cpu_sac_jax_hum_base_s0.json`):
- Speed 0.75–1.16 m/s.
- Survival per checkpoint: 80, 0, 0, 100, 70, 90, 60, 10, 100, 70%.
- **2 of 10 checkpoints pass** (2.70M and 2.96M). SB3 passed on 8/10 (seed 0) and 9/10 (seed 1) on the same test.
- The 2.96M checkpoint: 100% survival, return 6,092, 1.16 m/s. The video (`results/videos/E013_jax_sac_s0_2.96M_seed1000.gif`) shows forward walking. The SB3 3M video for the same seed is `results/videos/E004_sb3_sac_s0_3M_seed1000.gif`.

**Cross-simulator agreement.** The in-training MJX evals (eval key PRNGKey(1000)) and the CPU evals agree in pattern checkpoint by checkpoint. Example: 2.96M is 100% on both, 2.91M is 10% on both. So the instability is in the policy, not in either simulator.

**Discrepancy vs SB3, a significant difference to investigate (D003).** Sample efficiency to ~5,000 return at 1M is the same. But JAX seed 0 is slower (0.9–1.15 vs 1.1–1.7 m/s) and much less consistent in late checkpoints. Observed differences:
- Temperature α at 3M is ~0.007 (JAX) vs 0.020 (SB3). Entropy sits at the −17 target in both, so the two runs reach the same entropy with a 3x different price on it.
- Critic Q ~520 (JAX, 1.6M) vs ~590 (SB3, 2.5M). Not yet compared at matched steps.
- In training, the stochastic policy terminates in ~10% of episodes in both (JAX 56/546 in the last 0.5M; SB3 ep_len_mean 911).

**Hypotheses, most likely first:**
1. *Data regime.* 256 parallel envs plus 256 updates per vector step is not SB3's 1 env and 1 update per step. Updates come in bursts of 256 on a buffer that only refreshes every 256 transitions, and data from many starts arrives at once. Test: an env-count A/B (e.g. 16 or 32 envs vs 256) over 1M steps, comparing late-checkpoint consistency and α.
2. *Seed variance.* One seed is not enough. Seeds 1 and 2 are running now.
3. *A remaining implementation difference.* The SB3 parity test (E010) checks one update from identical weights, not long-horizon dynamics such as Adam state across the α/critic/actor ordering. Re-check: the α trajectory over the first 50k updates of a num_envs=1 run vs SB3.

**Next.** Finish seeds 1 and 2 (chain), then run the env-count A/B (within Stage 2 scope: investigating differences from SB3). No hyperparameter changes until that's done.

## 2026-12-21 — E013 correction: JAX vs SB3 diagnostics at matched steps

E013 said "α at 3M is ~0.007 (JAX) vs 0.020 (SB3)". **That is wrong.** It compared the JAX value at ~1.5M with SB3's value at 3M.

At matched steps (`results/stage2/jax_vs_sb3_diagnostics.json`, means over ±25.6k steps; JAX s0 vs SB3 s0 / s1):

| steps | α (temperature) | critic loss | −actor loss (≈ Q − α·logπ) |
|---|---|---|---|
| 0.05M | 0.058 vs 0.024 / 0.023 | — | — |
| 1.0M | 0.0125 vs 0.0150 / 0.0166 | 29 vs 28 / 48 | 461 vs 469 / 430 |
| 1.5M | 0.0073 vs 0.0098 / 0.0113 | 11 vs 11 / 19 | 516 vs 530 / 512 |
| 2.95M | 0.0161 vs 0.0171 / 0.0242 | 12 vs 20 / 37 | 555 vs 593 / 590 |

**Reading:**
- α starts higher in JAX at 50k. Hypothesis: the JAX run does 256 updates per vector step on a young buffer (learning_starts 10k = 39 vector steps).
- After that, α is within about 25% of SB3's at the same step and follows the same shape (a dip around 1.5M, then a rise). So the "3x lower α" clue is withdrawn.
- Critic loss is comparable.
- The value of the current policy matches up to 1.5M, then falls behind SB3 (~555 vs ~590 at 3M). That fits the lower walking speed (forward reward 1.25·vx).
- The gap opens in the late phase, not in the learning dynamics early on. Env-count A/B (E014) still stands as the main test.

## 2026-12-21 — E013 (cont.): Stage 2 seed 1 result

**Run.** `runs/sac_jax_hum_base_s1` used the same settings as seed 0.
- Wall time 5,707 s (1.59 h).
- Compile + first chunk 38 s; the persistent compile cache cut this from 188 s.
- In-training evals took 2,533 s (44%).

**Phase 1 check on the CPU simulator** (dev seeds 1000–1009, last 10 checkpoints; `results/stage2/summary_cpu_sac_jax_hum_base_s1.json`):
- Survival per checkpoint: 100, 100, 100, 100, 90, 10, 70, 80, 100, 90%.
- Speed 0.97–1.20 m/s.
- **5 of 10 pass.** For comparison: seed 0 passed 2/10, SB3 passed 8/10 and 9/10.

**Reading.**
- Seed 1 is clearly better than seed 0. From 2.15M to 2.75M it had 12 consecutive in-training evals at 100% survival, at about 1.0–1.16 m/s.
- So part of the E013 gap is seed-to-seed variation. But both JAX seeds still sit below both SB3 seeds, in consistency (2 and 5 vs 8 and 9 out of 10) and in speed (JAX ~1.0–1.2 m/s vs SB3 1.1–1.7 m/s late).
- The JAX seeds also have occasional single-checkpoint collapses (seed 1 at 2.80M: 10%). SB3 had these too, but less often.
- With two seeds per side this is suggestive, not conclusive. The env-count A/B (E014) remains the planned test of the data-regime hypothesis.

## 2026-12-21 — E015: held-out validation (seeds 5000–5049), CPU simulator, final checkpoints

**Rule, fixed before looking:** each run's *final* checkpoint (3M; JAX `actor_3008000.pkl`, SB3 `final_model.zip`), 50 held-out episodes, deterministic policy, Gymnasium Humanoid-v5 on CPU. No checkpoint selection. Results are in `results/stage2/heldout/`.

| run | survival | return | speed (m/s) | Phase 1 (100% and ≥ 1 m/s) |
|---|---|---|---|---|
| SB3 seed 0 | 96% | 5,813 ± 988 | 1.09 | no (2 of 50 falls) |
| SB3 seed 1 | 100% | 6,448 ± 42 | 1.46 | **yes** |
| JAX seed 0 | 36% | 3,630 ± 2,247 | 0.95 | no |
| JAX seed 1 | 98% | 5,913 ± 759 | 1.13 | no (1 of 50 falls) |
| JAX seed 2 | (pending) | | | |

**Reading.**
- The held-out set is stricter than the 10 dev seeds. SB3 seed 0's final model was 10/10 on dev but falls in 2 of 50 held-out episodes.
- "100% survival" on 50 episodes is a demanding bar for these policies. Only SB3 seed 1 meets it.
- JAX seed 1 is close (98%, 1.13 m/s).
- JAX seed 0's final checkpoint lands in one of its unstable phases (36%), consistent with its dev-seed result (70%).
- The ordering is the same as on the dev seeds: SB3 s1 > JAX s1 ≈ SB3 s0 >> JAX s0. Held-out and dev evaluations agree on the picture.

## 2026-12-21 — E016: are the falls caused by deterministic evaluation? (No)

**Question.** The E013 checklist noted a clue: in training, the stochastic policy averaged near-full episodes, while deterministic evals fell often. Is the mean action tanh(μ) brittle in a way the sampled policy is not?

**Test.** `experiments/diag_stoch_vs_det.py`: the same checkpoint played deterministically and stochastically (u = μ + σ·ε, numpy rng seed 0). CPU simulator, dev seeds 1000–1009. Results in `results/stage2/diag_stoch_vs_det.json`.

| checkpoint | deterministic survival / speed | stochastic survival / speed |
|---|---|---|
| s0 2.61M (bad) | 0% / 0.71 | 0% / 0.66 |
| s0 2.91M (bad) | 10% / 0.96 | 50% / 1.09 |
| s0 3.01M (final) | 70% / 1.01 | 40% / 0.98 |
| s1 2.80M (bad) | 10% / 0.96 | 0% / 0.93 |
| s1 2.96M (good) | 100% / 1.16 | 100% / 1.15 |

**Conclusion.**
- No systematic difference: bad checkpoints are bad both ways, and good ones are good both ways (1 of 4 non-trivial cases favours stochastic, 2 favour deterministic). The "brittle mean action" hypothesis is rejected.
- The earlier "clue" came from comparing aggregate training episodes, which span many policy versions, with single-checkpoint evals.
- The instability is in the policy itself across updates: policy quality oscillates between nearby checkpoints, 51k env steps (~51k gradient updates) apart. Remaining candidates: the data regime (E014) and seed variance.

## 2026-12-21 — E013/E015 (cont.): Stage 2 seed 2 result; 3-seed summary

**Seed 2** (`runs/sac_jax_hum_base_s2`):
- Wall time 5,736 s (1.59 h), 38 s compile, evals 44% of wall time.
- CPU dev seeds, last 10 checkpoints: survival 90, 100, 80, 90, 100, 100, 100, 100, 90, 90%, speed 0.91–1.26 m/s. **4 of 10 pass.**
- Held-out (5000–5049), final checkpoint: **90% survival**, return 5,667 ± 1,383, **1.19 m/s**.

**Three-seed Stage 2 summary** (JAX SAC, MJX, 256 envs; SB3 settings):

| | JAX s0 | JAX s1 | JAX s2 | SB3 s0 | SB3 s1 |
|---|---|---|---|---|---|
| wall time for 3M steps | 1.71 h | 1.59 h | 1.59 h | 13.4 h | 13.4 h |
| late checkpoints passing (dev, CPU) | 2/10 | 5/10 | 4/10 | 8/10 | 9/10 |
| held-out final: survival | 36% | 98% | 90% | 96% | 100% |
| held-out final: speed (m/s) | 0.95 | 1.13 | 1.19 | 1.09 | 1.46 |

**Phase 1 criteria status for the JAX baseline:**
- (1) 100% survival on the fixed seeds: met by some checkpoints of every seed, but not reliably by the final ones.
- (2) ≥ 1 m/s: met by the final checkpoints of seeds 1 and 2.
- (3) Forward locomotion on video: yes (E013 GIF).
- (4) Reproducible across seeds: all three seeds learn to walk at about 1 m/s, but stability varies (2–5/10).
- (5) Comparable across backends: the in-training MJX evals and the CPU evals agree checkpoint by checkpoint. The formal MJX held-out eval runs after E014 frees the GPU.

**Verdict:** the JAX implementation reaches SB3-level sample efficiency to ~1M steps at ~8x lower wall-clock time. Late in training it is consistently less stable and somewhat slower than SB3 across 3 vs 2 seeds. This is a real difference, not yet explained. E014 (32 vs 256 envs) tests the leading hypothesis.

## 2026-12-21 — D004: overnight plan (Michael's choice) and the pre-set E014 decision rule

**Michael (card, ~11:21 PM):** "Follow-up to the test". If 32 humanoids helps, rerun seeds at 32. If not, run one cheap check of another suspect. No FastSAC yet. Later (~11:25 PM): fix and verify the setup first; no rush on tuning or FastSAC.

**Decision rule, written before E014 finished** (`experiments/e014_decide.py`). 32 envs "clearly helps" iff its mean in-training eval survival over 1.0–1.5M steps:
- beats every 256-env seed over the same window, and
- is at least the lower SB3 seed's value.

One seed of 32 envs makes this a screen, not proof.

**Automatic follow-up** (`experiments/run_stage2_overnight.sh`, detached):
- **HELPS → E018:** seeds 1 and 2 at 32 envs, 1.5M steps each, ~2.6 GPU-h. This is 1.5M rather than the 3M mentioned on the card: matching E014's budget keeps the comparison clean and stays well inside the 25 GPU-h cap.
- **NO → E017:** our JAX learner on ONE CPU Gymnasium env (`src/telos_sac/train_cpu_env.py`), SB3's exact data regime (1 env, 1 update per transition, same warm-up and evals), seed 0, 1M steps.
  - This separates "our SAC code" from "the MJX / parallel setup".
  - If it matches SB3, the code is fine and the gap is in the setup.
  - If it doesn't, the gap is in the learner.
  - Smoke test: 20k steps ran cleanly at ~100–125 steps/s while sharing the GPU.

## 2026-12-22 00:00 — D005: overnight queue (Michael delegated the plan; finish by 8 AM)

The plan and decision rules were written before launch: `docs/notes/2026-12-22_overnight_plan.md`.

- **What replaced what:** `experiments/run_stage2_queue.sh` replaces `run_stage2_overnight.sh`, which only ever waited and was killed before it ran anything.
- **Queue:**
  - after E014, apply the D004 rule;
  - if HELPS: E018 (32 envs, seeds 1 and 2), then E017 and E019 if time allows;
  - if NO: E017 (1 CPU env), then E019 (log-std cap 0) on seeds 0 and 1.
- **Watchdog:** a heartbeat every 5 min, crash-tolerant (log and move on), a 07:00 start cutoff, and automatic CPU evals.
- **Code change for E019:** `SACConfig.log_std_max` and `--log-std-max`; the default of 2.0 is unchanged.
- **Literature basis:** `docs/notes/2026-12-21_literature_parallel_sac.md`.
- **Launch hiccup:** the first queue launch had the eval step pointed at the WSL python. Under WSL, `evaluate.py` fails importing SB3, which it needs for env info. Caught by a test before E014 finished. Fixed by using the Windows `.venv` through WSL interop, and relaunched at 23:59.

## 2026-12-22 00:12 — E014 result: 32 envs vs 256 envs (seed 0, 1.5M steps)

**Run:** `runs/sac_jax_hum_env32_s0`. Wall time 4,984 s (1.38 h), of which compile took 204 s and evals 1,279 s. Throughput was 302 env steps/s overall vs ~1,000 at 256 envs. 1.49M gradient updates.

**Pre-set rule (D004):** mean in-training eval survival over 1.0–1.5M.

| run | survival | speed (m/s) |
|---|---|---|
| 32 envs s0 | **71%** | 0.60 |
| 256 envs s0 | 45% | 0.51 |
| 256 envs s1 | 54% | 0.50 |
| 256 envs s2 | 43% | 0.66 |
| SB3 s0 | 83% | 0.76 |
| SB3 s1 | 88% | 0.57 |

**Verdict: NO.** 32 envs beats every 256-env seed but stays below SB3's lower seed, so it is not a clear fix.

**CPU evals (last 10 checkpoints, 1.06–1.50M):** survival 20–100%, 0/10 pass. At this point in training no run is above 1 m/s, including SB3 (0.57–0.76 in this window), so the pass count here mainly reflects speed.

**Reading:**
- Fewer envs moved survival about halfway from the 256-env level toward SB3 (+17 to +28 points over the three 256-env seeds), on one seed.
- That is consistent with the parallel data regime being *part* of the gap, as the literature also suggests (PQL; NeurIPS 2026 buffer-dynamics paper).
- It is not the whole story. Checkpoint-to-checkpoint swings remain large (20% → 90% → 30% within 150k steps).
- Caveat: one seed, so the 17–28 point difference is within plausible seed noise. Not confirmed.

**Failure analysis:** this is not a failure, but the result is inconclusive. Per D005 the queue moved on to E017 (1 CPU env), which isolates code from setup more sharply than another env count would.

**Compute:** 1.38 GPU-h.

## 2026-12-22 00:50 — E020 launched: is the late-checkpoint gap partly evaluation noise? (CPU only)

The Stage 2 comparison (2/5/4 of 10 late JAX checkpoints pass vs 8/9 for SB3) rests on 10 episodes per checkpoint.

**What E020 does:** `experiments/eval50.py` re-evaluates the same last-10 checkpoints of all five 3M runs on 50 NEW start seeds, 2000–2049. These are not the dev seeds and not the reserved held-out seeds 5000–5049.

**Pre-set rule:** noise "explains" the gap if, at 50 episodes, the JAX mean late survival (mean of 3 runs) and the SB3 mean late survival (mean of 2 runs) differ by under 5 points. Otherwise the gap is real.

**How it runs:** one Windows background process (PID 3612), alongside E017. No GPU.

## 2026-12-22 01:07 — E020 result: the gap to SB3 is real, not evaluation noise

Correction to the entry above: E020 actually started at about 00:36, not 00:50. It finished at 01:07 (~31 min of CPU, one process). Results are in `results/stage2/eval50/`, summary in `e020_result.json`.

Last 10 checkpoints, 50 new start seeds (2000–2049) each:

| run | mean survival | worst ckpt | ckpts at 100% | pass Phase 1 | mean speed (m/s) |
|---|---|---|---|---|---|
| JAX s0 | 59% | 2% | 1 | 1 | 0.99 |
| JAX s1 | 82% | 4% | 3 | 3 | 1.09 |
| JAX s2 | 93% | 82% | 2 | 2 | 1.08 |
| SB3 s0 | 92% | 36% | 4 | 4 | 1.28 |
| SB3 s1 | 97% | 86% | 5 | 5 | 1.52 |

**Pre-set rule:** the JAX mean is 78% and the SB3 mean is 95%, a gap of 16.6 points (≥ 5). **Verdict: the gap is real.**

**Reading:**
- The 10-episode numbers did not mislead about direction.
- With 50 episodes the strict pass counts drop for everyone (SB3: 4 and 5 of 10, vs 8 and 9 at 10 episodes), because 100% survival over 50 episodes is a harder bar. The 10-episode pass counts overstated how reliable *all* runs are.
- JAX seed 2 (93%) matches SB3 seed 0 (92%) on survival, but every JAX run is slower: 1.0–1.1 vs 1.3–1.5 m/s.
- So there are two differences: occasional collapses (seeds 0 and 1) and a consistently slower gait.

**Implication for the Phase 1 bar:** strict "100% survival" passes depend heavily on episode count. Consider reporting survival over 50 episodes alongside the 10-seed pass/fail. Flagged for Michael. Not changed.

## 2026-12-22 02:07 — E017 result: our SAC code fed like SB3 (1 CPU env) matches SB3 under the pre-set rule

**Run:** `runs/sac_jax_cpu1env_s0`.
- 1M steps in 6,803 s (1.89 h), at ~147 steps/s.
- One env step plus one jitted update per step. GPU use was light, but it counts as a GPU job.
- Command: `PYTHONPATH=src python -m telos_sac.train_cpu_env --run-name sac_jax_cpu1env_s0 --seed 0 --total-steps 1000000 --learning-starts 10000 --eval-every 50000`.

**Pre-set rule (D005), window 0.5–1.0M:**

| | survival | return |
|---|---|---|
| this run | 71% | 4,498 |
| SB3 | 84% / 88% | 5,042 / 4,897 (mean 4,970) |

Survival is ≥ 70% and the return is within 15% (−9.5%). **Verdict: MATCHES.**

**All runs on the same 0.5–1.0M window (in-training evals, 10 dev seeds):**

| run | survival | return |
|---|---|---|
| 1 CPU env (E017) | 71% | 4,498 |
| 32 MJX envs (E014) | 77% | 4,695 |
| 256 MJX envs s0 / s1 / s2 | 63% / 36% / 64% | 4,308 / 3,335 / 4,311 |
| SB3 s0 / s1 | 84% / 88% | 5,042 / 4,897 |

Early curve: at 50k/100k/200k/500k the return was 475/790/1,172/4,790, vs SB3's 449/774/2,888/4,753 (s0). The trajectory is close throughout.

**Reading:**
- No sign of a large bug in our learner. Fed one env with one update per step, it learns like SB3: same shape of curve, return within 10%.
- Fewer parallel envs (1 or 32) beat 256 in this window, in line with E014 and the literature.
- Survival in SB3's regime (71%) is still ~15 points below SB3's two seeds. On one seed this cannot be told apart from seed noise: the 256-env seeds alone span 36–64%.
- **Honest caveat:** the 70% survival bar in the rule was lenient. E014's rule used SB3's lower seed as the bar, and under that bar 71% would not count.
- Late-training behaviour (beyond 1M, where the 256-env gap grows) was not tested in this regime. 3M steps would take ~5.7 h.

**CPU evals** (last 10 checkpoints, 0.55–1.0M): 0/10 pass Phase 1, but only on speed (0.42–0.50 m/s). The 950k checkpoint has 100% survival. This is expected at 1M; SB3 was also below 1 m/s at 1M (E003).

**Compute:** 1.89 h wall (CPU sim; the GPU only for small updates).

## 2026-12-22 02:25 — E021 queued: held-out check on the MJX simulator

`experiments/run_stage2_heldout_mjx.sh` runs detached and waits for the overnight queue to finish, so only one GPU job runs at a time.

It evaluates the same final checkpoints as the CPU held-out check (E015), on seeds 5000–5049, on MJX:
- JAX s0–s2: `actor_3008000.pkl`;
- SB3 s0/s1: `final_model.zip`, exported to `final_actor.npz` with the new `experiments/export_sb3_actor.py`.

Purpose: D003 criterion 5, "comparable on both simulators". Expected to finish around 6 AM.

## 2026-12-22 03:53 — E019 seed 0 result (exploration cap, std ≤ 1), interim

**Run:** `runs/sac_jax_hum_lsmax0_s0`. 256 envs, `--log-std-max 0`, everything else identical to the baseline. 3.008M steps in 6,055 s (1.68 h): compile 191 s, evals 2,546 s.

**Compared with the same seed without the cap, over 1.5–3M (in-training evals):**

| | baseline s0 | cap s0 |
|---|---|---|
| survival | 66% | **80%** |
| speed (m/s) | 0.80 | **1.30** |

For reference, the baseline s1 is 76% / 0.89 m/s.

**CPU evals, last 10 checkpoints:**
- 3/10 pass Phase 1 (baseline s0: 2/10).
- Speed 1.30–1.68 m/s on every checkpoint, which is SB3's range (1.3–1.5).
- Survival 60–100%.

**Diagnostics, mean over 2.5–3M:**

| | cap s0 | baseline s0 | SB3 at 3M (E013) |
|---|---|---|---|
| critic Q | **594** | 554 | ~590 |
| α | 0.022 | 0.014 | |
| entropy | −17.0 (at target) | | |
| action saturation | 9.5% | 8.5% | |

**Reading (one seed so far):**
- Capping the pre-tanh std at 1 closes the *speed* gap entirely.
- It also closes the value-estimate lag seen in E013, which had been the one learning-dynamics difference from SB3.
- It improves survival, but survival still swings between checkpoints (60–100%).
- The D005 rule needs both seeds. Seed 1 started 03:50 and is due ~05:45.

**Why the cap might matter even though it is SB3's own default bound:** with 256 envs, the 256 transitions of one policy version enter the buffer at once. A policy whose std can reach e^2 ≈ 7.4 pre-tanh can then flood the buffer with saturated, near-random actions after a bad update. This is a hypothesis, not tested. Saturation was only slightly higher with the cap (9.5% vs 8.5%).

## 2026-12-22 05:30 — E019 final (exploration cap, std ≤ 1, seeds 0 and 1): HELPS under the pre-set rule, modestly

**Seed 1:** `runs/sac_jax_hum_lsmax0_s1`, 3.008M steps in 5,720 s (1.59 h). The compile cache hit (38 s). Evals took 2,500 s.

**Over 1.5–3M (in-training evals, 10 dev seeds):**

| run | survival, with cap | survival, baseline | speed with cap (m/s) | speed baseline (m/s) |
|---|---|---|---|---|
| seed 0 | **80%** | 66% | **1.30** | 0.80 |
| seed 1 | **87%** | 76% | 0.83 | 0.89 |
| baseline s2 (no cap run) | | 76% | | 0.97 |
| SB3 s0 / s1 | 96% / 94% | | 1.19 / 1.27 | |

**Late CPU checkpoints passing Phase 1:** seed 0 3/10 (baseline 2/10), seed 1 6/10 (baseline 5/10). Seed 1's last 7 checkpoints all reach 100% survival, and its final checkpoint does 100% at 1.29 m/s.

**Pre-set rule (D005):** both seeds beat their baseline on survival, and pass counts are no lower. **Verdict: HELPS.**

**Correction to the interim entry (03:53).** Two seed-0 effects did NOT replicate on seed 1:
- *Speed:* 0.83 vs 0.89 m/s, so no gain.
- *Critic value:* Q 549 vs 553 at 2.5–3M, so no gain.
"Closes the speed gap and value lag" is therefore a seed-0 observation only, not an effect of the cap.

**What holds on both seeds:** +11 to +14 points of survival late in training, and slightly more passing checkpoints. Survival is still ~10 points below SB3 (94–96%).

**Interpretation:** the cap is a real but partial improvement on the "occasional collapse" half of the gap. It does not explain the slower gait.

**Compute:** 1.59 GPU-h (seed 1). E019 total: 3.27 GPU-h.

## 2026-12-22 05:58 — E021 result: held-out check on the MJX simulator; both simulators agree

Same final checkpoints and seeds (5000–5049) as E015 (CPU). 50 episodes each, about 6.2 min per policy on the GPU, 31 min in total.

| policy | CPU survival | MJX survival | CPU speed (m/s) | MJX speed (m/s) | CPU return | MJX return |
|---|---|---|---|---|---|---|
| JAX s0 | 36% | 52% | 0.95 | 0.98 | 3,630 | 4,242 |
| JAX s1 | 98% | 92% | 1.13 | 1.11 | 5,913 | 5,581 |
| JAX s2 | 90% | 92% | 1.19 | 1.20 | 5,667 | 5,771 |
| SB3 s0 | 96% | 100% | 1.09 | 1.11 | 5,813 | 6,023 |
| SB3 s1 | 100% | 100% | 1.46 | 1.47 | 6,448 | 6,450 |

**Reading:**
- D003 criterion 5 ("comparable on both simulators") is **met**.
- Speeds agree within 0.03 m/s for every policy.
- Survival agrees within a few points, except for the unstable JAX s0 policy (36% vs 52%). That policy sits on a knife edge, so small physics differences flip episodes.
- The SB3 policies, trained on CPU MuJoCo, run just as well on MJX (100%).
- So the physics differences (Newton vs PGS, RK4) are not what makes the JAX policies walk slower. This lowers the priority of ranked item 5.

**Compute:** ~0.5 GPU-h.

## 2026-12-22 07:20 — D006: 25 GPU-hour cap cancelled; D007: follow-up runs approved and launched

**D006 (Michael, by voice).** "cancel whatever that is. All I was saying with that was like, don't go launch some 24-hour run without like asking me." There is no GPU-hour budget now; I still ask before any very long run.

**D007 (Michael).** "you can run that other 4.5-hour test." He also said he wished it had run overnight. Lesson: when a likely follow-up is cheap and inside the approved scope, queue it instead of leaving the GPU idle while waiting.

**Launched** `experiments/run_stage2_followup.sh` at 07:20. It is detached and crash-tolerant, writes a heartbeat to `runs/logs/followup_heartbeat.log`, and runs CPU evals after each training run.
- **E022:** std cap (`--log-std-max 0`), seed 2, 256 envs, 3M steps (~1.6 h). Completes 3 seeds of the cap.
- **E023:** std cap plus 32 envs, seed 0, 3M steps (~2.8 h). Tests whether the two partial fixes combine.

**Decision rules (written before any results):**
- **E022 (extends E019's rule):** the cap helps on seed 2 if survival over 1.5–3M beats baseline s2's 76%, AND no fewer late checkpoints pass than baseline s2's 4/10.
- **E023:** it reaches SB3 level if survival over 1.5–3M is ≥ 94% (the lower SB3 seed), AND mean speed over the same window is ≥ 1.19 m/s (the lower SB3 seed).

## 2026-12-22 07:30 — E024: gait and saturation analysis (CPU only); E025 queued

**Question.** Why do the JAX policies fall more, and (apparently) walk slower? Michael asked for a web search first. Notes and sources: `docs/notes/2026-12-22_gait_speed_research.md`.

**E024: final checkpoints, 10 dev seeds, deterministic, CPU MuJoCo** (`experiments/gait_analysis.py`).
- **The "slower gait" mostly doesn't hold at the final checkpoints.** SB3 s0 walks at 1.12 m/s, the same as our seeds (1.01–1.22); the cap seeds reach 1.29–1.46 m/s. The gap in the late training window comes from our runs reaching speed later, plus one fast SB3 seed.
- **Gait shape does not differ consistently.** Step rate, stride, flight time and lean vary by seed, and the two groups overlap.
- **Control cost is not the reason.** It is only ~0.03 per step higher.
- **The consistent difference is action saturation.** Our policies hold 30–47% of actions at the bound, against 16–18% for SB3. Two baseline policies have pre-tanh means of 9–15, where tanh' ≈ 0.
- **Falls go with saturation, in SB3's policies too.** 7 of 12 falls happen in the first 1–3 s.

**E024b: saturation vs training steps** (`experiments/saturation_vs_steps.py`, 5 seeds per checkpoint).
- All setups look alike up to 1M steps.
- SB3 also saturates around 1.5–2.5M, then backs off to 12–15% by 3M.
- Our 256-env runs stay at 34–48%, and their pre-tanh means blow up to 10–28 at some checkpoints. The std cap does not prevent this.

**Failure analysis.** Our policy does not leave the saturated, bang-bang regime late in training. This would explain both the extra falls and the slower late progress. The cause inside the 256-env regime is still open: replay ratio with burst updates, or tanh distribution shift.

**Compute.** CPU only, ~2.5 min.

**E025 (decided under the autonomy rule, queued after E023).**
- Change: std cap + the original SAC pre-tanh regularization, `--mean-reg 1e-3`. This term comes from haarnoja/sac; SB3 omits it.
- Run: seed 0, 256 envs, 3M steps.
- The code change is off by default. A unit test was added, and the math tests pass.
- **Pre-set rule** (vs cap-only s0): survival over 1.5–3M > 80%, AND final saturation < 46%, AND late passes ≥ 3/10.

## 2026-12-22 08:10 — D008: Michael's direction after the status summary; new untouched validation seeds

**Michael's direction:**
- Finish the three queued runs (E022, E023, E025) and compare them before any FastSAC modification.
- Investigate five things:
  1. Is the parallel degradation caused by env count itself, or by experience collection, buffer diversity or update frequency?
  2. Is saturation a cause of falls, or a recovery response? Plot actuator commands, joint positions, joint velocities and foot contacts around falls.
  3. Document the exact math of the new penalty.
  4. Reserve a new, untouched validation set.
  5. Quantify gait quality (the animation looks stiff-legged and vibrating).
- Keep making controlled changes, preserve all artifacts, and report failures.
- No scope creep. Stay in Phase 1; Phase 2 waits for a joint review.

**Done now (item 4):** seeds 5000–5049 are reclassified as development seeds. A new set of 100 seeds is reserved in `docs/VALIDATION_SEEDS.md`, drawn with rng 20261222 from 100000–999999. It is unused until the baseline is frozen and Michael agrees to run final validation.

## 2026-12-22 08:20 — E026: saturation around falls, and gait quality (D008 items 2 and 5), CPU only

Full write-up: `docs/notes/2026-12-22_falls_and_gait_quality.md`. Setup: final checkpoints of 7 policies on dev seeds 2000–2049.

Outputs:
- raw per-step data: `data/e026/` (local, git-ignored);
- summary: `results/stage2/falls/e026_summary.json`;
- figures: `docs/figures/phase1/e026_*`.

**Cause or consequence: both, in time order.**
- During a fall, 63–95% of actuators sit at their limit, in every policy including SB3. That is recovery or flailing.
- Before balance is visibly lost, our falling episodes are already more saturated than survivors: 0.44 vs 0.38 two seconds before onset, climbing to ~0.75 at onset. So saturation is a leading indicator.
- There are two kinds of fall:
  - **Mid-walk falls:** saturation clearly leads (256 s0: 0.65 vs 0.39).
  - **Start-up falls:** onset within 2 s, and saturation is no higher than survivors'. All 8 cap-s0 falls and both SB3 falls are of this kind.
- Leading in time is not proof of cause. E025 is the intervention test.

**Gait quality.** The stiff, vibrating look is real, and SB3 shares it:
- knees nearly locked straight (2–8° mean bend);
- 73–89% of command energy above 5 Hz;
- feet toggling contact 22–36 times per second.

So it comes from SAC on the Humanoid-v5 reward (which has no smoothness term), not from our code. The literature agrees (CAPS, arXiv:2012.06644; arXiv:2410.16632). The only gait metric that separates us from SB3 is saturation.

Flagged for the baseline review, not acted on: baseline smoothness may matter a lot for Phase 2 (actuator dynamics). Adding a smoothness term would change the task definition, so that decision is Michael's.

**Fix during the analysis:** the first pass computed cost of transport in actuator units and actuator order, which made it ~100× too small. I fixed it to use joint-space torque and re-ran.

**Compute:** ~5 min CPU.

## 2026-12-22 08:25 — E027 queued: separate burst size from env count (D008 item 1)

Analysis and design: `docs/notes/2026-12-22_parallelism_question.md`.

**The confound.** Going from 1 env to 256 envs at UTD 1 changes four things together:
- the update burst size;
- the data collected per policy version;
- the state diversity of fresh data;
- the number of policy versions in the buffer.

Total updates stay equal.

**E027 setup.** Same as E014 (32 envs, seed 0, 1.5M steps, no cap), plus one change: `--collect-per-update 8`. The run collects 256 transitions with a fixed policy, then does 256 updates. That keeps E014's env count but uses the baseline's burst size.
- New code path, used only when K > 1; the default path is unchanged.
- Smoke test: Pendulum on CPU, K = 1 and K = 4 both solve it (−148) with equal update counts.

**Pre-set rule** (mean eval survival over 1.0–1.5M):
- ≤ 59%: burst size / staleness explains it.
- ≥ 65%: env count / diversity explains it.
- Between the two: inconclusive; run seed 1 of both E014 and E027.

Queued after E025. ETA ~3:15 PM CT, ~1.4 GPU-h.

## 2026-12-22 09:00 — E022 result: std cap on seed 2. Pre-set rule says does NOT help (fails on pass count by 1)

**Run:** `runs/sac_jax_hum_lsmax0_s2`, 3.008M steps in 5,690 s (1.58 GPU-h). Compile cache hit (38 s); evals 2,524 s.

| | survival over 1.5–3M | speed over 1.5–3M (m/s) | late CPU passes |
|---|---|---|---|
| std cap, seed 2 (E022) | **85%** | 0.92 | 3/10 |
| baseline, seed 2 | 76% | 0.97 | 4/10 |

**Verdict (rule written before the run):** does NOT help on seed 2.
- Survival improved, which satisfies the first condition.
- Late passes went down by one checkpoint (3 vs 4), which fails the second condition.

**Failure analysis:**
- **The survival gain does replicate.** With the cap, late survival is higher on all three seeds: +14, +11 and +9 points (s0, s1, s2).
- **The pass-count condition is noisy.** A checkpoint passes only with 10 of 10 survivals at ≥ 1 m/s. Seed 2's final checkpoints hover right at 1.0 m/s (0.93–1.14), so a single episode or 0.05 m/s flips a pass. One checkpoint fewer is within that noise. Still, the rule was set in advance, and it says no.
- **Overall reading of the cap across 3 seeds:** fewer falls during training, consistently. Not more Phase-1-passing checkpoints, and no speed gain.
- **Side observation:** this run's final checkpoint has low saturation, 20% (mean |mu| 1.3), unlike cap s0 and s1 (46% and 38%). So saturation varies a lot between seeds even with the same setup.

**Next:** E023 (cap + 32 envs) started at 08:57.

## 2026-12-22 11:42 — E023 result: std cap + 32 envs, seed 0. Pre-set rule: does NOT reach SB3 level (narrow miss). Best JAX config so far

**Run:** `runs/sac_jax_hum_env32_lsmax0_s0`, 3.0M steps in 9,729 s (**2.70 GPU-h**). Compile took 198 s (new trace); evals took 2,607 s. Overall 308 env steps/s.

| seed 0, 1.5–3M window | survival | speed (m/s) | late CPU passes | final-ckpt saturation |
|---|---|---|---|---|
| 256 envs (baseline) | 66% | 0.80 | 2/10 | 47% (E024b) |
| 256 envs + cap (E019) | 80% | 1.30 | 3/10 | 46% (E024) |
| **32 envs + cap (E023)** | **89%** | **1.17** | **6/10** | **24%** |
| SB3 s0 / s1 | 96% / 94% | 1.19 / 1.27 | 8/10, 9/10 | 13% / 16% |

**Verdict (rule set before the run: survival ≥ 94% AND speed ≥ 1.19):** does NOT reach SB3 level. It misses both bars narrowly: 89% survival and 1.17 m/s.

**Reading:**
- On seed 0 the two partial fixes add up: 66% → 80% (cap) → 89% (cap + 32 envs) late survival.
- Late passes reach 6/10, the most of any JAX seed-0 configuration.
- The final checkpoint passes with 100% survival at 1.46 m/s.
- Final saturation is 24%, about halfway between our 256-env runs (34–48%) and SB3 (13–16%).
- **Caveats:**
  - one seed;
  - 32 envs costs ~1.7× the wall-clock of 256 envs (2.7 h vs 1.6 h per 3M steps), which is still ~5× faster than SB3's 13.4 h.

**Failure analysis for the miss:** survival dips in two places, around 1.7–2.4M and at some late checkpoints (90% at 4 of the last 10). That matches the saturation/fall pattern from E024–E026. The remaining gap to SB3 is small but real.

**Next:** E025 (cap + pre-tanh penalty, 256 envs) started at 11:41. E027 (parallelism) follows.

## 2026-12-22 13:30 — E025 result: std cap + pre-tanh penalty (1e-3), 256 envs, seed 0. Pre-set rule: HELPS

**Run:** `runs/sac_jax_hum_lsmax0_mreg_s0`, 3.008M steps in 6,022 s (**1.67 GPU-h**). Compile 193 s (new trace); evals 2,510 s; 500 env steps/s overall.

| seed 0, window 1.5–3M | survival | speed (m/s) | late CPU passes | final-ckpt saturation | final mean pre-tanh value |
|---|---|---|---|---|---|
| 256 envs + cap (E019) | 80% | 1.30 | 3/10 | 46% | 2.02 |
| **256 envs + cap + penalty (E025)** | **89%** | 1.06 | **6/10** | **20%** | **1.28** |
| 32 envs + cap (E023) | 89% | 1.17 | 6/10 | 24% | 1.21 |
| SB3 s0 / s1 | 96% / 94% | 1.19 / 1.27 | 8/10, 9/10 | 13% / 16% | – |

**Verdict:** HELPS under the rule set beforehand. All three conditions hold:
- survival 89% > 80%;
- final saturation 20% < 46%;
- late passes 6/10 ≥ 3.

**Reading:**
- The penalty did what it was meant to do. Saturation is halved, and the pre-tanh means stay small.
- The policy falls less. In the early window (0.5–1M) survival was already 82% vs 55% without the penalty.
- It reaches the same survival and pass count as the 32-env setup at the 256-env wall-clock cost (1.67 h vs 2.70 h).
- **Trade-off:** late-window speed is lower than with the cap alone (1.06 vs 1.30 m/s) and below SB3. The final checkpoint walks at 1.19 m/s with 100% survival.
- **Causal reading for D008 item 2:** an intervention that lowers saturation also lowers falls, on this seed. That supports saturation being partly a *cause* of falls. One seed, so it is not proof.

**Caveats:**
- One seed, seed 0. Cap-only s0 was one of the weaker cap seeds.
- The log-σ half of the penalty also changes exploration (`docs/notes/2026-12-22_mean_reg_penalty.md`).
- Still ~5–7 points of survival short of SB3.

**Gait quality** (E026 method, 50 dev seeds; `results/stage2/falls/e026_summary.json` now includes E022, E023 and E025):
- E025 and E023 both survive 50/50.
- Their gait signature is unchanged: knees 3–6° bent, 86–92% of command energy above 5 Hz, ~30 contact toggles/s.
- So neither fix changes the stiff, vibrating gait. They only lower saturation and falls.

## 2026-12-22 13:55 — E027 first launch FAILED (engineering, not a result). Michael's hold is in force: E027 is the last experiment until he aligns with his other advisor

**What happened:** E027 started at 13:22 and died at 13:27 while compiling, with XLA `RESOURCE_EXHAUSTED`. XLA wanted 8.0 GB and could not rematerialize below 3.2 GB. The chain script logged `rc=0` because the runner's exit code was masked, so the failure only showed up in the `.err` log.

**Cause:** the `collect_per_update` path put the replay-buffer update inside a nested `lax.scan`. The outer scan runs over blocks, the inner scan over K collect steps. XLA could not alias the 2.8 GB buffer through both scans, so it kept a second copy. It is the same failure class as E012 (lax.cond copying the buffer). The CPU pendulum smoke test used a tiny buffer, so it could not catch this.

**Fix attempt 1, failed:** unroll the K steps in Python. The WSL compile was OOM-killed at 15.6 GB host RAM, and the WSL VM became unresponsive for a while.

**Fix attempt 2:** the inner scan only steps the envs and returns transitions as scan outputs. The block then inserts all K·N transitions with one `add_batch`, in step-major order, the same order as K=1. The buffer is no longer in the inner carry. Sampling semantics are unchanged.

**Lesson:** any new jitted training path gets a short **full-size-buffer** GPU memory test before a long launch, not just a CPU smoke test.

**14:05 update:** fix 2 passed a 32k-step GPU test with the full 1M buffer (`--collect-per-update 8`, 32 envs): no OOM, 21,760 updates, ~500 env steps/s after compile. A second bug was found: the chain script's `rc=$?` read the exit code of `$(date)`, not of the trainer. That is why the OOM was logged as rc=0; fixed. The failed run is archived as `runs/failed_oom_sac_jax_hum_env32_burst256_s0`. **E027 relaunched at ~14:04**, unchanged otherwise (32 envs, seed 0, 1.5M, burst 256). Its decision rule from `2026-12-22_parallelism_question.md` stands.

## 2026-12-22 15:30 — E027 result: 32 envs + update bursts of 256, seed 0. Pre-set rule: ENV COUNT matters, not burst size (narrow, one seed)

**Run:** `runs/sac_jax_hum_env32_burst256_s0` (relaunch), 1.508M steps in 4,450 s (**1.24 GPU-h**). Compile 44 s; evals 1,230 s; 339 env steps/s overall. The failed first launch cost ~0.1 GPU-h plus ~25 min of fix and memory test.

| seed 0, window 1.0–1.5M | survival | speed | late CPU passes (to 1.5M) |
|---|---|---|---|
| 256 envs (baseline, burst 256) | 46% | 0.51 | – |
| 32 envs, burst 32 (E014) | 71% | 0.60 | 0/10 |
| **32 envs, burst 256 (E027)** | **67%** | 0.67 | 0/10 |

**Verdict (rule set before the run):** 67% ≥ 65%, so **env count / state diversity is what matters, not the burst of 256 updates.** Making 32 envs update in 256-update bursts cost only 4 points; going to 256 envs costs ~25.

**Reading:**
- The update schedule (factor c in the confound table) is ruled out as the main cause on this seed.
- What is left is tied to N itself:
  - (a) correlated or less diverse start states per batch of data;
  - (b) the buffer filling with many short early-episode trajectories in parallel;
  - (d) the policy version per transition.
- Per the rule, the next test would be N = 256 with a 32-env-like update schedule. **NOT launched: Michael's hold (no experiments until he aligns with his other advisor).**
- 0/10 CPU passes is expected at 1.5M. E014 was also 0/10.

**Caveats:**
- One seed per side, and 67% is only 2 points above the cutoff. The rule's "in between" band (59–65%) is close.
- A second seed pair would be needed to call it firmly.

## 2026-12-22 16:05 — D009: Michael changes approach. Literature-guided audit (no training)

Michael: stop investigating parallel SAC (a known problem). Audit our code against Sabatini et al. 2605.24975, FastSAC 2512.01996 and Raffin's blog. Prioritize existing data, propose short pilots before any full run, and conclude Phase 1 soon. No 13-h CPU runs. **Nothing is running.**

The audit is in `docs/notes/2026-12-22_literature_audit.md`. Key findings from existing logs:
- (1) Entropy sits exactly at the −17 target in every run with σ ≈ 0.5, so the tanh term must carry about −29 nats. **The low entropy target is being met through saturation.** FastSAC uses target 0.
- (2) We do not normalize observations; scales range from 0.05 to 3,300. Both papers normalize.
- (3) Critic and α look healthy (Q/MC 0.94–1.00, α 0.01–0.03).
- (4) Timeout handling is already correct.
- (5) The papers' action-bounds fix targets PD-target action spaces and does not apply to our torque control.

Proposed pilots, pending Michael's go: P1 obs-norm and P2 target entropy 0 + α₀ 1e-3, each 1M steps on seed 0 on top of E025. Then freeze, 3 seeds × 3M, and validate on the reserved seeds.

## 2026-12-22 16:10 — D010: Michael approves the two pilots (1.5 GPU-h budget), CPU-side work, async evals

Michael's conditions:
- Save obs-norm stats with checkpoints and freeze them in eval.
- Entropy target and α₀ count as ONE combined exploration config.
- Evaluate survival, speed and saturation.
- Entropy→saturation stays a **hypothesis**.
- Pick the best pilot; do not auto-combine untested changes.
- Investigate async CPU evals.
- Run preliminary actuator-bandwidth tests on CPU with existing policies, and monitor CPU/GPU/RAM.
- Reserved seeds stay untouched. No other FastSAC changes. Conclude Phase 1 and document the limitations.

**Pilots (seed 0, 256 envs, 1M steps, E025 config underneath).** Rule set beforehand: "worth a full run" if survival over 0.5–1M ≥ 85% (E025: 82%) AND final saturation ≤ E025's.
- **P2** `sac_jax_hum_pilot_p2_explore_s0`: target entropy 0 + α₀ 0.001. Started 15:57 (compile ~6 min).
- **P1** `sac_jax_hum_pilot_p1_obsnorm_s0`: running mean/std obs normalization, queued after P2.
  - Implemented in `train.py` (`--obs-norm true`). Raw obs stay in the buffer. Stats (Chan merge, SB3 init count 1e-4, clip ±10) update from every collected obs and are applied when acting and when sampling batches.
  - Stats are frozen in evals and saved in every checkpoint as `obs_norm`. `evaluate.py` and `gait_analysis.py` apply them.
  - New unit test (running stats = full-batch stats); 21/21 pass. CPU pendulum smoke test learns (−149) and the checkpoint carries the stats.

**Async evals (investigation + implementation, not used by the pilots, so they stay comparable to E025).**
- E025 spent 2,510 of 6,022 s on in-training GPU evals: 61 evals × ~41 s, because 10 episodes × 1,000 sequential MJX steps is latency-bound on the GPU.
- The same 10-episode eval of a checkpoint on CPU MuJoCo takes ~6–7 s (stage2_eval logs), and E021 showed CPU and MJX agree.
- New `--ckpt-every` (checkpoint cadence separate from `--eval-every`; 0 = old behaviour). Checkpoints are written atomically (tmp + rename).
- New `experiments/cpu_eval_watcher.py` evaluates each new checkpoint on CPU (dev seeds 1000–1009) into `evals_cpu.csv` while training runs.
- **Reproducibility:** training is unaffected. The eval uses a fixed key, never the training RNG, and the watcher only reads finished files. CPU results are deterministic per checkpoint.
- **Trade-off:** the dense survival curve becomes CPU-sim instead of MJX. Keep a sparse GPU eval (every 500k) for the Q(s0)/MC diagnostics.
- **Expected saving:** ~40% wall time (3M run ≈ 1.0 h instead of 1.67 h; 3 seeds ≈ 3 h instead of 5 h).
- Smoke-tested on CPU pendulum in both modes: old mode gives an identical checkpoint/eval cadence; new mode gives 3 checkpoints and 1 eval as intended.

## 2026-12-22 16:05 — E028: preliminary actuator-bandwidth sweep on existing policies (CPU only, 41 s with 4 workers)

**Setup** (`experiments/actuator_bandwidth_prelim.py`):
- First-order low-pass on the commanded torque, `a_app += k (a_cmd − a_app)`, k = dt/(τ+dt), τ = 1/(2π f_c), dt = 15 ms.
- Cutoffs f_c ∈ {∞, 20, 10, 6, 4, 3, 2, 1} Hz.
- 5 final policies, dev seeds 2000–2019; reserved seeds unused.
- Output: `results/stage2/bandwidth/e028_bandwidth.json`.

| policy | ∞ | 20 Hz | 10 Hz | 6 Hz | ≤ 4 Hz |
|---|---|---|---|---|---|
| ours base s0 | 45% | 60% | 0% | 0% | 0% |
| ours cap+penalty s0 (E025) | 100% | 90% | 0% | 0% | 0% |
| ours 32 envs + cap s0 (E023) | 100% | 100% | 40% | 0% | 0% |
| SB3 s0 | 95% | 100% | 80% | 0% | 0% |
| SB3 s1 | 100% | 100% | 40% | 0% | 0% |

(survival; speed and saturation are in the JSON)

**Reading:**
- Every nominal policy, SB3 included, needs actuators faster than ~10 Hz. All fall at 6 Hz and below, and commanded saturation rises to 40–55% as the lag grows.
- This fits E026: 70–92% of command energy is above 5 Hz. The jittery gait depends on high actuator bandwidth.
- SB3 tolerates 10 Hz better (80% / 40%) than our 256-env policies (0%). E023 (32 envs) sits in between.
- First real data point for the research question: **nominal SAC policies are brittle to actuator bandwidth.**

**Caveats:**
- Zero-shot test of policies trained without lag. 20 seeds each. A first-order filter is one simple model of actuator dynamics.
- The policy observes qfrc_actuator (the applied torque), so it partly "sees" the lag.
- Preliminary, not Phase 2.

## 2026-12-22 16:45 — Pilot P2 result (exploration config: target entropy 0 + α₀ 0.001, on E025): FAILS the rule set beforehand

**Run:** `runs/sac_jax_hum_pilot_p2_explore_s0`, 1.011M steps, 2,368 s (**0.66 GPU-h**; compile 215 s, evals 867 s).

| seed 0, 0.5–1M | survival | speed | final saturation (CPU, seeds 1000–1009) | late CPU passes |
|---|---|---|---|---|
| E025 (cap + penalty) | 82% | 0.45 | 26% (at 1.01M), |μ| 1.40 | – |
| **P2 (+ target 0, α₀ 1e-3)** | **36%** | 0.33 | **7%**, |μ| 0.75 | 0/5 |

**Verdict:** fails (36% < 85%). Not worth a full run.

**What it shows:**
- The combined exploration change did what it was meant to do: α settled at 0.07–0.14 (vs 0.01–0.03), entropy held at the new target 0, and saturation fell to ~3% (training) / 7% (deterministic). But survival got much worse and erratic (0–100% between neighbouring evals), and the gait was slower.
- **On the entropy→saturation hypothesis:** consistent with it, since raising the target removed most of the saturation. It also shows that lower saturation is not sufficient for reliability. The entropy bonus (α ≈ 0.1 × per-step entropy) is now large relative to Humanoid's ~5–6 per-step reward and keeps the policy noisy. FastSAC's 0 target was tuned for their reward scale and PD-target action space, not Humanoid-v5 torques.
- Still a hypothesis: one seed, 1M steps, and two settings changed together (as Michael specified).

**Failure analysis:**
- Most likely too much exploration for this reward scale. α₀ 0.001 only matters for the first few thousand updates; α then rose to ~0.1 to meet the target.
- A softer target (e.g. −8.5) might sit between, but that is an untested change. **Not run.**

## 2026-12-22 17:25 — Pilot P1 result (observation normalization, on E025): FAILS the rule set beforehand. Both pilots fail

**Run:** `runs/sac_jax_hum_pilot_p1_obsnorm_s0`, 1.011M steps, 2,431 s (**0.68 GPU-h**; compile 189 s, evals 957 s). Pilots total: **1.34 GPU-h** (budget 1.5).

| seed 0, 0.5–1M | survival | speed | final ckpt (CPU, 1000–1009) | late CPU passes |
|---|---|---|---|---|
| E025 (cap + penalty) | **82%** | 0.45 | 26% sat at 1.01M | – |
| P2 (+ exploration config) | 36% | 0.33 | 7% sat, 40% surv | 0/5 |
| **P1 (+ obs norm)** | **35%** | **0.80** | 19% sat, 0% surv | 0/5 |

**Verdict:** fails (35% < 85%). Not worth a full run. **Neither pilot is selected.** The baseline config stays E025.

**Reading:**
- Obs-norm learned to walk **faster** (0.8 m/s in the window, ~1.1 m/s at some checkpoints vs 0.45 for E025), but much less reliably.
- Survival swung 0–100% between neighbouring evals, and the final checkpoint fell on all 10 CPU seeds.
- α ran higher early (0.23 at 51k vs ~0.03) and settled at 0.03.
- MJX and CPU evals of the same checkpoints roughly agree (last 5: 64% vs 60%), so the frozen stats load correctly on CPU.

**Failure analysis (hypotheses, not tested):**
- 13 of 348 observation dims are nearly constant (std < 1e-3, down to 1.6e-5), e.g. static inertia and contact-force entries.
- Dividing by such a std amplifies tiny numerical changes by up to ~10⁵×, up to the ±10 clip. That feeds noise into the actor and critic, which the raw obs never had.
- The papers' observations are hand-designed for policies. Humanoid-v5's raw 348-dim obs includes such constant terms.
- A fix would be a std floor or excluding constant dims. That is an untested change. **Not run.**
- One seed, 1M steps.

**Resource monitoring (D010), 16:02–17:20:**
- GPU: busy (>50%) in 78% of 30-s samples, peak memory 4.7 of 8 GB. The idle samples are the latency-bound in-training evals and compiles, which supports moving evals to CPU.
- CPU: 27% mean, 72% peak (during the 4-worker E028 sweep).
- Committed memory: 76–79%. No contention.

## 2026-12-22 18:50 — D011: Michael approves 2 more seeds of the frozen config. E029 started; E030 (final validation) queued

**Frozen Phase 1 config** (= E025): our JAX SAC with SB3 defaults, plus:
- std cap (log σ ≤ 0);
- pre-tanh penalty 1e-3;
- 256 envs, 3M steps.

Neither literature pilot was selected.

**E029:** seeds 1 and 2 with async evals (`--eval-every 500000 --ckpt-every 50000`, CPU watcher). Checkpoints land at the same steps as seed 0. Started 18:50.

Seed 0's existing 60 checkpoints were re-evaluated with the same CPU watcher (`runs/sac_jax_hum_lsmax0_mreg_s0/evals_cpu.csv`). Over 1.5–3M:
- **CPU 91.3%** survival, 1.07 m/s, 27% saturation;
- vs MJX 89% on the same checkpoints.

**From now on the baseline's late-window metric is the CPU one**, the same simulator as SB3's evals (96/94%).

**E030** (`experiments/run_stage2_validation.sh`) is queued after E029: the one-time final validation on the 100 reserved seeds. They are parsed by `experiments/validation_seeds.py`, which asserts they equal the documented generator output.
- **Candidates fixed in advance, final checkpoints only:** frozen JAX config s0/s1/s2 (`actor_3008000.pkl`) and SB3 s0/s1.
- **Simulators:** CPU and MJX.
- Michael's approval of this step covers rule 1 of `docs/VALIDATION_SEEDS.md`.

## 2026-12-22 21:30 — E029 + E030 results: Phase 1 baseline frozen and validated once on the 100 reserved seeds

**E029 (frozen config, seeds 1, 2; async CPU evals):**
- Each run took 0.97 h / 0.95 h, vs 1.67 h for seed 0 with GPU evals. Async evals cut wall time by 42%.

| CPU dev seeds 1000–1009 | survival 1.5–3M | speed 1.5–3M | last-10 passes | final ckpt |
|---|---|---|---|---|
| s0 | 91% | 1.07 | 6/10 | 100%, 1.19 m/s |
| s1 | 81% | 0.71 | 2/10 | 100%, 0.79 m/s |
| s2 | 83% | 0.89 | 3/10 | 70%, 1.17 m/s |
| SB3 s0 / s1 | 95% / 94% | 1.19 / 1.27 | 8/10 / 9/10 | 100% |

**E030 (final validation, 100 reserved seeds, final checkpoints fixed in advance, run once):**

| policy | CPU survival | MJX survival | speed CPU / MJX |
|---|---|---|---|
| ours s0 | 100% | 99% | 1.20 / 1.20 |
| ours s1 | 100% | 100% | 0.82 / 0.83 |
| ours s2 | 96% | 97% | 1.19 / 1.19 |
| SB3 s0 | 94% | 96% | 1.07 / 1.10 |
| SB3 s1 | 100% | 100% | 1.46 / 1.46 |

- Mean survival: ours 98.7% on CPU and 98.7% on MJX; SB3 97% / 98%.
- Wall time: CPU about 45–80 s per policy, MJX about 410 s per policy, 37 min total.
- The reserved seeds are now used for this candidate set. If Phase 2 needs a fresh untouched set, draw a new one (rule 4).

**Reading:**
- At the final checkpoints our baseline is level with SB3 on unseen seeds, on both simulators.
- The remaining gap is in **steadiness during training**: late-window survival is about 85% vs 95%, with 2–6/10 passes vs 8–9/10.
- Seed 1 is a slow walker (0.8 m/s).
- Seed 2's dev-seed final checkpoint (70%) vs reserved (96%) shows how noisy 10-seed evals are.

**Recommendation:** accept as the Phase 1 nominal baseline with its documented limitations; reference policy s0. Report: `reports/Telos_Phase1_report.pdf`.

## 2026-12-22 22:30 — Documentation check before Phase 2 (no experiments)

Michael asked for a completeness check of the Phase 1 documentation. Changes:

- **Raw data now in git.** Configs, training logs, evaluation CSVs and run summaries of 16 runs, about 45 CPU evaluation files and about 55 job logs had never been committed. They are now. The final policy of every run is also in git, force-added past the checkpoint ignore rule: 16 JAX actors at ~0.6 MB each, plus SB3 `final_model.zip` and `final_actor.npz`.
- **Raw-data index:** `docs/phase1/raw_data/`, built by `experiments/build_raw_data_index.py` straight from the raw files. It has a README and CSV summaries (runs index, late-window survival, E030, E015/E021, E028) plus an inventory of all 1,547 raw files. Of those, 72 MB are in git and 1.7 GB are on this PC only: intermediate checkpoints, final training states, `data/e026`, and the third-party expert export in `runs/reference`.
- **Report:** two sections added. Section 14 covers CPU vs GPU: what we tried, what worked and what didn't. Section 15 lists ideas to come back to.
- **Link check:** every path the Phase 1 docs and logs reference exists (179 references checked).
- `results/README.md` was stale and has been rewritten.
- One invalid byte in COMPUTE_LOG has been fixed.

## 2026-12-22 22:40 — D012: Phase 2 approved (Stages 2A–2C), with conditions

Michael and ChatGPT reviewed the Phase 2 draft and approved Stages 2A–2C, with 11 conditions. They are recorded in `docs/phase2/PLAN_v2_approved.md`; the draft is kept in `docs/phase2/PLAN_v1_draft.md`. In short:
- Frozen policies and the original reward.
- An exact first-order filter at the 3 ms physics step, verified against MuJoCo's `filterexact`, including `actearly`.
- Step, magnitude, phase and discrete responses, plus oscilloscope plots.
- Activation starts at 0.
- The filter acts on the scaled ctrl, before the gear.
- A 13-bandwidth × 6-policy sweep with a predeclared rule for 50 → 100 seeds.
- No ankle group (there is none).
- Stage 2D moves to Phase 3. Delay and joint-group experiments are deferred.
- A checkpoint after 2A; no new training.

## 2026-12-22 23:20 — E031: Stage 2A, actuator model and verification (D012)

**What.** An exact first-order actuator lag, τ·da/dt = u − a with τ = 1/(2π fc), at the 3 ms physics step.
- The command is held for the 5 substeps.
- The filter acts on the scaled ctrl, before the gear. Activation starts at 0.
- The reward still uses the commanded action. No torque limit was added.

Code:
- `experiments/phase2/actuator.py` (CPU wrapper; replaces `_step_mujoco_simulation`).
- `experiments/mjx/telos_humanoid_mjx.py` (`fc=` option; the nominal path is unchanged).
- `experiments/mjx/evaluate_mjx.py --fc`.

Commands:
- `.venv/Scripts/python.exe experiments/phase2/verify_actuator.py`
- `.venv/Scripts/python.exe experiments/phase2/timing_vs_fine_reference.py`
- in WSL: `experiments/phase2/mjx_filter_unit.py`, `experiments/phase2/run_p2a_mjx_check.sh`, `run_p2a_mjx_followup.sh`
- `.venv/Scripts/python.exe experiments/phase2/compare_cpu_mjx.py`

**Odd result 1: Humanoid-v5's ctrl cost reads `data.ctrl`, not the action argument** (`humanoid_v5.py:418`). A filter that writes the filtered activation into `data.ctrl` silently changes the reward. V4 caught this on the first run: the error was 0.18.
- Fix: write the commanded action back into `data.ctrl` after the substeps. The physics is unaffected, because ctrl is rewritten at every substep. V4 error is now 0.0.
- Note for the record: E028 passed the filtered action to `env.step`, so its reward used the filtered action. E028 reported only survival and speed, so its conclusions stand.

**Odd result 2: which activation value to apply within a 3 ms step.** MuJoCo applies one force per step. Native `filterexact` uses the end-of-step value (`actearly` on) or the start-of-step value (`actearly` off).
- Hypothesis: both are biased by half a step (±1.5 ms) relative to the continuous filter.
- Test: replay the same reference-policy commands (fc 6 Hz, seed 3000, 20 policy steps) against a 100x finer step (0.03 ms, RK4). Joint-angle RMS error after 1 step:

| Variant | Error after 1 step |
|---|---|
| end value | 2.7e-3 |
| start value | 2.6e-3 |
| native RK4, `actearly` on | 4.6e-3 |
| native RK4, `actearly` off | 4.1e-4 |
| exact interval mean of a(t) | **9.5e-5** |
| step-size floor | 7e-6 |

- Frequency response confirms it: the phase at fc is −45.0° for the interval mean at every cutoff, against −35°/−57° for end/start at 20 Hz.
- Decision (mine, within D012's "no unintended additional delay"): the primary model applies the interval mean, while the state update stays exact. The end-value variant equals native `filterexact` with `actearly` on (Euler) to 1.1e-13, which validates the state update itself.

**Results.** All of V1–V7 pass. Details are in `results/phase2/verification/verification_cpu.json`.
- V1 step error: 2.8e-16.
- V2 measured vs theory: 2.6e-7.
- V3: nominal Humanoid-v5 reproduced bit for bit.
- V4 reward error: 0.
- V5 native match: 1e-13 (Euler).
- V6: the first substep after a command step already applies the continuous mean.
- V7: torque = gear × activation exactly.
- MJX unit check: error ≤ 1.5e-8.

Two items were not clean passes:
- **The −3 dB point is within 1% of fc only for fc ≤ 12 Hz.** It is −1.3% at 15, −2.3% at 20, −4.9% at 30 and −8.2% at 40 Hz. Averaging over a 3 ms step attenuates near the physics Nyquist frequency of 167 Hz. Reported as a property of the 333 Hz simulation; nothing was changed.
- **CPU vs MJX** (reference policy, seeds 3000–3049): nominal 100%/100%, 20 Hz 96%/96%, but **10 Hz 40% CPU vs 24% MJX**. That fails the ±5-point criterion. The failure analysis is in the next entry, after the follow-up cells finish.

## 2026-12-22 23:20 — E032: Stage 2B, zero-shot bandwidth sweep (D012)

**Setup.** The protocol was written before running, in `docs/phase2/STAGE2B_PROTOCOL.md`.
- 6 frozen policies × 13 cutoffs (∞, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 Hz).
- 50 dev seeds per cell (3000–3049, new for Phase 2), plus seeds 3050–3099 in the 35 cells picked mechanically by the rule (survival 10–90%, plus neighbouring cutoffs).
- 5,650 episodes on the CPU.

Commands:
- `sweep.py --policies all --fcs all --seeds 3000-3049 --out results/phase2/sweep/sweep_50.json` (346 s)
- `analyze_sweep.py --rule > rule_cells.json`
- `sweep.py --cells rule_cells.json --seeds 3050-3099` (206 s)
- `analyze_sweep.py`

**Results** (f_c50 with 95% bootstrap over evaluation seeds):

| Policy | f_c50 (Hz) | 95% interval | Nominal survival |
|---|---|---|---|
| ours s0 | 10.4 | [9.8, 11.1] | 100% |
| ours s1 | 9.1 | [8.7, 9.5] | 100% |
| ours s2 | 14.9 | [14.0, 16.0] | 94% |
| SB3 s0 | 9.6 | [9.3, 10.3] | 96% |
| SB3 s1 | 7.2 | [7.0, 7.5] | 100% |
| base s0 (no fixes) | 16.8 | [16.3, 17.3] | 55% |

- No policy survives at 4 Hz or below. The best at 6 Hz is SB3 s1, with 16%.
- Spread across training seeds: ours 9.1–14.9 Hz, SB3 7.2–9.6 Hz. This is far larger than the evaluation-seed intervals. No comparison between recipes is claimed (n = 3 and 2).

**Odd result: non-monotonic curve for base s0.** It survives 55% with ideal actuators but 87% at 40 Hz and 91% at 30 Hz.
- Hypothesis: it is the most saturated policy (45% of commands at ±95% under nominal actuators). Mild filtering removes some bang-bang switching that destabilizes it.
- Not tested further, because that would be out of scope. It is reported as found, and monotonicity was not forced, per the protocol.

## 2026-12-22 23:20 — E033: Stage 2C, failure mechanisms (D012)

**Setup.** `experiments/phase2/fall_analysis.py` (376 s) re-ran the 3,300 episodes of the 33 finite transition cells with traces. All outcomes are identical to the sweep. Evidence is correlational.

**Results:**
- **Startup or mid-walk.** Of 1,434 falls, 9% happen before 2 s, 37% at 2–5 s and 54% after 5 s; the median is 5.4 s. The predeclared rule (warm-start diagnostic if more than 50% of falls happen before 2 s) did not trigger.
- **Saturation.** In the last 2 s before a fall, command saturation is 49–61% vs 17–39% in survivors' matched windows, in every cell.
  - Fall-aligned, it rises over about 1.5 s to 86–98%, while realized activation reaches 45–75%.
  - In our policies, torso height is still above 1.15 m 0.5 s before termination.
- **Tracking error.** Higher in fallers in every cell, but by a small amount. Our policies: hips and arms rise. SB3: arms rise.
- **Command frequency content (the jitter hypothesis).**
  - Power above fc: fallers 0.18–0.38 vs survivors 0.11–0.38, slightly higher.
  - Power above 5 Hz: lower in fallers.
  - First 2 s: no difference.
  - Across policies, nominal power above 5 Hz vs f_c50: Spearman ρ = 0.20.
  - **The jitter hypothesis is not supported.**
- **Across policies.** Nominal command saturation vs f_c50: ρ = 0.71. Nominal survival vs f_c50: ρ = −0.83 (n = 6, weak).

**Reading.** The best-supported precursor is a saturation build-up that the lagged actuator delivers only partly. Cause and consequence cannot be separated here. A causal test (for example a saturation-aware objective) belongs in Phase 3.

## 2026-12-22 23:45 — E031 addendum: CPU vs MJX under the filter (failure analysis)

Follow-up cells were run at 12, 8 and 15 Hz (`run_p2a_mjx_followup.sh`). Reference policy, seeds 3000–3049. Survival per simulator:

| Cutoff | CPU | MJX | Same outcome per seed | ±5-point criterion |
|---|---|---|---|---|
| ∞ | 100% | 100% | 100% | pass |
| 20 Hz | 96% | 96% | 92% | pass |
| 15 Hz | 80% | 94% | 74% | **fail** |
| 12 Hz | 64% | 68% | 64% | pass |
| 10 Hz | 40% | 24% | 48% | **fail** |
| 8 Hz | 2% | 10% | 92% | **fail** |
| 6 Hz | 0% | 0% | 100% | pass |

- **Speeds:** within 0.05 m/s except at 8 Hz (0.83 vs 0.91, where only 1 vs 5 episodes survive).
- **f_c50 over these cutoffs:** CPU 10.8 Hz, MJX 11.1 Hz.

**Failure analysis.**
- **Symptom.** The preset per-cell criterion fails in 3 of 7 cells, all in the transition.
- **Hypotheses:**
  1. a filter bug;
  2. a systematic shift in robustness between the simulators;
  3. chaotic near-threshold outcomes flipped by solver differences (PGS with 50 iterations vs Newton with 4).
- **Evidence:**
  - The MJX unit check passes, and the nominal and 20 Hz cells match, which rules out (1).
  - The misses go in both directions, and f_c50 differs by 0.35 Hz, inside the CPU interval [9.8, 11.1], which argues against (2).
  - Per-seed agreement drops to 48–74% only in the transition.
  - At 10 Hz the discordant seeds split 17:9, sign test p ≈ 0.17.
- **Cause:** (3).
- **Action:** none on the model.
  - The CPU sweep stays primary.
  - Near-threshold per-cell results in Phase 3 will be evaluated on the CPU.
  - The criterion is recorded as failed, not relaxed. It was too strict for transition cells at n = 50.

## 2026-12-23 00:50 — E034: D013, continuous work; CPU/MJX mismatch and noise floor

**D013** (Michael, via the project chat, 2026-12-23): do not idle waiting for review. Finish Phase 2 thoroughly, run the experiments deferred by D012 condition 10, and continue into Phase 3. Ask only before a 24–48 h run or a change to the core question.

**Mismatch follow-up.**
- MJX on seeds 3050–3099 at 15, 10 and 8 Hz (`run_p2a_mjx_extra.sh`). 100-seed survival, CPU vs MJX: 87/94, 46/31, 3/8.
- Noise floor (`noise_floor.py`): a 1e-8 nudge of the initial qpos/qvel flips 15%, 52% and 4% of outcomes at 15, 10 and 8 Hz.
- **Odd result:** the first nudged run at 10 Hz gave 28% survival against 46% unperturbed, a larger net change than expected.
  - Hypothesis: either chance, or an artifact of the unperturbed path.
  - Test (`noise_floor_replicas.py`): five independent nudges gave 33, 30, 31, 36 and 29%. So the unperturbed 46% is the high draw, and MJX's 31% is inside the CPU's own spread.
- **Consequence:** near the threshold, a single deterministic run carries about ±10 points of numerical luck. Phase 3 comparisons must be large relative to this. The ±5-point criterion stays recorded as failed.

## 2026-12-23 00:50 — E035: deferred delay and joint-group sweeps

`experiments/phase2/extensions.py`: 4,800 episodes, 6 frozen policies, seeds 3000–3049, CPU, 485 s. With no delay and no filter it reproduces the nominal rollout exactly (checked).
- **Pure delay:** the five fixed-setup policies hold 66–100% at 9 ms and 8–84% at 15 ms, and all fail at 30 ms or more.
- **One group slowed to 6 Hz:** hips 0–6% survival, abdomen 4–94%, knees 2–96%, arms 70–100%. The hips are the critical group.

## 2026-12-23 00:50 — E036: Phase 2 due-diligence checks

`experiments/phase2/edge_cases.py`, results in `results/phase2/edge_cases/edge_cases.json`.
- **E1 reset:** a reused environment equals a fresh one, and the first substep starts from a = 0.
- **E2 warm start:** survival changes by −6 to +4 points across 8 cells.
- **E3 seed halves** (35 cells): mean absolute difference 6 points, largest 30 points (ours s2, 15 Hz).
- **E4 saturation threshold** (90, 95, 99%): the levels change, the ordering of policies does not.

## 2026-12-23 11:40 — E037: Phase 3 round 1 (3A at 10, 6, 3 Hz; 3B randomized 3–30 Hz), training seed 0

**Runs.** `experiments/run_phase3_fixed.sh`, 3M steps each, about 1.7 h each, all finished between 02:40 and 07:45. The thread session was offline from about 02:06, so the GPU sat idle from 07:45 to 11:24.

**Evaluation.** CPU, seeds 4000–4049, plus 4050–4099 in the rule cells; `experiments/analyze_phase3.py`; ours s0–s2 on the same seeds.

| Policy | Slow edge f_c50 (Hz) | Fast edge (Hz) | Survival, ideal motors | At training bandwidth |
|---|---|---|---|---|
| ours s0 (ideal) | 10.7 | none | 100% | 100% (ideal) |
| trained 10 Hz | 8.7 | 36 | 1% | 72% (A1 fail) |
| trained 6 Hz | 3.7 | 14 | 0% | 100% (A1 pass), 1.61 m/s |
| trained 3 Hz | below 2 | 18 | 0% | 91% (A1 pass), only 0.28 m/s |
| random 3–30 Hz | 7.2 | 40 | 49% | – |

- **A3 (nominal cost) fails for all four.** A policy trained under a lag depends on the lag, and falls when motors are faster than in training.
- **Odd result, checked:** to rule out a CPU-wrapper artifact, the 6 Hz policy was run with ideal motors on MJX. It survived 0%, matching the CPU.
- **A2:** slow edges improve for the 6 Hz, 3 Hz and randomized policies. This is one training seed each, so a pilot, not a claim.
- **3 Hz:** it survives by moving slowly (0.28 m/s), so survival alone overstates it.
- **Errors found in my own plan and tooling:**
  - A2 was worded with the sign reversed (corrected in PLAN.md Amendment 1).
  - `analyze_sweep.rule` is tied to the Phase 2 policy names, and returned no cells; Phase 3 uses its own copy of the rule.

**Next (launched 11:24):** `run_phase3_round2.sh`: wide randomization 3–200 Hz (3 seeds), 3–30 Hz (seeds 1 and 2), and 6 Hz (seed 1).

## 2026-12-23 12:50 — E039: round-1 policies under pure delay and single slowed joint groups

Run on spare CPU cores during round-2 training: `extensions.py --policies ours_s0,ours_s1,ours_s2,p3_* --seeds 4000-4049 --workers 6`, 5,600 episodes, 294 s. Results: `results/phase3/extensions/round1_delay_groups.json`.
- Pure delay, survival at 15 ms: ideal-motor seeds 12–42%, random 3–30 Hz 16%, trained at 10 Hz 8%, trained at 6 or 3 Hz 0%. Filter training did not buy tolerance to a longer pure delay.
- **Confound, noted:** the joint-group test keeps the other groups ideal, which is itself a failure condition for filter-trained policies. Those cells are not interpretable per group.

## 2026-12-23 22:30 — E038: Phase 3 round 2 results; 3D launched

**Runs.** `run_phase3_round2.sh`, six 3M-step runs, 11:30 to 20:48, all finished. The session-bound CPU evaluator stopped after the first model; the other five were evaluated by hand at 22:07. Seeds 4000–4049, plus 4050–4099 in rule cells.

| Trained with | Slow-side f_c50, Hz (seeds) | Ideal-motor survival (seeds) |
|---|---|---|
| random 3–200 Hz | 3.8, 2.9, 2.9 | 98, 86, 93% |
| random 3–30 Hz | 7.2, 2.8, 3.9 | 49, 92, 50% |
| fixed 6 Hz | 3.7, 2.9 | 0, 0% |
| ideal (reference) | 10.7, 9.4, 15.0 | 100, 100, 97% |

- **A2** is met by all three 3–200 Hz seeds. **A3** survival is met by one of three.
- **Odd result:** 3–30 Hz seeds differ a lot (f_c50 2.8 to 7.2 Hz; ideal-motor survival 49 to 92%). One seed would have misled.
- **Next:** 3D (Amendment 2), launched 22:14: 3–200 Hz plus 25% ideal-motor episodes, seeds 0–2 (`run_phase3_round3.sh`). New option `--fc-ideal`; with it at 0 the code path is unchanged.
- **Idle time:** GPU idle 20:48–22:14.

## 2026-12-23 22:25 — E040: round-2 policies under pure delay and single slowed joint groups

`extensions.py`, 4,800 episodes, seeds 4000–4049, 342 s. Results: `results/phase3/extensions/round2_delay_groups.json`.
- Pure delay, survival at 15 ms: 3–200 Hz seeds 82, 46, 84%; 3–30 Hz seeds 1 and 2: 60, 48%; fixed 6 Hz: 0%. Ideal-motor seeds: 12–42% (E039). All randomized and ideal policies fail at 30 ms.
- **This narrows the E039 statement.** "Filter training did not buy delay tolerance" holds for the round-1 policies; the round-2 randomized policies do tolerate a 15 ms delay better than the ideal-motor seeds, with a large seed spread.
- Joint groups: no group is consistently critical for the 3–200 Hz policies; which one hurts differs by seed.

## 2026-12-24 03:00 — E041: round 3 (3D, 3–200 Hz plus 25% ideal episodes)

Three 3M-step runs, 22:14 to 02:57, all finished. Development seeds 4000–4049 plus 4050–4099 in rule cells (`p3_ideal_s*.json`, `p3_extra3.json`).
f_c50 by seed 3.2, 6.2, 3.9 Hz; ideal-motor survival 100, 100, 98%. **Odd result:** seed 1 survives but walks at 0.6 m/s and tolerates slow motors least. Cause not investigated.

## 2026-12-24 03:20 — E042: Phase 3 one-time fresh-seed validation

Protocol `docs/phase3/VALIDATION_P3.md`, committed (1f01083) before any episode. 12 policies × 13 bandwidths × 100 new seeds = 15,600 episodes, 1,023 s. Run once. Results: `results/phase3/validation/`.
A2: all nine randomized policies pass. A3 (seeds passing): 3–30 Hz 0 of 3, 3–200 Hz 2 of 3, 3–200 Hz + ideal 2 of 3. No method passes A3 on all seeds. Development and fresh-seed results agree within 0.5 Hz and 10 points.

**Stop.** Michael's instruction (2026-12-23 late evening): finish Phase 3, do not start Phase 4, review together next.

---

## 2026-12-24 — Correction: roles and attribution

**Why.** Michael asked that the record show clearly who ran the project.

**Correction.** Michael Arrant orchestrated the project and made the decisions. Claude wrote the code and helped conduct the experiments, with Michael's explicit permission and under Michael's direction. This applies to every earlier entry, including those written in the first person. Past entries are left as written, per the append-only rule. No experiment was run and no result changed.

## 2026-12-24 — Phase 1 study guide (education only, no training)

- Built at Michael's direction, after he paused experimental work before Phase 4: `docs/phase1/study_guide/` (97-slide PDF, editable source, figures). Claude wrote it; awaiting Michael's review.
- **No training or new experiment.** `extract_examples.py` played one deterministic CPU episode (reference policy, dev seed 1000, 1000 steps, survived) for the worked example, renders and gait plots. Compute: CPU only, a few minutes in total including reruns; no GPU.
- **Observation from that one episode (not a result):** raw foot contact shows neither foot down 29% of the time, both down 8%, about 14–16 on/off changes per foot per second. One episode, unfiltered contacts; flight time was not quantified in earlier reports. Listed in the guide as an open question.

## 2026-12-24 — Algorithm literature review (reading only)

**Why.** Michael asked for a focused review of SAC, PPO, TD3, FastSAC and FastTD3 and a feasibility assessment, while experimental work is paused.

**What was done.** Web search and reading of published papers, plus our existing logs. Output: `docs/notes/2026-12-24_algorithm_review.md` (and `.pdf`, 5 pages).

**Not done.** No training, pilot, benchmark, simulation or test; no code, dependency or baseline change. Compute: none beyond rendering the PDF.

**Recommendation recorded (not approved).** A PPO comparison would be useful as a check that the actuator findings are not special to SAC; FastSAC, FastTD3 and TD3 are not recommended now.

## 2026-12-24 — Phase 2 and Phase 3 study guides (education only, no training)

**Why.** Michael asked for guides for Phases 2 and 3 after the literature review, with the same approach as Phase 1.

**What was done.** `docs/phase2/study_guide/` (63 slides) and `docs/phase3/study_guide/` (51 slides), built from saved results, formulas and existing figures. The Phase 1 layout engine got a phase-number setting; a rebuild still gives 97 slides.

**Not done.** No training, pilot or simulation. Compute: a few minutes of CPU to draw figures and build PDFs.

**Noticed while writing (from existing data).** The second fixed-6 Hz run survives 69% at 6 Hz (seed 0: 100%), below the 80% learnability mark. The Phase 3 report states the A1 pass for seed 0 only.

## 2026-12-24 — Audit of report conclusions against raw episodes (no new episodes)

**Why.** Michael asked to correct the fixed-6 Hz discrepancy, verify the data and check other conclusions.

**Method.** `experiments/audit_report_claims.py` recomputes Phase 2 and Phase 3 numbers from the raw episode files; output in `results/audit_2026-12-24/`. Phase 1 final validation was re-read from its raw JSON.

**Result.** All tables, f_c50 values, A2 and A3 results match. No duplicated episodes. Phase 1 final validation matches. Corrected: Phase 3 A1 (6 Hz seed 1 fails: 60% on 50 seeds, 69% on 100), delay benefit (not true of every 3–30 Hz seed), development-vs-fresh agreement (2 of 156 cells differ by more than 10 points, up to 22; this also corrects the E042 entry above), wording on the 25% ideal average; Phase 2 saturation onset sentence; Phase 1 note that the 10 Hz statement came from the preliminary filter. Failed runs are listed beside successful ones.

**Cause.** Summaries were written from the first seed or from memory of the pattern rather than recomputed cell by cell.

## 2026-12-24 — Follow-up E1, E2, E4 (protocol frozen first; no training)

Protocol `docs/plans/2026-12-24_followup_protocol.md`; hypotheses, methods, results and conclusions in `docs/phase3/FOLLOWUP_2026-12-24.md`.
E1: survival overstates walking; with a 1 m/s requirement most randomized runs hold to 6-8 Hz, two of nine at no lag. E2: predeclared sensitivity rule met by no method; some individual seeds strongly sensitive. E4: fallers more saturated than survivors before onset in all 22 cells, small gap at 1-2 s.

**Failure (E2, first attempt).** Symptom: the block check failed (error 6e-7 Nm) with ideal motors. Hypotheses: wrong joint order, timing, or clipping. Evidence: the size equals gear x (float32(0.4) - 0.4). Cause: MuJoCo clips ctrl to its range and a saturated float32 command is just outside it. Fix: clip in the expected and substituted values; rerun from scratch; error 0. No results were kept from the failed attempt.

## 2026-12-24 22:03 — E3 training queue started (six runs, frozen protocol)

`experiments/followup/run_e3.sh`, detached in WSL, log `runs/logs/e3_queue.txt`. Seeds 3 and 4 of ideal-motor, 3-200 Hz and 3-200 Hz + 25% ideal.

## 2026-12-25 07:14 — E3 training finished; evaluation script frozen before the run

All six runs finished with exit code 0 and 3,008,000 steps (22:03 to 07:14, about 9.2 h, one at a time). Saved flags match the protocol. `experiments/followup/e3_eval.py` (start states from the protocol's generator rule, 18 policies x 22 bandwidths x 100 starts, analysis included) was committed before any episode on those start states. One smoke episode was run on development start 3000. Choices the protocol left open, fixed here before the run: "five seed pairs" applies to 3-200 Hz and 3-200 Hz + ideal (3-30 Hz has no new runs, so three pairs); pairs are matched by seed number against ideal motors; the 4-8 Hz summary uses the same levels as E1 (8, 6, 5, 4).

## 2026-12-25 — E3 one-time evaluation and result

39,600 episodes, 2,518 s on 8 workers, run once. Write-up in `docs/phase3/FOLLOWUP_2026-12-24.md`. Replication held: every new randomized run has a much lower f_c50 than the new ideal-motor runs. Five of five pairs better for both 3-200 Hz designs (sign-flip p 0.0625; no significance claimed). Unsuccessful results: the 25% share did not reliably keep ideal-motor survival (seed 4: 77%) or speed under lag (combined success 0 and 8% at 4-8 Hz on the new seeds); 3-200 Hz seed 3 missed the cost bar (86%); the new ideal-motor runs are even less tolerant than the old ones (13.6 and 18.4 Hz). The cause of the seed-to-seed differences in speed and survival is still unknown.

## 2026-12-26 — D014: Phase 5 protocol frozen; Phase 4 audited

Michael approved the Phase 5 proposal with seven corrections after ChatGPT's review. `docs/phase5/PROTOCOL.md` v1.0 was committed (5609bea) before any Phase 5 code. `docs/phase4/PHASE4_AUDIT.md`: the core comparison was done; a fully held-out test, a report over all phases and a narrated video were missing. No simulation.

## 2026-12-26 and 27 — D015: Phases 4 and 5 approved

Michael approved completing both phases, with model checks before the sweeps and retraining only with separate approval. Paused at Michael's request at 5:19 PM CT and restarted at midnight. Runs use a cloud machine (4 cores, Linux) because the PC was offline.

## 2026-12-27 — E043: Phase 5 model checks (9 of 10 pass)

`experiments/phase5/verify.py`, output `results/phase5/verification/`. Commit order: protocol, model, checks.

**Failure 1 (V8).** Symptom: reflected inertia off by 2e-7 kg m^2. Cause: MuJoCo's XML export rounds to 6 digits. Fix: edit the original XML text. Now 1e-15.
**Failure 2 (V7).** Symptom: observed torque differs from the logged torque by 1.2e-6 Nm. Cause: float32(0.4) exceeds 0.4; MuJoCo clips, the log did not. Same cause as the E2 failure of Dec 24. Fix: log the clipped value.
**Failure 3 (V9), not fixed.** Symptom: 23% of policy steps differ by more than 1e-3 rad from a 10 times finer simulation. Evidence: the original humanoid fails identically (23%, up to 0.014 rad); with fine physics on both sides, holding the knee limit for 3 ms adds up to 0.011 rad. Cause: the pass level ignored MuJoCo's own time-step error at contacts and joint stops, and the 3 ms hold is not negligible either. Effect on walking success over 900 development episodes: 4 points or less per knee type (single policies up to 12, with 25 episodes each). The level was not relaxed; the Phase 5 sweeps wait for Michael's decision.

**Cloud against PC.** Four E3 conditions repeated (400 episodes): survival within 1 point, walking success within 3, speed within 0.02 m/s.

## 2026-12-27 — E044: Phase 4 held-out test (run once)

18,000 episodes on 100 new start states, 28 minutes on 4 cores. Protocol `docs/phase4/HELD_OUT_PROTOCOL.md` was committed before the run. Results: `docs/phase4/report/Phase4_Report.md`. Delay (P4-H1) and one slow joint group (P4-H2) are both **inconclusive**: mean gains of 39 and 18 points, each with one of four seed pairs going the other way.

## 2026-12-27 — Side-by-side clip at 6 Hz; Phase 4 marked complete and merged (Michael's approval)

`docs/phase4/videos/locomotion_6hz_comparison.mp4`, made with `experiments/phase5/media.py 6hz` from existing checkpoints, no training. Two single episodes (training seed 0, development start state 3000, chosen before rendering): the ideal-motor policy falls at 2.9 s, the 3-200 Hz policy walks 15 s at 1.17 m/s. An illustration, not a result. Phase 5 stays in progress: its full sweeps have not run.

From here the homepage, phase landing pages, galleries and navigation are maintained by ChatGPT (Michael's decision). Phase 5 work stays in `docs/phase5`, `experiments/phase5`, `results/phase5` and the logs.

## 2026-12-27 — D016: narrow time-step check before the Phase 5 sweeps

Michael's decision after GPT's review of the failed check V9; go-ahead for the run at 1:41 PM CT. Question: do Phase 5's *comparisons* agree at 3 ms and 0.3 ms physics? Design and acceptance rules: `docs/phase5/PROTOCOL.md`, Amendment 3, committed before the run. 20,800 episodes, about 2.5 h on the cloud machine. If it passes, 5A and 5B start as already approved; if it fails materially, the findings go back to Michael first.

## 2026-12-27 — E045: time-step check passes for 5A and 5B

20,800 episodes (`results/phase5/timestep_check/`), rules frozen in Amendment 3. Loss of walking success at 0.3 ms minus loss at 3 ms: -0.1 to +3.6 points in seven conditions (tolerance 5), no material family change, reversal or label flip. Both studies are numerically consistent, so 5A and 5B run at 3 ms. V9 stays failed.

Unexpected: losses are slightly understated at 3 ms (1.5 points on average, 3.6 [0.8, 6.5] for the walking-matched knee), and the peak- against walking-matched order goes from a tie to a 3.5-point gap. Report: `docs/phase5/TIMESTEP_CHECK.md`.

## 2026-12-27 — E046: 5A bandwidth by joint group (54,750 episodes)

`results/phase5/5a/`, 73 conditions, start states 6000-6049. Analysis by the frozen rules.

- **H1 supported:** the hips have the largest share of the loss at 10 Hz for all four judged ideal-motor policies (60 to 86 points), at both speed bars. By axis, hip flexion (hip_y) does most of it.
- **Unexpected:** making more joints slow often helps the 3-200 Hz policies. At 6 Hz, hips alone leave 25% walking success, all joints 70%. H2 is judged on set F, not here.
- Cells for the one-time test 5C, chosen by the preset rule and committed before set F is used: hips at 10 and 6 Hz, hips + arms at 10 Hz, and each 3-200 Hz seed's own worst group (knees, abdomen, hips, hips, knees at both bandwidths).

## 2026-12-27 and 28 — E047: 5B knee sweep; four of 80 conditions invalid (sensor artifact)

`results/phase5/5b/`, 60,000 episodes.

- **Symptom:** both linear knees with 20 or 40 kg of reflected mass gave 0% for all 15 policies, falling in about 2 s. The rotary knee with the same mass walks.
- **Ruled out:** wrong mass matrix or velocity term (exact), contact solver (Newton, 500 iterations and Euler fail the same way), size of the inertia (constant joint inertia of the same size walks).
- **Cause:** MuJoCo adds the tendon's inertia force to `cfrc_ext`, which Humanoid-v5 passes to the policy as contact force.
- **Fix:** contact forces rebuilt from the contacts for these conditions, new check V11, repeat of the four (protocol, Amendment 4). First files kept and marked invalid.
- **Lesson:** a model check must also cover what the policy observes, not only the motion.

**Repeat (2026-12-28):** walking success, ideal-motor / 3-200 Hz / 25%-ideal training: peak-matched 20 kg 94 / 68 / 78%, 40 kg 90 / 63 / 40%; walking-matched 20 kg 94 / 62 / 40%, 40 kg 86 / 13 / 7%. No longer 0%.

## 2026-12-28 — E048: 5C, the one-time final test (18,600 episodes on set F)

Rehearsed end to end on three old start states first, then run once. `results/phase5/5c/`.

- **H2 inconclusive** at 10 Hz: the worst single group is 79, 50, 55 and 11 points below all joints slow for seeds 1, 3, 4 and 0, and equal (both 0%) for seed 2. Three of five pass, four needed. At 6 Hz (secondary) four of five pass: supported.
- **H3 inconclusive:** at full torque and 25 rad/s the peak-matched knee costs ideal-motor policies 0, 11, 3 and -1 points, the walking-matched 1, -1, 2 and 1.
- **H4 inconclusive:** 3-200 Hz against ideal-motor training in the three combined systems: +24, +15, +25 points on average, with one or two of four pairs negative in each. At the 0.75 m/s bar it is supported (two of three systems), so it depends on the speed bar.
- **Retraining trigger met** in three cells (hips at 6 Hz, own worst group at 10 and at 6 Hz), in no combined system. Nothing starts: Michael was asked on 2026-12-28.

**Outputs (2026-12-28):** `docs/phase5/report/` (Phase 5 report, technical report over all phases), `docs/phase5/study_guide/`, `docs/phase5/videos/` (three example clips with start state 3000 fixed before rendering, one narrated summary with a synthetic voice and captions). No retraining.
