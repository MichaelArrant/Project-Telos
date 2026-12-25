# Project Telos: Phase 1 report

**A nominal SAC walking baseline for the MuJoCo humanoid, from first script to frozen, validated policy.**

Dec 19–22, 2026. Covers every experiment from E001 to E030, the decisions along the way, every bug we hit and how it was fixed, and what Phase 2 starts from. The day-by-day detail, exact commands and raw numbers are in `docs/EXPERIMENT_LOG.md` (append-only), and compute is in `docs/COMPUTE_LOG.md`. This report is the readable summary of both.

## 1. Summary

- **Goal of Phase 1.** A reproducible soft actor-critic (SAC) policy that makes the stock Gymnasium Humanoid-v5 walk, with ideal actuators, before Phase 2 adds non-ideal actuator dynamics.
- **Result.** Our own SAC in JAX, training 256 humanoids in parallel on the GPU (MuJoCo MJX), with two small, literature-backed fixes. On 100 never-before-used start states, the three final policies survive **99%** of episodes on both simulators. Stable-Baselines3 (SB3) SAC, the standard reference, survives 97–98%. The policies walk at 0.8–1.2 m/s.
- **Speed.** About **1 hour per 3M-step run** on one RTX 2080 SUPER, against **13.4 hours** for SB3 on the CPU. That is about 13x faster per run.
- **What it took.** 30 experiments, about 23 GPU-hours and 31 CPU-hours. Seven decisions by Michael (D001–D011) and about 20 bugs or odd results, each logged with a failure analysis.
- **Limitations, documented rather than fixed.**
  - Ours is less steady during training than SB3: about 85% vs 95% late-training survival.
  - One of the three seeds walks slowly (0.8 m/s).
  - Every SAC policy, SB3 included, has a stiff, jittery gait.
  - Every policy falls once its actuators respond slower than about 10 Hz. That is the starting point for Phase 2. *(Note, 2026-12-24: this came from a preliminary filter, E028. Phase 2's verified model supersedes it: thresholds range from 7 to 17 Hz, and SB3 seed 1 survives 88% at 10 Hz.)*

![Our three final seeds and SB3 at the same moment of the same episode](../figures/four_policies_snapshot.png)

## 2. Goal and acceptance criteria

Phase 1 of the project outline asks for a competent nominal baseline before any actuator model is added. Michael confirmed the acceptance criteria on Dec 21 (D003):

1. 100% episode survival on the 10 fixed evaluation seeds.
2. Mean forward speed of at least 1 m/s.
3. Forward walking shown on video.
4. Reproducible across independent training seeds.
5. Comparable results on both simulators: GPU (MJX) and CPU (Gymnasium/MuJoCo).

He added three working rules that shaped everything below:

- Investigate differences from SB3 instead of tuning around them.
- Write every decision rule before the experiment runs.
- Report failed experiments as fully as successful ones.

Two further decisions set the scope:

- **D001 (Dec 20):** train on the GPU with MJX.
- **D002 (Dec 21):** SAC stays the main algorithm, because understanding SAC deeply is a goal of the project. PPO may only be a secondary comparison.

## 3. Setup

| Item | Value |
|---|---|
| Machine | Windows 10 PC, RTX 2080 SUPER (8 GB), WSL2 Ubuntu-22.04 for the GPU work |
| CPU stack | Python 3.11, Gymnasium 1.4.0, MuJoCo 4.2.0, Stable-Baselines3 2.9.2, PyTorch 2.16 |
| GPU stack | JAX 0.6.2 (CUDA 12), MuJoCo / MJX 3.17.0, our own SAC (`src/telos_sac/`) |
| Task | Gymnasium Humanoid-v5, unchanged: 348-dim observation, 17 torque actuators limited to ±0.4, 15 ms control step, 1,000-step (15 s) episodes |
| Reward | 5 per step for staying upright + 1.25 × forward speed − small control and contact costs |
| Evaluation | Deterministic policy (mean action), one episode per start seed. We report survival (no fall within 15 s), speed and return |
| Seeds | Dev seeds 1000–1009 for routine checks; 2000–2049 and 5000–5049 for diagnosis; 100 reserved seeds (`docs/VALIDATION_SEEDS.md`) used exactly once, for final validation |

**How the parallel training works.** MJX steps 256 copies of the humanoid at once on the GPU. Each step adds 256 transitions to the replay buffer, and the learner then does 256 SAC updates. That keeps one update per transition, the same ratio as SB3, but in bursts.

**Why 256 humanoids and not thousands.** MJX can step 8,000+ copies, but SAC at one update per transition is limited by the learner (about 1,000 updates per second). More copies would only add data the learner cannot use.

![The two kinds of parallelism we discussed: many humanoids in one run, or many runs](../figures/parallel_two_kinds.png)

## 4. Timeline

| Date | Experiments | What happened |
|---|---|---|
| Dec 19–20 | E001–E005 | Evaluation script and SB3 SAC reference on the CPU. 1M steps only shuffles (0.63 m/s); 3M steps walks (1.16 and 1.46 m/s), at 13.4 h per run |
| Dec 20–21 | E006–E009, D001 | Move to the GPU: MJX installed and benchmarked, Brax PPO smoke test, our own faithful MJX copy of Humanoid-v5 validated against the CPU |
| Dec 21 | E010–E012, D002, D003 | Our SAC in JAX: unit tests, update-by-update match with SB3, Pendulum. Three GPU-memory failures fixed at launch |
| Dec 21–22 | E013–E021, D004, D005 | Baseline on 3 seeds walks at 8x SB3's speed, but is less reliable late in training. Overnight queue of setup checks: env count, 1-env control, eval noise, std cap, MJX held-out |
| Dec 22 | E022–E027, D006–D008 | Combining fixes; saturation and falls; gait quality; burst size vs env count. New untouched validation seeds |
| Dec 22 | D009, D010, P1, P2, E028 | Literature audit (FastSAC, ETH, Raffin); two short pilots, both fail. First actuator-bandwidth test |
| Dec 22 | D011, E029, E030 | Frozen config on 2 more seeds with CPU evaluation; one-time validation on the 100 reserved seeds |

## 5. The CPU reference: SB3 SAC (E001–E005)

**Evaluation first (E001).** Before any training, the evaluation script was checked on three policies:

- Zero torque falls in 40 steps.
- Random torque falls in 20.
- A pretrained SAC expert from an earlier project survives every seed at 2.86 m/s.

Running the expert twice gave identical numbers, so the evaluation is deterministic.

**1M steps is too short (E003).** Stock SB3 SAC trained for 1M steps (3.5 h) learned to stand and shuffle, but not to walk:

- 0.63 m/s, and 1 of 10 seeds fell.
- About 90% of its return was the 5-per-step bonus for staying upright.
- The whole gap to the expert was in the forward-speed reward.

The published SB3 benchmark (about 1.2 m/s at 2M steps) agreed that this was a budget problem, not a bug.

**3M steps walks (E004, E005).** Two seeds of 3M steps, 13.4 h each, run side by side:

| SB3 seed | Final survival | Final speed | First checkpoint meeting the bar | Late checkpoints passing |
|---|---|---|---|---|
| 0 | 100% | 1.16 m/s | 1.65M | 8 of 10 |
| 1 | 100% | 1.46 m/s | 1.65M | 9 of 10 |

**Observations that mattered later:**

- **Quality swings between checkpoints, even for SB3.** One SB3 checkpoint dropped to 50% survival. So we judge runs by the final checkpoint and the spread of the last 10, never by the best one.
- **The critic's value is mostly the survival bonus.** About 500 of roughly 590 comes from the upright bonus. That explains why walking appears long after balance.
- **Same-seed SB3 runs are bit-for-bit reproducible on this machine.** E003 and E004 matched exactly for 1M steps.

## 6. Moving to the GPU: MJX (E006–E009)

Michael's goal was to run much more in parallel. SB3 runs one humanoid per process at about 80 steps per second. That fits five or six runs on this PC at most. MJX runs thousands of humanoids on the GPU.

**Benchmark (E006).** The stock humanoid model runs at 5,400 env steps/s with 256 copies and 18,400 with 8,192 copies.

**Bug 1: NaNs.** The first benchmark lost 35–39% of copies to NaN.

- Normalizing the quaternion did not help.
- Raising the contact solver from 1 to 4 iterations removed every NaN.
- **Cause:** the stock model has dense self-contacts that one Newton iteration cannot solve. Brax's humanoid gets away with 1 iteration only because it uses a reduced contact set.
- **Fix:** 4 iterations, 8 line-search steps, for every MJX run since.

**PPO smoke test (E007, E008).** Brax PPO on its own humanoid ran at 54,000 env steps/s. In 15 minutes it reached a fast skipping run of 4.4–4.6 m/s.

- That speed looked suspicious, so we rendered it and measured it independently (E009). It was a real, odd gait on Brax's different model.
- This was an infrastructure test only. After D002 it plays no part in the baseline.

**Our own MJX Humanoid-v5 (E009).** We re-implemented Humanoid-v5 on MJX: the same XML, observation, reward and termination. Then we validated it two ways:

- **Step by step against Gymnasium.** Observations, rewards and termination agree to float32 precision on every step.
- **Cross-simulator evaluation.** The pretrained expert, trained on the CPU, scores 100% / 2.88 m/s on MJX vs 100% / 2.86 m/s on the CPU.

**Bug 2: slow evaluation.** An MJX evaluation took 7–9 minutes, almost all of it JAX compilation. JAX's persistent compile cache later cut repeat compiles from about 190 s to 38 s.

![MJX throughput vs number of parallel humanoids](../figures/mjx_scaling.png)

## 7. Our SAC in JAX: built and verified (E010–E012)

SB3's SAC cannot use MJX, so we wrote SAC in JAX (`src/telos_sac/`). It follows SB3 equation for equation:

- networks 256×256;
- learning rate 3e-4, batch 256, τ 0.005, γ 0.99;
- automatic temperature α, with target entropy −17.

It was verified in three layers before any humanoid training.

1. **21 unit tests** (`tests/test_sac_math.py`). They cover the tanh-Gaussian log-probability, the Bellman target (including time-limit truncation, which must bootstrap), the temperature gradient, Polyak averaging, the replay buffer and the auto-reset.
2. **Update-by-update match with SB3.** The same weights, batches and noise were fed to both at humanoid size, for 3 updates.
   - **First result: fail.** Actor gradients differed by 2.6e-4.
   - **Cause:** a real difference in the objective, not a bug. SB3 computes the tanh correction as log(1 − a² + 1e-6). Near the ±0.4 torque limits that small constant caps the entropy penalty on saturated actions.
   - **Fix:** we adopted SB3's form by default, so the baseline is exactly SB3. After that every value and gradient matched to within 2e-5.
3. **Pendulum.** All 3 seeds solved it (return about −150) within 4k steps.

**Bugs found on the way:**

| Symptom | Cause | Fix |
|---|---|---|
| Same seed gives a different result on the GPU (Pendulum) | Non-deterministic GPU reductions | Deterministic XLA flag for small tests |
| Humanoid smoke test: every episode lasts 1 step, NaN reward (E011) | That same deterministic flag breaks MJX physics in this JAX version, even with no wrapper | Flag made opt-in and off for MJX. MJX runs are reproducible across seeds, not bit for bit |
| Out of GPU memory at launch (E012, ×2) | The 2.8 GB replay buffer was copied: first by the jitted chunk, then by a `lax.cond` | Buffer donation; replaced the conditional with `jnp.where` |
| "Donate the same buffer twice" (E012) | Two identical zero arrays shared one device buffer | Copy duplicated leaves before each chunk |

A Pendulum run gave identical numbers before and after these fixes. They changed memory use, not results.

![Setup checks: survival and speed during training for the check runs (E013, E014, E017, E019)](../figures/stage2_setup_checks.png)

## 8. First GPU baseline and the gap to SB3 (E013–E021)

**E013: three seeds, 256 humanoids, pure SB3 settings.**

- Each 3M-step run took about 1.6–1.7 h, 8x faster than SB3.
- All three seeds learned to walk at about 1 m/s.
- Late in training they were clearly **less reliable** than SB3: 2, 5 and 4 of the last 10 checkpoints passed, vs SB3's 8 and 9.

We treated this as a difference to explain, not something to tune away, and set up a series of controlled checks:

| Check | Question | Result |
|---|---|---|
| E016 | Are falls caused by evaluating the mean action? | No: bad checkpoints are bad both ways |
| E013 correction | Is our temperature α 3x lower than SB3's? | No: that compared different training steps. At matched steps α is within about 25% |
| E014 | Fewer parallel humanoids (32 vs 256)? | Survival 71% vs 43–54% (SB3 83–88%). Helps about halfway, one seed |
| E017 | Is it our code? Same learner, fed like SB3 (1 CPU env) | Learns like SB3, with return within 10%. **No code bug** |
| E020 | Is the gap evaluation noise? 50 new seeds per checkpoint | No: a real 17-point gap (78% vs 95%) |
| E015, E021 | Held-out seeds on CPU and MJX | The two simulators agree within 0.03 m/s. SB3 policies walk as well on MJX |

**Conclusion of this stage:**

- The code was correct, and so were both simulators.
- The gap came from the parallel data regime: 256 transitions from one policy version arrive at once, followed by 256 updates in a burst.
- The literature reports the same effect for vanilla SAC with many parallel environments (PQL; FastSAC, arXiv:2512.01996; Sabatini et al., ETH, arXiv:2605.24975).

![Survival during training: 32 vs 256 parallel humanoids](../figures/stage2_envcount_ab.png)

## 9. Closing most of the gap (E019, E022–E027)

Every change below was tested against a pass/fail rule written before the run.

| Exp. | Change | Late survival (1.5–3M) | Verdict |
|---|---|---|---|
| E013 | Baseline, 256 humanoids | 66 / 76 / 76% | – |
| E019, E022 | Cap the pre-tanh exploration noise at σ ≤ 1 (FastSAC) | 80 / 87 / 85% | Helps on survival on all 3 seeds (+9 to +14 points); rule failed on seed 2 by one checkpoint. Kept |
| E023 | Cap + 32 humanoids | 89% | Just short of the SB3 bar (94%); 2.7 h per run |
| E025 | Cap + pre-tanh penalty 1e-3 (original SAC paper) | 89% | Helps: saturation 46% → 20%, at 256-humanoid speed. **Frozen as the baseline** |
| E027 | 32 humanoids but updates in bursts of 256 | 67% (vs 71% / 46%) | Env count matters, not burst size (narrow, one seed) |

**Why these two fixes.**

- **The cap.** SB3 allows the exploration noise to grow to e² ≈ 7.4 before the tanh. With 256 humanoids, one bad update can then fill the buffer with near-random, saturated actions.
- **The penalty.** It comes from the original SAC paper, and SB3 leaves it out. It is a small cost on large pre-tanh means and log-stds, which keeps the policy from pinning actuators against their limits.

**Bug: E027 ran out of memory twice.**

- **First:** the GPU ran out because the replay buffer was carried through a nested scan, and XLA kept a second copy.
- **Second:** unrolling the loop instead got the process killed at 15.6 GB of host memory.
- **Fix:** the inner scan returns its transitions, and they are inserted into the buffer once per block. The chain script also hid the failure, because it logged the exit code of `date` instead of the trainer's. That was fixed too.

## 10. Falls, saturation and gait quality (E024, E026)

**Saturation.** The one consistent difference from SB3 was how often actions sit at the ±0.4 torque limit:

- Our 256-humanoid policies held 30–47% of actions at the limit, against 13–18% for SB3.
- Some had pre-tanh means of 10–28, where the tanh is completely flat.
- SB3 also saturates mid-training, but it backs off by 3M steps. Ours did not until the penalty was added.

**Cause or consequence?**

- **During a fall:** 63–95% of actuators are at their limit in every policy, including SB3's. That part is flailing.
- **Before a fall:** our falling episodes are already more saturated than the survivors 2 seconds before balance is lost (0.44 vs 0.38). So saturation leads the fall in time.
- **Intervention:** E025 lowered saturation and falls together. That supports saturation being partly a cause, on one seed.

**Gait quality.** The stiff, vibrating look in the videos is real and measurable. SB3 shares it:

- knees almost locked straight (2–8° bend);
- 73–92% of command energy above 5 Hz;
- feet switching contact 22–36 times per second.

It comes from SAC on the Humanoid-v5 reward, which has no smoothness term, not from our code. The literature agrees (CAPS, arXiv:2012.06644). Neither of our fixes changed it.

![Saturation around falls, aligned to fall onset](../figures/e026_saturation_aligned.png)

![Gait-quality measures for every policy](../figures/e026_gait_quality.png)

## 11. Literature audit and two pilots (D009, D010)

Michael asked for an audit against three sources: FastSAC (arXiv:2512.01996), Sabatini, Li and Hutter (ETH, arXiv:2605.24975), and Raffin's blog on SAC for massively parallel training. We mostly used existing data. The findings:

- **Already correct.** Timeouts bootstrap from the true next observation. The action bounds are the real torque limits, so the papers' "action bounds" fix does not apply to direct torque control.
- **Critic healthy.** Its estimates match Monte Carlo returns to within 0–6%.
- **Entropy.** Entropy sits exactly on its −17 target in every run, while the Gaussian part alone would be much higher. **Hypothesis:** the target is reached partly through saturation.

Two short pilots were approved (1M steps each, seed 0, on top of E025, 1.5 GPU-hour budget). Both failed their rule (at least 85% survival over 0.5–1M; E025 reached 82%):

| Pilot | Change | Survival 0.5–1M | Notes |
|---|---|---|---|
| P2 | Target entropy 0 + initial temperature 0.001 (FastSAC) | 36% | Saturation fell to 7%, but it walked worse. Lower saturation alone is not enough |
| P1 | Observation normalization (FastSAC, ETH) | 35% | Faster (0.8 m/s) but unstable. Probable cause: 13 inputs barely vary, and normalizing magnifies their noise up to 10⁵x (not tested) |

Per Michael's instruction, no untested combination was tried, and the search stopped there.

## 12. Final baseline and one-time validation (D011, E029, E030)

**Frozen configuration.**

- Our JAX SAC with SB3's settings, 256 humanoids, 3M steps.
- Pre-tanh noise capped at σ ≤ 1.
- Pre-tanh penalty 1e-3.

**Evaluation on the CPU, alongside training.** Moving evaluations off the GPU (they had taken 42% of every run) made each run 42% faster, 1.7 h → 1.0 h. The CPU and GPU evaluations of the same checkpoints agree: 91% vs 89% late survival on seed 0.

**Training seeds (dev seeds 1000–1009, CPU):**

| Run | Survival 1.5–3M | Speed 1.5–3M | Last-10 passes | Final checkpoint |
|---|---|---|---|---|
| Ours s0 | 91% | 1.07 m/s | 6/10 | 100%, 1.19 m/s |
| Ours s1 | 81% | 0.71 m/s | 2/10 | 100%, 0.79 m/s |
| Ours s2 | 83% | 0.89 m/s | 3/10 | 70%, 1.17 m/s |
| SB3 s0 / s1 | 95% / 94% | 1.19 / 1.27 m/s | 8/10, 9/10 | 100% |

**Final validation (100 reserved seeds, run once).** Final checkpoints only, picked before the run, on both simulators:

| Policy | Survival CPU | Survival MJX | Speed |
|---|---|---|---|
| Ours s0 (reference) | 100% | 99% | 1.20 m/s |
| Ours s1 | 100% | 100% | 0.82 m/s |
| Ours s2 | 96% | 97% | 1.19 m/s |
| SB3 s0 | 94% | 96% | 1.07–1.10 m/s |
| SB3 s1 | 100% | 100% | 1.46 m/s |

**Criteria status:**

1. **Survival:** met by s0 and s1 on the dev seeds; s2 is 70% on the dev seeds but 96–97% on the reserved seeds. That shows how noisy 10-episode checks are.
2. **Speed:** met by s0 and s2. s1 walks at 0.8 m/s.
3. **Video:** met. See `docs/phase1/videos/`.
4. **Reproducible:** all 3 seeds walk and survive at least 96% on unseen seeds.
5. **Both simulators:** met, within 1 point and 0.01 m/s.

**Recommendation:** accept as the Phase 1 baseline, with seed 0 as the reference policy.

![Survival during training: frozen baseline (3 seeds) vs SB3 (2 seeds)](../figures/phase1_survival_seeds.png)

![The reference policy walking, 8 frames 0.15 s apart](../figures/gait_filmstrip_seed0.png)

## 13. First look at Phase 2: actuator bandwidth (E028)

Using existing policies only (CPU, 41 s), we passed each torque command through a first-order low-pass filter. This is the simplest model of an actuator that cannot respond instantly.

**Result:** every policy, SB3 included, walks with 20 Hz actuators and falls at 6 Hz or slower, mostly within 3 seconds. Our baseline already falls at 10 Hz, while the best SB3 seed still survives 80% there.

The video `bandwidth_20hz_vs_6hz.mp4` shows the reference policy at 20 Hz (walks the full 15 s) next to 6 Hz (falls after 2.8 s). Nominal policies have no margin for slow actuators. That is the effect Phase 2 sets out to study and fix.

![Zero-shot survival of nominal policies under limited actuator bandwidth](../figures/phase1_bandwidth.png)

## 14. CPU vs GPU: what we tried, what worked, what didn't

| Approach | Time for 3M steps | What happened | Verdict |
|---|---|---|---|
| SB3 SAC on the CPU, 1 humanoid (E004, E005) | 13.4 h | Walks; steadiest training of everything we ran | Worked. Kept as the reference |
| Two SB3 runs at once on the CPU (E005) | 13.4 h each | Each run 18% slower, +67% total throughput; at most 5–6 runs fit on this PC | Worked, but does not scale |
| MJX with 1 contact-solver iteration (E006) | – | 35–39% of humanoids blow up to NaN | Did not work. 4 iterations fixed it |
| Brax PPO on MJX (E007, E008) | 52M steps in 15 min | Fast skipping run on Brax's own simplified humanoid | Worked as an infrastructure test; not used after D002 (SAC first) |
| Deterministic GPU mode for MJX (E011) | – | Breaks MJX physics (NaN on the first step) | Did not work. Left off for MJX |
| Our SAC on MJX, 256 humanoids, SB3 settings (E013) | 1.6–1.7 h | Walks on every seed, but less steady late in training (2–5 of 10 late checkpoints pass vs 8–9) | Partly worked. Became the starting point |
| Our SAC on 1 CPU humanoid, SB3's data regime (E017) | 1.9 h per 1M | Learns like SB3 | Worked. Proved the code is right |
| 32 humanoids instead of 256 (E014, E023) | 2.7 h | Steadier (89% late survival with the cap) | Helped, but 1.7x slower |
| 32 humanoids, updates in bursts of 256 (E027) | – | As steady as plain 32 | Showed env count matters, not burst size |
| Cap on exploration noise (E019, E022) | same | +9 to +14 points late survival on 3 seeds | Helped. Kept |
| Pre-tanh penalty (E025) | same | Saturation halved, falls down | Helped. Kept |
| Entropy target 0 + low starting temperature (P2) | – | Walked worse (36%) | Did not work |
| Observation normalization (P1) | – | Faster but unstable (35%) | Did not work as tried |
| Evaluations on the GPU during training | +42% time | Evaluation steps are slow on MJX | Replaced |
| Evaluations on the CPU, alongside training (E029) | 1.0 h | Identical results, 42% faster | Worked. Kept |
| Many runs at once on the GPU | – | Not tried: one GPU job at a time by rule, and one run already fills the learner | Idea for later |

## 15. Ideas to come back to

Each idea below was noticed during Phase 1 but deliberately left out to avoid open-ended tuning. None is tested.

1. **The remaining published SAC stability fixes** (FastSAC, ETH 2026): LayerNorm in the critics, the mean instead of the minimum of the two Q targets, a distributional (C51) critic, larger batches with more updates per step, and n-step returns. Goal: close the 85% vs 95% steadiness gap. Each is about 1 GPU-hour to screen.
2. **Observation normalization with a floor on the standard deviation,** or with the 13 near-constant inputs excluded. This would test P1's failure hypothesis.
3. **32 humanoids plus the penalty.** The two best partial fixes were never combined, per the rule against untested combinations.
4. **Learning-rate decay or an averaged policy** at the end of training, to make the last checkpoint less of a lottery.
5. **A smoothness term or action filter** (CAPS, arXiv:2012.06644) against the jittery gait. This changes the task, so it is Michael's call. It is probably important for Phase 2, because slow actuators cannot follow jitter.
6. **More seeds:** at least 5 of the frozen setup, and more SB3 seeds. The SB3 runs cost 13 h each, which is why Michael ruled out more of them for now (D009).
7. **Many independent runs at once on the GPU** (vectorized over seeds or actuator settings). This is useful for Phase 2 sweeps.
8. **A reduced contact set in MJX** (feet and floor only, as Brax does) for 2–3x speed. It changes the physics, so it would need re-validation.
9. **The exact tanh log-probability** instead of SB3's ε-version, as an ablation (E010).
10. **Upgrading the WSL Python** (3.10 caps JAX at 0.6.x). Newer JAX/MJX might also allow deterministic, bit-for-bit runs.

## 16. Debugging lessons

| # | Problem | Lesson |
|---|---|---|
| 1 | MJX NaNs at 1 solver iteration | Settings that work for Brax's simplified model do not transfer to the stock model. Validate the physics first |
| 2 | Brax PPO's 4.4 m/s looked impossible | Render and measure independently before trusting a metric |
| 3 | SB3 tanh-correction epsilon | "Matching returns" is not validation. Compare update by update |
| 4 | Deterministic GPU flag broke MJX | A correctness flag can itself be the bug. Test it on its own |
| 5 | Buffer copies and GPU memory (E012, E027) | In JAX, large state must be donated and kept out of conditionals and nested scans |
| 6 | Masked exit code in a chain script | Capture `$?` immediately, or a failure is logged as success |
| 7 | "α 3x lower than SB3" | Compare at matched training steps |
| 8 | Evaluations took 42% of every run | Move evaluation to the CPU, alongside training. It is free and identical |
| 9 | Cost of transport 100x too small (E026) | Units and joint order must be checked against a hand calculation |
| 10 | Pass counts flip on one episode | 10-seed pass/fail is noisy. Report survival over 50–100 episodes alongside it |
| 11 | The agent session stalled for 5.5 h (Dec 21) | Long jobs run detached, with a keepalive and heartbeat, never tied to the chat session |

## 17. Limitations and open questions

- **Less steady during training than SB3.** The published fixes we did not try are LayerNorm critics, mean-of-Q targets, a distributional critic, large batches and n-step returns. A run stopped at an arbitrary step is less likely to give a good policy. Mitigation for Phase 2: evaluate every 50k steps on the CPU and keep the final checkpoint plus the spread of the last 10.
- **Seed 1 walks slowly** (0.8 m/s). The forward reward is only a small part of the return, so some seeds settle for a slow gait.
- **Stiff, jittery gait in every SAC policy.** This matters for Phase 2: high-frequency commands are exactly what a slow actuator cannot follow. Adding a smoothness term would change the task, so it is Michael's call.
- **Few seeds.** 3 seeds of ours and 2 of SB3 (13 h per CPU run).
- **Reserved seeds are now used.** Phase 2's final validation will need a fresh untouched set (rule 4 in `docs/VALIDATION_SEEDS.md`).
- **Two MuJoCo versions.** The CPU uses 4.2.0 and WSL uses 3.17.0. The cross-simulator results show no practical effect.

## 18. Compute

| Block | Time |
|---|---|
| SB3 reference (E003–E005) | 3.5 h + 2 × 13.4 h (run in parallel) |
| GPU setup, benchmarks, PPO smoke tests (E006–E011) | about 2 h |
| JAX SAC training runs (E013–E029, pilots) | about 22 GPU-hours |
| Evaluations and analysis (CPU) | about 3 h |
| Final validation (E030) | 0.6 h |

Per-run detail is in `docs/COMPUTE_LOG.md`. No run used more than half of the 8 GB of GPU memory after the E012 fixes. CPU, GPU and memory were monitored during the D010 work, and the jobs never competed for resources.

## 19. Where everything is

- **This report:** `docs/phase1/report/` (Markdown and PDF).
- **Pictures:** `docs/phase1/figures/` (all Phase 1 figures and stills).
- **Videos:** `docs/phase1/videos/`:
  - `four_policies_side_by_side.mp4`
  - `seed0_closeup.mp4`
  - `bandwidth_20hz_vs_6hz.mp4`
  - three earlier GIFs (SB3, Brax PPO, first JAX run).
- **Logs:**
  - `docs/EXPERIMENT_LOG.md` (every experiment, command and failure analysis);
  - `docs/COMPUTE_LOG.md`;
  - `docs/notes/` (literature and analysis notes).
- **Code:**
  - `src/telos_sac/` (SAC and training);
  - `experiments/` (evaluation, MJX env, analysis, media);
  - `tests/` (21 tests).
- **Raw data index:** `docs/phase1/raw_data/` (README plus Excel-ready CSV summaries of every run and evaluation, and an inventory of every raw file and whether it is in git).
- **Results:** `results/stage2/` (all evaluations, including `validation/` for E030).
- **Run data:** `runs/<run>/`: config, training log, evaluations and run summary for every run, all in git.
- **Checkpoints:** the final policy of every run is in git. The intermediate 50k-step checkpoints (about 1.6 GB) and full training states are on this PC only, in `runs/<run>/checkpoints/`.
- **Reference policy:** `runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl`.

## 20. What Phase 2 starts from

- A frozen, validated nominal policy (seed 0), plus two more seeds, a verified simulator on both backends, and a 1-hour training loop.
- A working actuator-model hook (first-order lag) and a first measurement: the nominal baselines tolerate 20 Hz but not 6–10 Hz.
- Open choices for Michael:
  - Which actuator models to study first (bandwidth, delay, saturation, backlash).
  - Whether to train with the actuator model in the loop, randomize it, or adapt to it.
  - Whether a smoothness term belongs in the reward.
