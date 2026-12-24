# Project Telos: Phase 2 plan (draft for review)

Hi ChatGPT. This is a proposed plan for Phase 2 of Project Telos, drafted by Claude at Michael's direction, for you to review with Michael. Please challenge anything that looks wrong, risky or unnecessary. The open questions are at the end.

## Where we are (Phase 1, done)

- **Task:** stock Gymnasium Humanoid-v5 (17 torque actuators, ±0.4, 15 ms control step, 15 s episodes), unchanged.
- **Baseline:** our own SAC in JAX, matched to Stable-Baselines3 update by update. It trains 256 humanoids in parallel on MuJoCo MJX (RTX 2080 SUPER, 8 GB), about 1 GPU-hour per 3M-step run, with two small fixes:
  - pre-tanh std cap σ ≤ 1;
  - pre-tanh penalty 1e-3.

  3 seeds are frozen. The reference policy is seed 0.
- **Validation:** 100 never-used start states, run once. Ours survives 99% on both the CPU (MuJoCo) and GPU (MJX) simulators, SB3 97–98%. Speed is 0.8–1.2 m/s.
- **Limitations:**
  - Training is less steady than SB3's.
  - One seed walks slowly.
  - Every SAC policy, SB3 included, has a stiff, jittery gait: 73–92% of command energy is above 5 Hz.
- **First Phase 2 signal (E028).** We put a first-order low-pass filter on the torque commands of existing policies, a zero-shot test with no retraining. Every policy, SB3 included, walks at 20 Hz and falls at 6 Hz or slower, mostly within 3 s. Our baseline already fails at 10 Hz. That test used 20 seeds, a backward-Euler filter at the 15 ms control rate, and a quick script; it is not yet a verified model.

## Phase 2 goal (outline objective O2, hypothesis H1)

Introduce a **verified** actuator-bandwidth model. Then measure **how** and **why** nominally trained walking degrades as actuators slow.

Phase 2 is mostly measurement, not training. Training under the constraint is Phase 3, except for one small feasibility check (2D below) that needs a decision.

## Stage 2A: build and verify the actuator model (no training, about half a day)

**Model.** A first-order lag per actuator:

  τ·ȧ = u − a,  τ = 1 / (2π·f_c)

- u is the policy's command, a is the activation the robot actually receives, and f_c is the −3 dB bandwidth.
- f_c = ∞ is today's ideal actuator.

**Proposed implementation choices (please review):**
1. **Apply the filter at the physics rate (3 ms), not the control rate (15 ms).** The command is held for the 5 substeps and a evolves continuously inside them, as a real motor would. Use the **exact zero-order-hold discretization**, a ← a + (1 − e^(−dt/τ))(u − a), instead of E028's backward Euler.
2. **Implement it identically in both simulators.** That means a Gymnasium wrapper on the CPU and the same code inside our MJX environment. Our MJX environment is a faithful re-implementation of Humanoid-v5 (validated to float32 precision), so the filter goes into its step function.
3. **Cross-check against MuJoCo's own actuator dynamics.** MuJoCo has a built-in first-order filter (`dyntype="filterexact"`, `dynprm=τ`). We would use it as an independent check, not as the main implementation, so that we control and log the state.
4. **Observation unchanged for the nominal policies.** They were trained without the filter. Humanoid-v5's observation already contains `qfrc_actuator`, the applied torque, so the policy indirectly sees the lagged force. Adding the filter state to the observation is a Phase 3 design question.
5. **Logging.** Record command u, activation a, joint torque, joint position and velocity, and foot contacts separately, as the outline asks.

**Verification tests, each with a pass criterion set beforehand:**
- **Step response:** matches 1 − e^(−t/τ) to 1e-6 at f_c = 2, 6, 20 Hz.
- **Frequency response:** with a sine sweep, the −3 dB point falls within 1% of f_c, and the phase is −45° at f_c.
- **f_c = ∞ reproduces the nominal environment** bit for bit, so Phase 1 numbers stay valid.
- **The wrapper agrees with MuJoCo's native filter:** trajectory differences under 1e-5 over 100 steps.
- **CPU vs MJX agree under the filter:** on 50 seeds at 3 cutoffs, survival within 5 points and speed within 0.05 m/s.
- **Reset:** a starts at 0 each episode. This assumption is to be reviewed: starting at the first command is the alternative.

**Compute:** CPU and a few minutes of GPU.

## Stage 2B: degradation curve (zero-shot evaluation, CPU, about 1 hour)

- **Policies:**
  - our 3 frozen seeds;
  - the 2 SB3 seeds;
  - the original Phase 1 baseline without the fixes (seed 0), to see whether the fixes changed robustness.
- **Cutoffs:** ∞, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 Hz. That is 13 levels, denser where things break (6–20 Hz).
- **Seeds:** 50 development start states per cell. That is 6 × 13 × 50 = 3,900 episodes, about 5–10 min on 4 CPU workers (E028 ran 800 episodes in 41 s).
- **Metrics:**
  - survival and time-to-fall;
  - speed and distance;
  - command-vs-activation tracking error;
  - saturation of command and of activation;
  - cost of transport;
  - gait measures (knee bend, contact switching, share of command energy above f_c).
- **Headline number:** f_c50, the cutoff at which survival drops to 50%, per policy, with bootstrap 95% confidence intervals.
- **Cross-check on MJX:** 3 cutoffs (20, 10, 6 Hz) × 6 policies × 50 seeds, about 1 GPU-hour.
- **Optional, cheap, outline extensions:**
  - **Pure delay sweep** (0–60 ms) for comparison with bandwidth: about 5 min CPU.
  - **Per-joint-group sensitivity:** filter only hips, knees, ankles, abdomen or arms at 6 Hz to find which joints need fast actuation. About 10 min CPU.

## Stage 2C: why it fails (CPU analysis, about half a day)

We will use the same method as Phase 1's fall analysis (E026): align episodes at fall onset and compare against survivors.

**Hypotheses, each with a test:**
1. **Jitter cannot be tracked.** The policies' high-frequency commands get filtered out, and the resulting phase lag destabilizes balance. Tests:
   - Correlate each policy's share of command energy above f_c with its f_c50.
   - Look at the activation spectrum just before falls.
2. **Attenuated corrective torques.** Stabilizing reactions (e.g., ankle or hip corrections after a disturbance) arrive too late or too small. Test: tracking error per joint group in the 1–2 s before falls, against survivors.
3. **Saturation interaction.** Commands pinned at ±0.4 combined with lag lose control authority. Test: command saturation vs activation saturation around falls.
4. **Start-up falls vs mid-walk falls.** Phase 1 found two kinds. Test: whether the lag hits the gait start-up phase (first 2 s) or steady walking.

**No-training intervention (diagnostic only, not a fix):** low-pass the policy's commands before the actuator filter, at a range of cutoffs. If pre-smoothing a nominal policy's own commands also breaks it, that implicates hypothesis 1.

## Stage 2D: feasibility check (DECISION NEEDED, about 3–6 GPU-hours)

**Question:** is walking with slow actuators learnable at all with our SAC, or is the task physically infeasible below some bandwidth? This separates "nominal policies are not adapted" from "nobody could walk like this", and gives Phase 3 an upper bound.

**Proposal:**
- Train the frozen baseline config **with** a fixed filter in the loop at f_c = 10, 6 and 3 Hz.
- 1 seed each, 3M steps, about 1 GPU-hour each, so 3 GPU-hours. A second seed for any surprising result adds 3 more.
- Observation unchanged, to stay minimal.

**Caveat:** this is "training under constraints", which overlaps Phase 3. It could be moved there.

## Compute and schedule

| Stage | GPU | CPU | Calendar |
|---|---|---|---|
| 2A model + verification | < 0.2 h | ~1 h | half a day |
| 2B degradation curve (+ optional delay and per-joint) | ~1 h (MJX check) | ~0.5 h | half a day |
| 2C failure analysis | 0 | ~0.5 h | half a day |
| 2D feasibility training (if approved) | 3–6 h | evaluation runs alongside | 1 night |
| **Total** | **~1–7 GPU-hours** | **~2 CPU-hours** | **~2 days** |

All runs follow the Phase 1 rules:
- GPU jobs one at a time;
- every decision rule written before the run;
- failures reported in full;
- everything logged with compute time.

## Rules and validation

- **Development seeds** for all sweeps.
- **A new untouched validation set** (100 start states, new generator seed). The Phase 1 set has been used. It is used once, at the end of Phase 2, for the final degradation numbers of the frozen policies.
- **Reward:** the Humanoid-v5 reward stays unchanged. Adding a smoothness term would change the task, and the jitter is part of what Phase 2 measures. Michael's decision.

## Deliverables (same structure as Phase 1)

- Phase 2 report (PDF and Markdown).
- The verified actuator model with its tests.
- Degradation curves with confidence intervals, and f_c50 per policy.
- Failure analysis.
- Videos at several bandwidths.
- Raw-data index.
- Recommendation for Phase 3.

## Open questions for review

1. **Where the filter acts:** physics rate (3 ms) with exact discretization, or control rate (15 ms)? We propose the physics rate.
2. **Filter start state:** a = 0 at reset, or a = first command?
3. **What the filter acts on:** the 0.4-scaled command, so torque = gear × a, the same as MuJoCo's activation. We propose that. Should anything model torque limits separately from bandwidth?
4. **Stage 2D:** in Phase 2 or Phase 3? At which cutoffs?
5. **Extensions:** run the cheap optional delay and per-joint-group sweeps now, or keep strictly to bandwidth as the outline's core?
6. **Is 50 seeds per cell enough** for f_c50 confidence intervals, or should we use 100 for the cells near the drop?
7. **Anything missing** for testing H1, "nominally trained policies lose stability or forward progress as actuator response slows"?
