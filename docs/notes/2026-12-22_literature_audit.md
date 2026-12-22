# Literature-guided audit of our JAX SAC (D009), 2026-12-22

Sources:
- **[S]** Sabatini, Li, Hutter (ETH), *Bridging the Gap: Enabling SAC for High Performance Legged Locomotion*, arXiv:2605.24975 (May 2026).
- **[F]** Seo et al. (Amazon FAR), *Learning Sim-to-Real Humanoid Locomotion in 15 Minutes* (FastSAC), arXiv:2512.01996.
- **[R]** Raffin, *Getting SAC to Work on a Massive Parallel Simulator* (blog, Feb 2025).

Every claim about our code below was checked against `src/telos_sac/`. The diagnostics come from the existing `progress.csv` and `evals.csv` files; no new training was run. Nothing is running now, and no CPU run is active. The last SB3 13-h runs finished before Stage 2.

| Topic | Literature | Ours now | Status | Applies to Humanoid-v5? |
|---|---|---|---|---|
| Initial temperature α | S, F: α₀ = 0.001; R: 0.006 | α₀ = 1.0 (SB3) | **untested** | Low impact. Our α falls from 1.0 to 0.04 within the first ~40k steps (~150 vector steps), then stays at 0.01–0.03. The high-α phase is short. |
| Target entropy | F: 0 for locomotion; S: scaled (0.167 / 0.5 for humanoids) | −17 = −|A| (SB3) | **untested** | **Yes, and it ties to our saturation finding** (see note 1). |
| Exploration std | F: pre-tanh σ ≤ 1; S: init σ₀ = 0.15, clamp; R: initial exploration too broad | σ ≤ e² by default; cap σ ≤ 1 tested | **implemented, tested** (E019/E022) | Cap gives +9 to +14 points of survival on 3 seeds; no gain in passes. |
| Observation normalization | S and F: yes (running mean/std); R: used | **none** | **untested** | **Yes.** Our raw observations range from std 0.05 (cinert) to std 23 (actuator forces) and up to |x| = 3,300 (contact forces) (note 2). |
| Timeout bootstrapping | S: stores the true pre-reset s′ and bootstraps on timeout | Stores the true next obs, bootstraps on truncation, masks only on termination | **implemented** (correct since E004) | Nothing to do. |
| n-step returns | S: n = 5 | 1-step | untested | Possible, but changes the comparison with SB3 |
| γ | S, F: 0.97 | 0.99 (SB3) | untested | Changes the objective; comparing with SB3 gets harder. |
| Batch / UTD | S: batch 8192, ~8 samples replayed per transition; F: batch up to 8K; R: 512 grad steps per 2048 envs | batch 256, 1 update per transition (256 samples per transition) | untested at large batch | E027 says the update burst is **not** the main cause. Large-batch/low-UTD is the published fix for the env-count effect. |
| Action bounds | S, F, R: big PD-target action spaces need joint-limit-aware bounds | Torque control, tanh × 0.4 = the real actuator range | **not applicable** as published | Their problem is huge or unbounded bounds. Ours are tight and correct. Our saturation problem is pre-tanh mean drift instead. |
| Saturation fix | R: plot actions and narrow the bounds | pre-tanh penalty 1e-3 (original SAC) | **implemented, tested** (E025) | Helps on 1 seed. |
| Critic | F: LayerNorm, mean of 2 Qs (no clipped double Q), C51 | 2 Qs, min, no LayerNorm (hooks exist: `layer_norm`, `target_reduce`) | **untested** | Diagnostics show no critic instability (note 3), so lower priority. |
| Weight decay, Adam β₂ | F: wd 1e-3, β₂ 0.95 | none, 0.999 | untested | Minor |

## Notes from existing data

1. **The entropy target is met through saturation.**
   - In every run the policy entropy sits exactly at the target, −17.0, from ~40k steps onward.
   - The pre-tanh log σ settles at about −0.7 (σ ≈ 0.5). The Gaussian part of the entropy is then about +12 nats over 17 dimensions.
   - To reach −17, the tanh correction must contribute about −29 nats, or −1.7 per dimension. That means E[log(1 − tanh²u)] ≈ −1.7, which happens only when the pre-tanh actions sit far out on the flat part of tanh.
   - **So with target −|A| on a [−1, 1] squashed policy, the cheapest way to satisfy the entropy constraint is to push means into saturation.** That matches our 30–47% saturation and |μ| of 9–28.
   - FastSAC's target of 0 for locomotion removes most of that pressure.
   - SB3 uses the same −17 and saturates less (13–16%), so this is a contributing factor, not the whole story.
   - The penalty (E025) works against the same mechanism from the other side.
2. **No observation normalization.**
   - Humanoid-v5 observations, by group (random actions): qpos std 0.24, qvel 2.7, cinert 0.05, cvel 1.3, actuator forces 23 (max 120), contact forces 3 (max 353, |x| up to 3,300).
   - SB3 does not normalize either and works with 1 env. Both papers normalize, and FastSAC reports it as helpful.
3. **Critic and temperature look healthy.**
   - Q(s0)/Monte-Carlo return in the late window: 0.94–1.00 across all runs, so there is no overestimation blow-up.
   - q_mean stays at 520–570 in the late window. α stays at 0.01–0.03, with no collapse to zero and no runaway.
   - The late-training survival dips are therefore not from a diverging critic. They fit policy drift into saturation.

## Recommendation

**Stop investigating parallelism.** E027 and the three sources agree: vanilla SAC degrades with many envs. The published fixes are recipe changes, not something we need to diagnose further.

**Proposed pilot (needs Michael's go; ~1.5 GPU-h total, no full run):**
- Two 1M-step runs on seed 0 at 256 envs, starting from the E025 config (cap + penalty). Each changes one published element:
  - **P1: observation normalization** (running mean/std, as in S and F);
  - **P2: target entropy 0 and α₀ = 0.001** (as in F).
- ~40 min each. Compare 0.5–1M survival and saturation with E025's 82% and the baseline's 55% on the same seed. That window separated them clearly before.
- **Rule set beforehand:** a pilot is "worth a full run" if 0.5–1M survival ≥ 85% and saturation ≤ E025's. Otherwise drop it.

**Then conclude Phase 1:**
- Freeze the config: E025, plus whichever pilot passes.
- Run 3 seeds × 3M (~5 GPU-h; can run overnight).
- Validate once on the 100 reserved seeds, on CPU MuJoCo and MJX.
- Report it next to SB3 as the defensible nominal baseline. Keep SB3 as the reference, with its numbers documented.

**Not recommended now:** the FastSAC critic changes (LayerNorm, mean Q, C51), large batch, γ 0.97 and n-step. Each changes several things at once, makes the comparison with SB3 harder, and our critic diagnostics show no problem those changes would fix.
