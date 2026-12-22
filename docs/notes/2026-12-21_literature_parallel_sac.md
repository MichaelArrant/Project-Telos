# Literature check: SAC instability with massively parallel environments (2026-12-21)

**Why this note exists.** Stage 2 found our JAX SAC (256 MJX envs, SB3 settings) less stable late in training than single-env SB3 (E013 to E016). Michael asked whether others have hit this. Standing rule: search before going down rabbit holes.

## Short answer

Yes, this is known. Vanilla SAC with thousands of parallel envs is widely reported as unstable or hard to scale, and the published fixes are specific design changes rather than hyperparameter luck. No paper reports exactly our symptom (late-training swings at 256 envs with SB3 defaults), but the mechanisms they name match our setup.

## Findings

1. **FastSAC / "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes"** (Seo et al., arXiv:2512.01996, [html](https://arxiv.org/html/2512.01996v1)). The authors say a straightforward FastSAC "exhibited training instabilities". Fixes named in §2.1, with our current setting in brackets:
   - Max pre-tanh std 1.0 instead of the common e^2. They say e^2 with a *large initial temperature* "sometimes causes instability due to excessive exploration". [Ours: log-std clip [-20, 2], so std up to e^2, and α starts at 1.0. This is exactly the combination they flag.]
   - Initial α 0.001, auto-tuned. Target entropy 0 for locomotion. [Ours: α0 = 1.0, target −17.]
   - Joint-limit-aware action bounds. Unbounded or poorly bounded action spaces are cited (Raffin 2025) as a source of instability. [Ours: Gymnasium's ±0.4 torque box. Probably fine.]
   - LayerNorm, plus observation normalisation. [Ours: neither.]
   - Mean of the two Qs instead of clipped double-Q (min). They say CDQ is harmful with LayerNorm (Nauman et al. 2024). [Ours: min.]
   - C51 distributional critic. Batch up to 8K helps. More gradient steps per sim step help. Adam weight decay 0.001, β2 0.95. γ 0.97 for locomotion.
   - Ablations are on parallel envs, update steps, normalisation, γ and CDQ vs mean. The text names CDQ removal and LayerNorm as the main stabilisers but does not isolate the rest.
   - No reported seed or checkpoint variance.
2. **FastTD3** (Seo et al. 2025, [arXiv:2505.22642](https://arxiv.org/html/2505.22642v3)). With parallel sim plus large batches plus a distributional critic, training is stable. The authors attribute part of the gain to data diversity across envs and to the steadier critic signal from large batches. They ablate env count, batch size, distributional RL and CDQ.
3. **Parallel Q-Learning (PQL)** (Li et al., ICML 2023, [arXiv:2307.12983](https://arxiv.org/abs/2307.12983), [code](https://github.com/Improbable-AI/pql)).
   - With many envs a fixed-size buffer turns over fast, so the data becomes near on-policy. Their example: 10k envs with a 1M buffer refresh it every 100 steps.
   - They found DDPG outperformed SAC in massively parallel settings.
   - [Ours: 256 envs with a 1M buffer refresh it every ~3,900 vector steps, with the same transition count as SB3. Staleness per transition is similar, but each policy version contributes 256 transitions at once.]
4. **High update-to-data (UTD) and critic normalisation** ([Scaling Off-Policy RL / CrossQ + weight norm, arXiv:2502.07523](https://ar5iv.labs.arxiv.org/html/2502.07523); [SimbaV2, arXiv:2502.15280](https://www.arxiv.org/pdf/2502.15280); [dormant neurons, arXiv:2302.12902](https://arxiv.org/pdf/2302.12902)).
   - Instability and collapse at higher UTD are commonly tied to critic feature and weight-norm growth and to loss of plasticity.
   - Normalisation (LayerNorm, weight norm, hyperspherical norm) is the usual fix.
   - [Ours: UTD 1 overall, but applied in bursts of 256 updates on an unchanged buffer.]
5. **Broader context.** Recent papers note off-policy methods "have consistently failed to match PPO" in massively parallel settings unless specially tuned ([FastDSAC, arXiv:2606.31691](https://arxiv.org/abs/2606.31691); [NeurIPS 2026: Replay buffer distribution dynamics matter in massively parallel off-policy RL](https://neurips.cc/virtual/2026/164360)). The NeurIPS paper argues that parallelism changes how successive policies are represented in the buffer, which is our data-regime hypothesis.

## What this means for Telos

- Our leading hypothesis, the parallel data regime (E014), is supported by the literature as a real effect, not a bug.
- The literature points to **two cheap, evidence-backed setup checks** before any tuning:
  1. **Exploration bounds:** α0 1.0 with std up to e^2 is explicitly flagged as unstable at scale. This is the SB3 default, so it is a setup choice, not a FastSAC trick, but it is also the most directly cited cause.
  2. **Normalisation** (observations, then LayerNorm), which every scalable variant uses.
- Changes like CDQ→mean, C51, batch 8K and γ 0.97 are Stage 3 (FastSAC) material and wait for Michael's review.
- Caveat: the FastSAC paper uses a different robot, rewards and action space (PD targets). Its exact values should be tested, not copied (D003).

## Addendum, 2026-12-22 ~04:10: why a std cap might matter (after E019 seed 0)

- **Std growth in tanh-Gaussian SAC on humanoids.** [Entropy Regularizing Activation, arXiv:2510.08549](https://arxiv.org/pdf/2510.08549) reports that SAC's tanh-squashed Gaussian with a learned std can fail badly on humanoid-run and humanoid-walk. The learned std grows as the policy pushes actions toward the tanh boundary. A bounded alternative was much more stable.
  - This is the closest published match to E019 seed 0, where capping std at 1 lifted speed from 0.80 to 1.30 m/s.
- **The default bound.** SB3's `[-20, 2]` log-std clamp ([SB3 source](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/sac/policies.html)) is a numerical guard, not an exploration setting. FastSAC's §2.1 is the only source found that recommends tightening it (std ≤ 1) for stability at scale.
- **Not found:** a source tying the upper bound specifically to *parallel-env* instability. Why it would matter more at 256 envs than at 1 env remains our hypothesis.
