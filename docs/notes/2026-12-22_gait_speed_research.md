# 2026-12-22 — Why do our policies walk slower / fall more? Search, then CPU gait analysis (E024)

Michael asked for a web search first, then whatever analysis made sense. All of the analysis is CPU-only: the GPU is running E022/E023.

## What others report (search, 2026-12-22)

- **Raffin, "Getting SAC to work on a massive parallel simulator" (Part I and Part II)**
  - Links: https://araffin.github.io/post/sac-massive-sim and https://araffin.github.io/post/tune-sac-isaac-sim
  - In Isaac Sim, SAC's tanh-Gaussian failed when the action bounds were too wide. The fix was tight action bounds plus a low initial temperature (~0.006–0.01).
  - Tuned massively parallel SAC used a much *lower* replay ratio than 1 (≈0.03 with 1024 envs). Other settings: policy delay 8, γ ≈ 0.98, LayerNorm critic.
  - He notes that SAC's gaits look worse than PPO's ("keeps one leg up").
  - The posts are about quadrupeds, not MuJoCo Humanoid.
- **Chen et al., "Rethinking SAC in high-dimensional action spaces: the cost of ignoring distribution shift" (arXiv:2410.16739)**
  - The tanh squash shifts the action distribution's mode away from tanh(mean). The effect grows with action dimension.
  - Correcting for it improved HumanoidBench results.
  - Only the abstract was read.
- **"Unthrottling the tanh Jacobian in SAC" (arXiv:2609.09478)**
  - Reports that a related line of work found 46% of a trained SAC policy's samples in the saturated tanh region (|tanh'| < 0.05).
- **Original SAC code (haarnoja/sac, `sac/distributions/gmm.py`)**
  - The actor loss adds `reg*0.5*(mean(mu^2) + mean(log_sigma^2))` on the *pre-tanh* outputs, with `reg = 1e-3`.
  - Stable-Baselines (v2) has this commented out ("not used for now"). SB3 has no such term, so our SAC doesn't either.
- **ERA (arXiv:2510.08549, from the earlier addendum):** std growth in tanh-Gaussian SAC on humanoids.
- **Not found:** no source compares the gait speed of single-env and many-env SAC on MuJoCo Humanoid directly.

## E024: gait and reward breakdown of the final policies

Setup: `experiments/gait_analysis.py`, final checkpoints, dev seeds 1000–1009, deterministic play, CPU MuJoCo. Output: `results/stage2/gait/e024_gait.json`.

| policy | surv | speed | actions at bound | mean pre-tanh value (abs) | steps/s (debounced) | stride (m) | ctrl cost/step |
|---|---|---|---|---|---|---|---|
| JAX 256 s0 | 70% | 1.01 | 45% | 15.1 | 10.8 | 0.09 | 0.197 |
| JAX 256 s1 | 90% | 1.09 | 30% | 9.3 | 9.8 | 0.11 | 0.191 |
| JAX 256 s2 | 90% | 1.22 | 34% | 1.4 | 10.7 | 0.11 | 0.175 |
| cap s0 | 60% | 1.46 | 46% | 2.0 | 6.8 | 0.22 | 0.193 |
| cap s1 | 100% | 1.29 | 38% | 1.6 | 10.8 | 0.12 | 0.202 |
| SB3 s0 | 90% | 1.12 | 18% | 2.7 | 12.6 | 0.09 | 0.168 |
| SB3 s1 | 100% | 1.46 | 16% | 1.3 | 9.5 | 0.15 | 0.171 |

### Findings

1. **"Slower gait" is weaker than it looked.**
   - At the *final* checkpoint, SB3 s0 walks at 1.12 m/s, no faster than our seeds (1.01–1.22). The cap seeds reach 1.29–1.46 m/s.
   - The speed gap in the 1.5–3M window comes mostly from our runs reaching speed *later* in training, plus SB3 s1 being a fast seed (n = 2).
   - Gait features (step rate, stride, flight time, torso lean of 18–55°) vary by seed, and the two groups overlap. There is no consistent "different gait" between us and SB3.
   - Control cost is only ~0.03/step higher for us, against a forward reward of ~1.3–1.8/step. The reward trade-off (H1) is ruled out.
2. **Action saturation is the consistent difference (H2).**
   - Our final policies hold 30–47% of actions at the ±0.4 bound. SB3 holds 16–18%.
   - The biggest gaps are at the hips (hip_x, hip_z), the abdomen and the left knee.
   - Two of three baseline policies have pre-tanh means far past saturation (mean |mu| 9–15, against ~1–3 for SB3). At such values tanh' ≈ 0, so the actor gets almost no gradient for those joints and cannot fine-tune them.
3. **Falls coincide with saturation in every policy, SB3 included.**
   - Episodes that fell had a higher saturation fraction than survived episodes of the same policy (e.g. 0.53 vs 0.41, 0.64 vs 0.26, and SB3 s0 0.56 vs 0.13).
   - 7 of 12 falls happen within 1–3 s of the start.

## E024b: saturation over training

Setup: `experiments/saturation_vs_steps.py`, 5 dev seeds per checkpoint. Output: `results/stage2/gait/e024b_saturation_vs_steps.json`.

| run | 0.5M | 1M | 1.5M | 2M | 2.5M | 3M |
|---|---|---|---|---|---|---|
| JAX 256 s0/s1/s2 | 11/18/13% | 25/19/24% | 38/32/33% | 23/35/38% | 30/37/36% | **47/34/34%** |
| JAX 32 envs s0 | 14% | 11% | 22% | – | – | – |
| JAX 1 CPU env s0 | 15% | 21% | – | – | – | – |
| cap 256 s0/s1 | 23/22% | 24/23% | 41/33% | 32/38% | 33/32% | **48/38%** |
| SB3 s0/s1 | 16/12% | 20/10% | 39/23% | 30/29% | 24/36% | **12/15%** |

- Up to 1M, all setups look alike (10–25%).
- SB3 *also* saturates heavily around 1.5–2.5M, then **backs off to 12–15% by 3M**. Our 256-env runs never back off.
- The pre-tanh means of our runs blow up at some checkpoints (|mu| of 10–28 at 2–3M). SB3's never exceed ~2.2.
- The std cap does not prevent saturation: it bounds the noise, not the mean.
- Caveat: only 5 episodes per checkpoint, so these are noisy point estimates. The 3M contrast (34–48% vs 12–15%) holds on the 10-seed run above as well.

## Interpretation (working hypothesis)

- Late in training, SB3's policy refines itself out of the saturated, bang-bang regime. Ours does not, and some of its outputs run off to huge pre-tanh values where gradients vanish.
- That fits both symptoms: more falls (bang-bang control is brittle, especially in the start-up transient) and slower late progress.
- Why the 256-env regime does this is still open. Candidates from the literature are replay ratio and burst updates on correlated data (Raffin) and the tanh distribution shift (Chen et al.).

## Next step (decided; no approval needed under the 2026-12-22 autonomy rule)

**E025:** std cap + the original SAC pre-tanh regularization (`--mean-reg 1e-3`). Seed 0, 256 envs, 3M steps, ~1.6 GPU-h, queued after E023.
- The only change from cap s0 is `--mean-reg`.
- Unit test: `tests/test_sac_math.py::test_mean_reg_adds_original_sac_penalty`.

**Pre-set rule:** E025 helps if all three hold, compared with cap-only s0:
- survival over 1.5–3M beats 80%;
- the final-checkpoint saturation fraction (E024 method, 10 dev seeds) is below cap s0's 46%;
- passing late checkpoints are ≥ 3/10.
