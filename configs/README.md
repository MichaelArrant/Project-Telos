# Configuration

- `phase1_frozen_baseline.json`: the exact configuration of the frozen Phase 1 baseline. It is a copy of `runs/sac_jax_hum_lsmax0_mreg_s0/config.json` (E025, the reference policy).
  - Our JAX SAC with SB3's hyperparameters: lr 3e-4, batch 256, τ 0.005, γ 0.99, automatic temperature with target entropy −17, networks 256×256.
  - 256 parallel MJX humanoids, 3M steps.
  - Pre-tanh std cap (`log_std_max` 0) and pre-tanh penalty (`mean_reg` 1e-3).

  Seeds 1 and 2 (E029) used the same settings with `--eval-every 500000 --ckpt-every 50000` and CPU evaluation alongside training; see `experiments/run_stage2_e029.sh`.

Every run's own complete settings are saved in `runs/<run>/config.json`.
