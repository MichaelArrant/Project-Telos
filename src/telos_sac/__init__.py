"""Telos SAC: a transparent Soft Actor-Critic in JAX for MJX environments.

See docs/plans/2026-12-21_jax_sac_plan.md. Modules:
  nets           actor / critic networks (plain JAX pytrees)
  distributions  tanh-squashed Gaussian, reparameterised sampling, log-prob correction
  replay         GPU ring replay buffer (terminated vs truncated stored separately)
  sac            config, losses, one gradient update (SB3 order), acting
  envs           vectorised envs with time limit + auto-reset that keeps the true final observation
  train          training loop, logging, evaluation
"""
