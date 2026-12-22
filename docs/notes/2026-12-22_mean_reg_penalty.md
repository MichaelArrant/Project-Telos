# The pre-tanh regularization penalty (E025): exact formulation

Status: implemented in `src/telos_sac/sac.py` (`SACConfig.mean_reg`, CLI `--mean-reg`). Default 0 (off). E025 uses 1e-3.
Unit test: `tests/test_sac_math.py::test_mean_reg_adds_original_sac_penalty`.

## Where it comes from

Original SAC code: Haarnoja et al., https://github.com/haarnoja/sac, file `sac/distributions/gmm.py`. That file adds

    reg_loss = reg * 0.5 * mean(log_sigma^2) + reg * 0.5 * mean(mu^2),   with reg = 1e-3 by default

to the policy loss.

Stable-Baselines (v2) has the same term commented out ("not used for now"). SB3 does not have it. That is why our SB3-faithful SAC did not have it either.

## Policy

Our policy is a tanh-squashed diagonal Gaussian. For a state s:

    mu_phi(s), log_sigma_phi(s)  = actor network outputs, each in R^d (d = 17)
    log_sigma is clipped to [-20, log_std_max]           (log_std_max = 0 with the E019 cap)
    u = mu + sigma * eps,  eps ~ N(0, I)                 (pre-tanh sample)
    a = tanh(u) in (-1, 1)^d                             (env applies x0.4 -> joint command)

## Actor loss: before and after

SB3-style actor loss (unchanged), over a minibatch of B = 256 states:

    L_pi(phi) = (1/B) sum_b [ alpha * log pi(a_b | s_b) - min_i Q_i(s_b, a_b) ]

E025 actor loss:

    L_pi'(phi) = L_pi(phi) + lambda * 0.5 * [ (1/(B d)) sum_{b,j} mu_{b,j}^2  +  (1/(B d)) sum_{b,j} log_sigma_{b,j}^2 ]

with lambda = `mean_reg` = 1e-3.

- Both averages run over the batch and over the action dimensions (`jnp.mean`), as in `reduce_mean` in the original code.
- log_sigma is the value after clipping.

## Where it enters SAC

- **Actor update only.** The term adds to the actor's gradient.
  - The critic loss and the Bellman target are untouched.
  - The temperature (alpha) loss is untouched.
  - The term is not part of the reward, so it does not change what Q estimates.
- **Same step and timing as before.** The actor step still runs once per gradient update, uses the same Adam optimizer and the same learning rate.
- **No change to how actions are played.** It does not change the action scale or the deterministic action, which is still tanh(mu).

## Gradient

For one element:

    dL_reg / d mu_{b,j}        = lambda * mu_{b,j} / (B d)
    dL_reg / d log_sigma_{b,j} = lambda * log_sigma_{b,j} / (B d)

Each pre-tanh mean is pulled toward 0, and each log-std toward 0 (sigma toward 1). The pull grows linearly with the value.

## Why it should help locomotion (the hypothesis E025 tests)

1. **Saturated joints stop learning.**
   - The Q-gradient reaches mu only through the tanh: dQ/dmu = dQ/da * (1 - tanh(u)^2).
   - At |mu| = 3, the factor 1 - tanh^2 is about 0.01. At the |mu| = 9-28 we measured on some 256-env checkpoints (E024b), it is effectively 0.
   - Such a joint gets no learning signal from the critic, so it stays pinned at the bound. That gives bang-bang control.
2. **The penalty's gradient does not pass through the tanh.**
   - So it stays active exactly where the Q-gradient has vanished. It pulls mu back into the range where the critic can steer it again.
   - Where |mu| is small (~1), it is about 1e-3 times as strong and has negligible effect.
3. **Why this fits our measurements.**
   - SB3's policies leave the saturated regime by 3M steps (12-15%); ours stay at 34-48%.
   - Falls coincide with high saturation (E024).
   - If saturation is part of the cause, keeping the policy responsive should mean fewer falls and smoother commands, so less of the "vibrating" look.

## Side effects and caveats (stated before the result)

- **The log-sigma half also acts on exploration.**
  - With the std cap, log_sigma <= 0, so this half pushes sigma *up*, toward 1. That means slightly more exploration noise.
  - It is part of the original formulation, so E025 keeps it to avoid inventing a variant. It does mean E025 changes two things the original code ties together.
- **It is small in loss units.** Q is about 550 and the penalty is about 1e-3 * 0.5 * mu^2. So it matters only in directions where the Q-gradient is near 0, which is the intent.
  - If E025 shows no change in saturation, lambda = 1e-3 may simply be too weak for our reward scale. That would call for a coefficient check, not a verdict that the idea is wrong.
- **One seed.** One seed (seed 0) is compared against cap-only seed 0. A positive result needs more seeds before it is adopted.
- **It is a regularizer, not a fix for why the 256-env regime saturates.** It treats the symptom. The cause is investigated separately (parallelism question, D008).

## Pre-set decision rule (logged before the run)

Compared with cap-only s0 (`sac_jax_hum_lsmax0_s0`), E025 helps if all three hold:

- mean survival over 1.5-3M is above 80%;
- final-checkpoint saturation (E024 method, 10 dev seeds) is below 46%;
- at least 3 of the last 10 checkpoints pass on CPU.
