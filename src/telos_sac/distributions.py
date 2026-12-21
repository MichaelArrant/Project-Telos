"""Tanh-squashed diagonal Gaussian policy distribution.

Sampling (reparameterisation trick):
    u = mean + std * eps,   eps ~ N(0, I)       (differentiable in mean, std)
    a = tanh(u)                                   (in (-1, 1); env scaling happens outside)

Log-probability with the change-of-variables (tanh) correction:
    log pi(a) = log N(u; mean, std) - sum_i log(1 - tanh(u_i)^2)

The correction is computed in the numerically stable form
    log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)),
which is exact (no epsilon) and finite for any u. SB3 instead uses
log(1 - a^2 + 1e-6). The two agree closely unless |a| -> 1, but they are NOT the same objective:
SB3's epsilon caps the correction at log(1e-6) = -13.8 per action dimension, so a saturated
action (|u| large) gets a bounded log-prob, while the exact form keeps growing (~2|u|). That makes
SB3 penalise saturation less through the entropy term. `sb3_eps` selects SB3's form
(sb3_eps=1e-6) for like-for-like comparisons; sb3_eps=0 is the exact form. See EXPERIMENT_LOG E010.
"""
import jax
import jax.numpy as jnp

LOG_2PI = jnp.log(2.0 * jnp.pi)
LOG_2 = jnp.log(2.0)


def gaussian_log_prob_from_eps(eps, log_std):
    """log N(u; mean, std) when u = mean + std * eps (summed over action dims)."""
    return jnp.sum(-0.5 * eps ** 2 - log_std - 0.5 * LOG_2PI, axis=-1)


def tanh_log_det_jacobian(u, sb3_eps=0.0):
    """sum_i log(1 - tanh(u_i)^2). sb3_eps=0: exact stable form; >0: SB3's log(1 - a^2 + sb3_eps)."""
    if sb3_eps:
        return jnp.sum(jnp.log(1.0 - jnp.tanh(u) ** 2 + sb3_eps), axis=-1)
    return jnp.sum(2.0 * (LOG_2 - u - jax.nn.softplus(-2.0 * u)), axis=-1)


def sample_tanh_gaussian(mean, log_std, eps, sb3_eps=0.0):
    """Reparameterised sample. Returns (action in (-1,1), log_prob, pre-tanh u)."""
    u = mean + jnp.exp(log_std) * eps
    logp = gaussian_log_prob_from_eps(eps, log_std) - tanh_log_det_jacobian(u, sb3_eps)
    return jnp.tanh(u), logp, u


def log_prob_of_u(mean, log_std, u):
    """log pi(tanh(u)) for a given pre-tanh u (used by tests)."""
    eps = (u - mean) / jnp.exp(log_std)
    return gaussian_log_prob_from_eps(eps, log_std) - tanh_log_det_jacobian(u)
