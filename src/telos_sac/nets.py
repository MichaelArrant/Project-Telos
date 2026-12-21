"""Actor and critic networks as plain JAX parameter pytrees.

Deliberately framework-free (no flax) so every operation is visible.
Layer weights are stored as W with shape (in, out): y = x @ W + b.
(PyTorch stores (out, in); tests transpose when loading into SB3.)

Initialisation matches PyTorch's nn.Linear default (what SB3 uses):
W, b ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
"""
import jax
import jax.numpy as jnp

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0  # SB3 values


def init_linear(key, n_in, n_out):
    kw, kb = jax.random.split(key)
    bound = 1.0 / jnp.sqrt(n_in)
    return {"W": jax.random.uniform(kw, (n_in, n_out), minval=-bound, maxval=bound),
            "b": jax.random.uniform(kb, (n_out,), minval=-bound, maxval=bound)}


def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [init_linear(k, a, b) for k, a, b in zip(keys, sizes[:-1], sizes[1:])]


def mlp(params, x, layer_norm=False):
    """ReLU MLP; no activation after the last layer. Optional LayerNorm (no affine) before ReLU."""
    for layer in params[:-1]:
        x = x @ layer["W"] + layer["b"]
        if layer_norm:
            mu = x.mean(-1, keepdims=True)
            x = (x - mu) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
        x = jax.nn.relu(x)
    return x @ params[-1]["W"] + params[-1]["b"]


# ---- actor: shared trunk, then separate mean and log-std heads (SB3 layout) ----
def init_actor(key, obs_dim, act_dim, hidden=(256, 256)):
    k1, k2, k3 = jax.random.split(key, 3)
    trunk = init_mlp(k1, (obs_dim, *hidden))  # all layers followed by ReLU
    return {"trunk": trunk, "mu": init_linear(k2, hidden[-1], act_dim),
            "log_std": init_linear(k3, hidden[-1], act_dim)}


def actor_forward(params, obs, layer_norm=False):
    """Returns (mean, log_std) of the pre-tanh Gaussian. log_std clipped like SB3."""
    h = obs
    for layer in params["trunk"]:
        h = h @ layer["W"] + layer["b"]
        if layer_norm:
            h = (h - h.mean(-1, keepdims=True)) / jnp.sqrt(h.var(-1, keepdims=True) + 1e-5)
        h = jax.nn.relu(h)
    mean = h @ params["mu"]["W"] + params["mu"]["b"]
    log_std = h @ params["log_std"]["W"] + params["log_std"]["b"]
    return mean, jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


# ---- critics: two independent Q networks on concat(obs, action) ----
def init_critics(key, obs_dim, act_dim, hidden=(256, 256), n=2):
    keys = jax.random.split(key, n)
    return [init_mlp(k, (obs_dim + act_dim, *hidden, 1)) for k in keys]


def critics_forward(params, obs, act, layer_norm=False):
    """Returns Q values with shape (n_critics, batch)."""
    x = jnp.concatenate([obs, act], -1)
    return jnp.stack([mlp(p, x, layer_norm)[..., 0] for p in params])
