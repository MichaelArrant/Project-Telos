"""Vanilla Soft Actor-Critic (Haarnoja et al. 2018, with automatic temperature), in JAX.

One gradient update follows the same order as Stable-Baselines3's SAC.train(), so the two can be
compared equation by equation:

  1. Sample a ~ pi(.|s) with the reparameterisation trick; keep log pi(a|s).
  2. Temperature:  alpha = exp(log_alpha)  (value BEFORE this step is used for the losses below)
                   L_alpha = -mean( log_alpha * stopgrad(log pi(a|s) + H_target) )
  3. Critic target (no gradient):
                   a' ~ pi(.|s'),  y = r + gamma * (1 - terminated) * ( min_i Q'_i(s', a') - alpha * log pi(a'|s') )
                   L_Q = 0.5 * sum_i mean( (Q_i(s, a) - y)^2 )
  4. Actor (uses the critic AFTER step 3's update, and the sample from step 1):
                   L_pi = mean( alpha * log pi(a|s) - min_i Q_i(s, a) )
  5. Polyak:       theta' <- tau * theta + (1 - tau) * theta'

Truncated transitions (time limit) bootstrap; terminated ones do not.

Hooks for later, one-at-a-time ablations (defaults = vanilla): layer_norm, target_reduce ("min"|"mean").
"""
from dataclasses import asdict, dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import optax

from . import nets
from .distributions import sample_tanh_gaussian


@dataclass(frozen=True)
class SACConfig:
    obs_dim: int
    act_dim: int
    hidden: tuple = (256, 256)
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4               # actor, critic and temperature (SB3 default: one lr for all)
    batch_size: int = 256
    init_alpha: float = 1.0         # SB3 "auto" starts at 1.0
    target_entropy: float | None = None  # None -> -act_dim (SB3 "auto")
    layer_norm: bool = False        # ablation hook (FastSAC uses LayerNorm)
    target_reduce: str = "min"      # ablation hook: "min" (clipped double Q) or "mean" (FastSAC)
    log_std_max: float = 2.0        # SB3 = 2 (std <= e^2); FastSAC caps pre-tanh std at 1 (log_std_max 0). Setup check E019
    mean_reg: float = 0.0           # original SAC (haarnoja/sac GMM): reg*0.5*(mean(mu^2)+mean(log_std^2)), reg=1e-3. SB3 = 0. E025
    logp_sb3_eps: float = 1e-6      # 1e-6 = SB3's log(1-a^2+1e-6) (vanilla baseline); 0 = exact form (ablation)

    @property
    def h_target(self):
        return -float(self.act_dim) if self.target_entropy is None else float(self.target_entropy)

    def to_dict(self):
        d = asdict(self)
        d["h_target_resolved"] = self.h_target
        return d


@jax.tree_util.register_dataclass
@dataclass
class TrainState:
    actor: Any
    critic: Any
    critic_target: Any
    log_alpha: Any
    actor_opt: Any
    critic_opt: Any
    alpha_opt: Any
    step: Any = field(default_factory=lambda: jnp.zeros((), jnp.int32))


def make_optimizer(cfg):
    # torch.optim.Adam defaults: betas (0.9, 0.999), eps 1e-8 -> same as optax.adam defaults
    return optax.adam(cfg.lr)


def init_state(cfg: SACConfig, key):
    ka, kc = jax.random.split(key)
    actor = nets.init_actor(ka, cfg.obs_dim, cfg.act_dim, cfg.hidden)
    critic = nets.init_critics(kc, cfg.obs_dim, cfg.act_dim, cfg.hidden)
    log_alpha = jnp.log(jnp.asarray(cfg.init_alpha, jnp.float32))
    opt = make_optimizer(cfg)
    return TrainState(actor=actor, critic=critic, critic_target=jax.tree.map(jnp.copy, critic),
                      log_alpha=log_alpha, actor_opt=opt.init(actor), critic_opt=opt.init(critic),
                      alpha_opt=opt.init(log_alpha))


# ------------------------------------------------------------------ losses (pure functions)
def reduce_q(q, how):
    return q.min(0) if how == "min" else q.mean(0)


def alpha_loss_fn(log_alpha, logp, h_target):
    return -jnp.mean(log_alpha * jax.lax.stop_gradient(logp + h_target))


def critic_target(cfg, actor, critic_target_params, alpha, batch, eps_next):
    mean, log_std = nets.actor_forward(actor, batch["next_obs"], cfg.layer_norm)
    a_next, logp_next, _ = sample_tanh_gaussian(mean, log_std, eps_next, cfg.logp_sb3_eps)
    q_next = reduce_q(nets.critics_forward(critic_target_params, batch["next_obs"], a_next, cfg.layer_norm),
                      cfg.target_reduce)
    soft_v = q_next - alpha * logp_next
    y = batch["rew"] + cfg.gamma * (1.0 - batch["terminated"]) * soft_v
    return jax.lax.stop_gradient(y)


def critic_loss_fn(critic, cfg, batch, y):
    q = nets.critics_forward(critic, batch["obs"], batch["act"], cfg.layer_norm)  # (2, B)
    loss = 0.5 * jnp.sum(jnp.mean((q - y[None]) ** 2, axis=1))
    return loss, q


def actor_loss_fn(actor, cfg, critic, alpha, obs, eps):
    mean, log_std = nets.actor_forward(actor, obs, cfg.layer_norm)
    a, logp, _ = sample_tanh_gaussian(mean, log_std, eps, cfg.logp_sb3_eps)
    q = reduce_q(nets.critics_forward(critic, obs, a, cfg.layer_norm), "min")  # actor always uses min (SB3)
    loss = jnp.mean(alpha * logp - q)
    if cfg.mean_reg > 0:  # trace-time branch: default graph unchanged
        loss = loss + cfg.mean_reg * 0.5 * (jnp.mean(mean ** 2) + jnp.mean(log_std ** 2))
    return loss, (logp, log_std, a)


def polyak(target, online, tau):
    return jax.tree.map(lambda t, o: tau * o + (1.0 - tau) * t, target, online)


def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree.leaves(tree)))


# ------------------------------------------------------------------ one update
def update(cfg: SACConfig, state: TrainState, batch, key):
    """One SAC gradient update. Returns (new_state, metrics). Pure; jit/scan friendly."""
    k_cur, k_next = jax.random.split(key)
    eps_cur = jax.random.normal(k_cur, batch["act"].shape)
    eps_next = jax.random.normal(k_next, batch["act"].shape)
    return update_with_noise(cfg, state, batch, eps_cur, eps_next)


def update_with_noise(cfg: SACConfig, state: TrainState, batch, eps_cur, eps_next, return_grads=False):
    """The update with explicit reparameterisation noise (lets tests compare against SB3 exactly)."""
    opt = make_optimizer(cfg)

    # 1. current-policy sample (with the actor as it is now)
    mean, log_std = nets.actor_forward(state.actor, batch["obs"], cfg.layer_norm)
    _, logp, _ = sample_tanh_gaussian(mean, log_std, eps_cur, cfg.logp_sb3_eps)

    # 2. temperature
    alpha = jnp.exp(state.log_alpha)
    a_loss, a_grad = jax.value_and_grad(alpha_loss_fn)(state.log_alpha, logp, cfg.h_target)
    a_upd, alpha_opt = opt.update(a_grad, state.alpha_opt, state.log_alpha)
    log_alpha = optax.apply_updates(state.log_alpha, a_upd)

    # 3. critic
    y = critic_target(cfg, state.actor, state.critic_target, alpha, batch, eps_next)
    (c_loss, q), c_grad = jax.value_and_grad(critic_loss_fn, has_aux=True)(state.critic, cfg, batch, y)
    c_upd, critic_opt = opt.update(c_grad, state.critic_opt, state.critic)
    critic = optax.apply_updates(state.critic, c_upd)

    # 4. actor (uses the updated critic, same noise as step 1)
    (p_loss, (logp_pi, log_std_pi, a_pi)), p_grad = jax.value_and_grad(actor_loss_fn, has_aux=True)(
        state.actor, cfg, critic, alpha, batch["obs"], eps_cur)
    p_upd, actor_opt = opt.update(p_grad, state.actor_opt, state.actor)
    actor = optax.apply_updates(state.actor, p_upd)

    # 5. target networks
    critic_target_params = polyak(state.critic_target, critic, cfg.tau)

    new = TrainState(actor=actor, critic=critic, critic_target=critic_target_params, log_alpha=log_alpha,
                     actor_opt=actor_opt, critic_opt=critic_opt, alpha_opt=alpha_opt, step=state.step + 1)
    metrics = {"critic_loss": c_loss, "actor_loss": p_loss, "alpha_loss": a_loss, "alpha": alpha,
               "entropy": -jnp.mean(logp_pi), "log_std_mean": jnp.mean(log_std_pi),
               "action_sat_frac": jnp.mean(jnp.abs(a_pi) > 0.99),
               "q_mean": jnp.mean(q), "q_min": jnp.min(q), "q_max": jnp.max(q), "target_mean": jnp.mean(y),
               "critic_grad_norm": global_norm(c_grad), "actor_grad_norm": global_norm(p_grad)}
    if return_grads:
        return new, metrics, {"alpha": a_grad, "critic": c_grad, "actor": p_grad, "target_y": y}
    return new, metrics


# ------------------------------------------------------------------ acting
def act(cfg, actor, obs, key=None, deterministic=False):
    """Action in (-1, 1). Deterministic = tanh(mean) (SB3 predict(deterministic=True))."""
    mean, log_std = nets.actor_forward(actor, obs, cfg.layer_norm)
    if deterministic:
        return jnp.tanh(mean)
    a, _, _ = sample_tanh_gaussian(mean, log_std, jax.random.normal(key, mean.shape))
    return a
