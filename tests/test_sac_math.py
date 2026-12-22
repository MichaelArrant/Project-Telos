"""Numerical tests of every SAC building block against hand-worked / closed-form values.

Run in the WSL venv:  cd /mnt/c/Users/Michael/Project-Telos && ~/telos-mjx/bin/python -m pytest -q tests
The reference comparison against Stable-Baselines3 itself is tests/reference/ (two-step, see README there).
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
jax.config.update("jax_enable_x64", True)  # tests run in float64 so tolerances measure maths, not rounding

from telos_sac import envs, nets, replay  # noqa: E402
from telos_sac.distributions import (log_prob_of_u, sample_tanh_gaussian,  # noqa: E402
                                     tanh_log_det_jacobian)
from telos_sac.sac import (SACConfig, alpha_loss_fn, critic_target, init_state, make_optimizer,  # noqa: E402
                           polyak, update)


# ------------------------------------------------------------------ distribution
def test_tanh_correction_stable_form_matches_naive():
    u = jnp.linspace(-6, 6, 1001)[:, None]
    naive = jnp.log(1 - jnp.tanh(u) ** 2)[:, 0]
    assert jnp.max(jnp.abs(tanh_log_det_jacobian(u) - naive)) < 1e-9


def test_tanh_correction_finite_where_naive_fails():
    u = jnp.array([[30.0], [-30.0]])  # tanh(u)^2 rounds to 1 -> naive log(0) = -inf
    assert jnp.all(jnp.isfinite(tanh_log_det_jacobian(u)))
    assert jnp.allclose(tanh_log_det_jacobian(u), 2 * (jnp.log(2.0) - 30.0), atol=1e-9)


@pytest.mark.parametrize("mean,log_std", [(0.0, 0.0), (0.7, -1.0), (-1.5, 0.5), (2.0, -2.0)])
def test_squashed_density_integrates_to_one(mean, log_std):
    # integrate pi(a) over a in (-1, 1) via u = atanh(a): da = (1 - tanh^2 u) du
    u = jnp.linspace(-25, 25, 400_001)[:, None]
    logp = log_prob_of_u(jnp.array([mean]), jnp.array([log_std]), u)
    da_du = 1 - jnp.tanh(u[:, 0]) ** 2
    total = jnp.trapezoid(jnp.exp(logp) * da_du, u[:, 0])
    assert abs(float(total) - 1.0) < 1e-6


def test_log_prob_matches_scipy_change_of_variables():
    rng = np.random.default_rng(0)
    mean, log_std, eps = rng.normal(size=(3, 64, 4))
    log_std = np.clip(log_std, -2, 1)
    a, logp, u = sample_tanh_gaussian(jnp.array(mean), jnp.array(log_std), jnp.array(eps))
    ref = (stats.norm.logpdf(np.asarray(u), mean, np.exp(log_std)) - np.log(1 - np.tanh(np.asarray(u)) ** 2)).sum(-1)
    assert np.max(np.abs(np.asarray(logp) - ref)) < 1e-8
    assert np.all(np.abs(np.asarray(a)) < 1)


def test_reparameterisation_gradient_matches_finite_differences():
    eps = jax.random.normal(jax.random.PRNGKey(1), (32, 3))

    def f(mean, log_std):
        a, logp, _ = sample_tanh_gaussian(mean, log_std, eps)
        return jnp.mean(a ** 2) + 0.1 * jnp.mean(logp)

    mean, log_std = jnp.array([0.3, -0.2, 0.9]), jnp.array([-0.5, 0.1, -1.2])
    g_mean, g_ls = jax.grad(f, argnums=(0, 1))(mean, log_std)
    h = 1e-6
    for i in range(3):
        e = jnp.zeros(3).at[i].set(h)
        fd_m = (f(mean + e, log_std) - f(mean - e, log_std)) / (2 * h)
        fd_s = (f(mean, log_std + e) - f(mean, log_std - e)) / (2 * h)
        assert abs(g_mean[i] - fd_m) < 1e-6 * max(1, abs(fd_m))
        assert abs(g_ls[i] - fd_s) < 1e-6 * max(1, abs(fd_s))


def test_actor_log_std_clipped_like_sb3():
    p = nets.init_actor(jax.random.PRNGKey(0), 4, 2, (8,))
    p["log_std"]["b"] = jnp.array([100.0, -100.0])
    _, log_std = nets.actor_forward(p, jnp.zeros((1, 4)))
    assert jnp.allclose(log_std, jnp.array([[2.0, -20.0]]))


# ------------------------------------------------------------------ critic target
def _constant_nets(cfg, q1, q2, mean, log_std):
    st = init_state(cfg, jax.random.PRNGKey(0))
    tgt = st.critic_target
    for p, c in zip(tgt, (q1, q2)):
        p[-1]["W"] = jnp.zeros_like(p[-1]["W"])
        p[-1]["b"] = jnp.array([c])
    actor = st.actor
    actor["mu"]["W"] = jnp.zeros_like(actor["mu"]["W"])
    actor["mu"]["b"] = jnp.full(cfg.act_dim, mean)
    actor["log_std"]["W"] = jnp.zeros_like(actor["log_std"]["W"])
    actor["log_std"]["b"] = jnp.full(cfg.act_dim, log_std)
    return actor, tgt


def test_bellman_target_hand_worked():
    """Three transitions: normal, terminated (no bootstrap), truncated (bootstraps)."""
    cfg = SACConfig(obs_dim=3, act_dim=2, hidden=(4, 4), gamma=0.9, logp_sb3_eps=0.0)
    actor, tgt = _constant_nets(cfg, q1=5.0, q2=3.0, mean=0.2, log_std=np.log(0.5))
    eps = jnp.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]])
    batch = {"next_obs": jnp.ones((3, 3)), "rew": jnp.array([1.0, 2.0, -1.0]),
             "terminated": jnp.array([0.0, 1.0, 0.0]), "truncated": jnp.array([0.0, 0.0, 1.0])}
    alpha = 0.2
    y = critic_target(cfg, actor, tgt, alpha, batch, eps)
    # by hand: u = 0.2 + 0.5*eps ; log pi = sum(logN(u;0.2,0.5)) - sum(log(1 - tanh(u)^2))
    u = 0.2 + 0.5 * np.asarray(eps)
    logp = (stats.norm.logpdf(u, 0.2, 0.5) - np.log(1 - np.tanh(u) ** 2)).sum(1)
    soft_v = min(5.0, 3.0) - alpha * logp
    expected = np.array([1.0 + 0.9 * soft_v[0], 2.0, -1.0 + 0.9 * soft_v[2]])
    assert np.max(np.abs(np.asarray(y) - expected)) < 1e-10


def test_mean_target_reduce_hook():
    cfg = SACConfig(obs_dim=3, act_dim=2, hidden=(4, 4), gamma=0.9, target_reduce="mean")
    actor, tgt = _constant_nets(cfg, q1=5.0, q2=3.0, mean=0.0, log_std=0.0)
    batch = {"next_obs": jnp.ones((1, 3)), "rew": jnp.zeros(1), "terminated": jnp.zeros(1)}
    y0 = critic_target(cfg, actor, tgt, 0.0, batch, jnp.zeros((1, 2)))
    assert abs(float(y0[0]) - 0.9 * 4.0) < 1e-12


# ------------------------------------------------------------------ temperature
@pytest.mark.parametrize("entropy,expect_alpha_up", [(-30.0, True), (5.0, False)])
def test_temperature_moves_toward_target_entropy(entropy, expect_alpha_up):
    """Target H = -17. Entropy below target -> alpha must rise (more exploration); above -> fall."""
    cfg = SACConfig(obs_dim=1, act_dim=17)
    logp = jnp.full(256, -entropy)
    log_alpha = jnp.array(0.0)
    g = jax.grad(alpha_loss_fn)(log_alpha, logp, cfg.h_target)
    assert abs(float(g) + (-entropy + cfg.h_target)) < 1e-12  # analytic: dL/dlog_alpha = -(logp + H)
    opt = make_optimizer(cfg)
    upd, _ = opt.update(g, opt.init(log_alpha), log_alpha)
    assert (float(upd) > 0) == expect_alpha_up


# ------------------------------------------------------------------ Polyak
def test_polyak_closed_form():
    tau, k = 0.005, 200
    t = {"w": jnp.array([10.0, -4.0])}
    o = {"w": jnp.array([1.0, 2.0])}
    for _ in range(k):
        t = polyak(t, o, tau)
    expected = o["w"] + (jnp.array([10.0, -4.0]) - o["w"]) * (1 - tau) ** k
    assert jnp.max(jnp.abs(t["w"] - expected)) < 1e-12


# ------------------------------------------------------------------ replay buffer
def test_replay_wraparound_and_flags():
    buf = replay.init_buffer(5, 2, 1)
    for i in range(3):  # 3 inserts of 2 -> 6 > capacity 5
        n = jnp.arange(2) + 2 * i
        buf = replay.add_batch(buf, jnp.stack([n, n], 1) * 1.0, n[:, None] * 1.0, n * 1.0, n[:, None].repeat(2, 1) * 1.0,
                               (n == 3) * 1.0, (n == 4) * 1.0)
    assert int(buf["size"]) == 5 and int(buf["ptr"]) == 1
    assert list(np.asarray(buf["rew"])) == [5.0, 1.0, 2.0, 3.0, 4.0]  # slot 0 overwritten by item 5
    assert list(np.asarray(buf["terminated"])) == [0, 0, 0, 1, 0]
    assert list(np.asarray(buf["truncated"])) == [0, 0, 0, 0, 1]


def test_replay_sampling_uniform():
    buf = replay.init_buffer(10, 1, 1)
    buf = replay.add_batch(buf, jnp.zeros((7, 1)), jnp.zeros((7, 1)), jnp.arange(7.0), jnp.zeros((7, 1)),
                           jnp.zeros(7), jnp.zeros(7))
    s = replay.sample(buf, jax.random.PRNGKey(3), 70_000)
    counts = np.bincount(np.asarray(s["rew"]).astype(int), minlength=10)
    assert counts[7:].sum() == 0  # never samples empty slots
    assert stats.chisquare(counts[:7]).pvalue > 0.01


# ------------------------------------------------------------------ env wrapper
def test_time_limit_truncation_keeps_true_next_obs():
    env = envs.Pendulum()
    reset_fn, step_fn = envs.make_vec(env, 2)
    carry = reset_fn(jax.random.PRNGKey(0))
    a = jnp.zeros((2, 1))
    for i in range(env.max_steps):
        prev_state = carry[0]
        carry, tr, info = step_fn(carry, a, jax.random.PRNGKey(i + 1))
    assert np.all(np.asarray(tr["truncated"]) == 1) and np.all(np.asarray(tr["terminated"]) == 0)
    # the stored next_obs is the real successor of the last state, not the reset observation
    _, true_next, *_ = jax.vmap(env.step)(prev_state, a)
    assert jnp.allclose(tr["next_obs"], true_next)
    assert not jnp.allclose(carry[1], true_next)  # carried observation was reset
    assert np.all(np.asarray(carry[2]) == 0)


# ------------------------------------------------------------------ whole update
def test_update_runs_and_is_deterministic():
    cfg = SACConfig(obs_dim=5, act_dim=3, hidden=(16, 16))
    st = init_state(cfg, jax.random.PRNGKey(0))
    k = jax.random.PRNGKey(7)
    batch = {"obs": jax.random.normal(k, (32, 5)), "act": jnp.tanh(jax.random.normal(k, (32, 3))),
             "rew": jnp.ones(32), "next_obs": jax.random.normal(jax.random.PRNGKey(8), (32, 5)),
             "terminated": jnp.zeros(32), "truncated": jnp.zeros(32)}
    s1, m1 = update(cfg, st, batch, jax.random.PRNGKey(9))
    s2, m2 = update(cfg, st, batch, jax.random.PRNGKey(9))
    assert all(jnp.array_equal(a, b) for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(s2)))
    assert all(np.isfinite(float(v)) for v in m1.values())


def test_sb3_logprob_form_bounds_saturation_penalty():
    """SB3's log(1-a^2+1e-6) caps the per-dimension correction at log(1e-6); the exact form does not."""
    u = jnp.array([[0.1], [3.0], [12.0]])
    exact = tanh_log_det_jacobian(u)
    sb3 = tanh_log_det_jacobian(u, 1e-6)
    assert abs(float(exact[0] - sb3[0])) < 1e-5          # unsaturated: same
    assert float(sb3[2]) >= np.log(1e-6) - 1e-9           # SB3: bounded below at -13.8
    assert float(exact[2]) < -20.0                         # exact: ~ 2*(log2 - 12) = -22.6


def test_mean_reg_adds_original_sac_penalty():
    """mean_reg adds reg*0.5*(mean(mu^2)+mean(log_std^2)) to the actor loss (haarnoja/sac GMM reg); 0 = unchanged."""
    from telos_sac.sac import actor_loss_fn
    import dataclasses
    cfg = SACConfig(obs_dim=3, act_dim=2, hidden=(4, 4))
    actor, tgt = _constant_nets(cfg, q1=5.0, q2=3.0, mean=0.7, log_std=np.log(0.5))
    obs, eps = jnp.ones((4, 3)), jnp.zeros((4, 2))
    l0, _ = actor_loss_fn(actor, cfg, tgt, 0.2, obs, eps)
    l1, _ = actor_loss_fn(actor, dataclasses.replace(cfg, mean_reg=1e-3), tgt, 0.2, obs, eps)
    expected = 1e-3 * 0.5 * (0.7 ** 2 + np.log(0.5) ** 2)
    assert abs(float(l1 - l0) - expected) < 1e-9


def test_obs_norm_running_stats_match_full_batch():
    """D010: the batched running mean/var merge equals the mean/var of all observations seen."""
    import numpy as np
    from telos_sac.train import norm_init, norm_update, normalize
    rng = np.random.default_rng(0)
    xs = [rng.normal(3.0, 5.0, (64, 7)).astype(np.float32) for _ in range(5)]
    buf = norm_init({}, 7)
    for x in xs:
        buf = norm_update(buf, jnp.asarray(x))
    allx = np.concatenate(xs)
    np.testing.assert_allclose(np.asarray(buf["norm_mean"]), allx.mean(0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(buf["norm_var"]), allx.var(0), rtol=1e-3)
    z = np.asarray(normalize(buf["norm_mean"], buf["norm_var"], jnp.asarray(allx)))
    assert abs(z.mean()) < 1e-3 and abs(z.std() - 1) < 1e-2 and np.abs(z).max() <= 10.0
