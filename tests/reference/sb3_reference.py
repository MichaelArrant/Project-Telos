"""Step 2 of the SB3 reference comparison (Windows venv: torch + stable-baselines3).

Loads the case from make_case.py into a real SB3 SAC model (its actor, critic, critic_target,
optimizers, log_ent_coef and SquashedDiagGaussianDistribution), then performs 3 updates by
following SAC.train() line by line. The only change: the reparameterisation noise is the
case's fixed eps instead of a fresh torch draw, so results are comparable.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update

OUT = Path(__file__).resolve().parent / "out"
th.set_num_threads(1)


class Dummy(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (348,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (17,), np.float32)

    def reset(self, seed=None, options=None):
        return np.zeros(348, np.float32), {}

    def step(self, a):
        return np.zeros(348, np.float32), 0.0, False, False, {}


def module_map(model):
    a, c, ct = model.actor, model.critic, model.critic_target
    m = {"actor.trunk.0": a.latent_pi[0], "actor.trunk.1": a.latent_pi[2], "actor.mu": a.mu,
         "actor.log_std": a.log_std}
    for name, crit in (("critic", c), ("critic_target", ct)):
        for q, net in enumerate(crit.q_networks):
            for i, idx in enumerate((0, 2, 4)):
                m[f"{name}.{q}.{i}"] = net[idx]
    return m


def act_logp(actor, obs, eps):
    mean, log_std, _ = actor.get_action_dist_params(obs)
    dist = actor.action_dist.proba_distribution(mean, log_std)
    gauss = mean + th.exp(log_std) * eps           # = Normal(mean, std).rsample() with this eps
    actions = th.tanh(gauss)
    return actions, dist.log_prob(actions, gauss)


def main():
    case = np.load(OUT / "case.npz")
    model = SAC("MlpPolicy", Dummy(), learning_starts=0, device="cpu", seed=0)
    mods = module_map(model)
    with th.no_grad():
        for k, mod in mods.items():
            mod.weight.copy_(th.tensor(case[f"init.{k}.W"].T))
            mod.bias.copy_(th.tensor(case[f"init.{k}.b"]))
        model.log_ent_coef.copy_(th.tensor([float(case["init.log_alpha"])]))
    assert model.target_entropy == -17.0
    out = {}
    actor, critic, critic_target = model.actor, model.critic, model.critic_target
    for u in range(3):
        obs = th.tensor(case[f"b{u}.obs"])
        acts = th.tensor(case[f"b{u}.act"])
        rew = th.tensor(case[f"b{u}.rew"]).reshape(-1, 1)
        next_obs = th.tensor(case[f"b{u}.next_obs"])
        dones = th.tensor(case[f"b{u}.terminated"]).reshape(-1, 1)
        eps_cur, eps_next = th.tensor(case[f"b{u}.eps_cur"]), th.tensor(case[f"b{u}.eps_next"])
        # ---- SAC.train(), one gradient step ----
        actions_pi, log_prob = act_logp(actor, obs, eps_cur)
        log_prob = log_prob.reshape(-1, 1)
        ent_coef = th.exp(model.log_ent_coef.detach())
        ent_coef_loss = -(model.log_ent_coef * (log_prob + model.target_entropy).detach()).mean()
        model.ent_coef_optimizer.zero_grad()
        ent_coef_loss.backward()
        g_alpha = model.log_ent_coef.grad.clone()
        model.ent_coef_optimizer.step()
        with th.no_grad():
            next_actions, next_log_prob = act_logp(actor, next_obs, eps_next)
            next_q = th.cat(critic_target(next_obs, next_actions), dim=1)
            next_q, _ = th.min(next_q, dim=1, keepdim=True)
            next_q = next_q - ent_coef * next_log_prob.reshape(-1, 1)
            target_q = rew + (1 - dones) * model.gamma * next_q
        current_q = critic(obs, acts)
        critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
        critic.optimizer.zero_grad()
        critic_loss.backward()
        g_critic = {k: (mods[k].weight.grad.T.clone(), mods[k].bias.grad.clone()) for k in mods if k.startswith("critic.")}
        critic.optimizer.step()
        q_pi = th.cat(critic(obs, actions_pi), dim=1)
        min_q_pi, _ = th.min(q_pi, dim=1, keepdim=True)
        actor_loss = (ent_coef * log_prob - min_q_pi).mean()
        actor.optimizer.zero_grad()
        actor_loss.backward()
        g_actor = {k: (mods[k].weight.grad.T.clone(), mods[k].bias.grad.clone()) for k in mods if k.startswith("actor.")}
        actor.optimizer.step()
        polyak_update(critic.parameters(), critic_target.parameters(), model.tau)
        # ---------------------------------------
        out[f"u{u}.critic_loss"] = critic_loss.item()
        out[f"u{u}.actor_loss"] = actor_loss.item()
        out[f"u{u}.alpha_loss"] = ent_coef_loss.item()
        out[f"u{u}.alpha"] = ent_coef.item()
        if u == 0:
            out["grad.alpha"] = g_alpha.numpy()[0]
            out["grad.target_y"] = target_q.numpy()[:, 0]
            for k, (w, b) in {**g_critic, **g_actor}.items():
                out[f"grad.{k}.W"], out[f"grad.{k}.b"] = w.numpy(), b.numpy()
    with th.no_grad():
        for k, mod in mods.items():
            out[f"final.{k}.W"], out[f"final.{k}.b"] = mod.weight.T.numpy().copy(), mod.bias.numpy().copy()
        out["final.log_alpha"] = model.log_ent_coef.numpy()[0]
    np.savez(OUT / "sb3.npz", **out)
    print("wrote", OUT / "sb3.npz")


if __name__ == "__main__":
    main()
