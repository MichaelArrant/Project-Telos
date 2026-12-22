"""E016 diagnostic: does a JAX SAC checkpoint fall more often when played deterministically (tanh(mean))
than when played stochastically (tanh(mean + std * noise)), as in training?

CPU Gymnasium Humanoid-v5, dev seeds 1000-1009, numpy forward pass of the actor checkpoint.

    python experiments/diag_stoch_vs_det.py runs/X/checkpoints/actor_N.pkl [more.pkl ...] --out results/stage2/diag_stoch_vs_det.json
"""
import argparse
import json
import pickle

import gymnasium as gym
import numpy as np

SEEDS = list(range(1000, 1010))


def load(pkl):
    with open(pkl, "rb") as f:
        p = pickle.load(f)
    L = [(np.asarray(l["W"], np.float64), np.asarray(l["b"], np.float64)) for l in p["trunk"]]
    mu = (np.asarray(p["mu"]["W"], np.float64), np.asarray(p["mu"]["b"], np.float64))
    ls = (np.asarray(p["log_std"]["W"], np.float64), np.asarray(p["log_std"]["b"], np.float64))

    def fwd(o):
        h = np.asarray(o, np.float64)
        for w, b in L:
            h = np.maximum(h @ w + b, 0.0)
        return h @ mu[0] + mu[1], np.clip(h @ ls[0] + ls[1], -20.0, 2.0)
    return fwd


def run(fwd, stochastic, rng):
    env = gym.make("Humanoid-v5")
    out = []
    for s in SEEDS:
        o, _ = env.reset(seed=s)
        ret, t, sp = 0.0, 0, []
        while True:
            m, ls = fwd(o)
            u = m + np.exp(ls) * rng.standard_normal(m.shape) if stochastic else m
            o, r, term, trunc, info = env.step((0.4 * np.tanh(u)).astype(np.float32))
            ret += r; t += 1; sp.append(info["x_velocity"])
            if term or trunc:
                break
        out.append({"seed": s, "survived": not term, "length": t, "return": ret, "speed": float(np.mean(sp))})
    env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pkls", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for pkl in a.pkls:
        fwd = load(pkl)
        res[pkl] = {}
        for mode in ("deterministic", "stochastic"):
            eps = run(fwd, mode == "stochastic", np.random.default_rng(0))
            surv = np.mean([e["survived"] for e in eps])
            res[pkl][mode] = {"survival": float(surv), "return_mean": float(np.mean([e["return"] for e in eps])),
                              "speed_mean": float(np.mean([e["speed"] for e in eps])), "episodes": eps}
            print(f"{pkl.split('/')[-3]}/{pkl.split('/')[-1]:18} {mode:13} surv {surv:4.0%} "
                  f"ret {res[pkl][mode]['return_mean']:6.0f} speed {res[pkl][mode]['speed_mean']:.2f}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
