"""Export an SB3 SAC actor's weights to .npz (keys latent_pi.*, mu.*) for experiments/mjx/evaluate_mjx.py."""
import sys

import numpy as np
from stable_baselines3 import SAC

m = SAC.load(sys.argv[1], device="cpu")
sd = {k: v.cpu().numpy() for k, v in m.actor.state_dict().items() if k.startswith(("latent_pi", "mu."))}
np.savez(sys.argv[2], **sd)
print(sys.argv[2], sorted(sd))
