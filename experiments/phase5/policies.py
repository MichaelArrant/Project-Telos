"""The 15 frozen policies (final checkpoints) and the seeds whose verdicts count (protocol section 2)."""
from model import ROOT

RUNS = {
    "ideal": ["sac_jax_hum_lsmax0_mreg_s0", "sac_jax_hum_lsmax0_mreg_s1", "sac_jax_hum_lsmax0_mreg_s2", "p3e_ideal_s3", "p3e_ideal_s4"],
    "wide": ["p3c_wide3to200_s0", "p3c_wide3to200_s1", "p3c_wide3to200_s2", "p3e_wide_s3", "p3e_wide_s4"],
    "wide+ideal": ["p3d_wideideal_s0", "p3d_wideideal_s1", "p3d_wideideal_s2", "p3e_wideideal_s3", "p3e_wideideal_s4"],
}
CKPT = {f"{fam}_s{i}": f"runs/{r}/checkpoints/actor_3008000.pkl" for fam, rs in RUNS.items() for i, r in enumerate(rs)}
NAMES = list(CKPT)
EVALUABLE = {"ideal": [0, 2, 3, 4], "wide": [0, 1, 2, 3, 4], "wide+ideal": [0, 2, 3, 4]}
NEEDED = {"ideal": 4, "wide": 4, "wide+ideal": 4}
_CACHE = {}


def load(name):
    if name not in _CACHE:
        from gait_analysis import load_actor
        assert (ROOT / CKPT[name]).exists(), CKPT[name]
        _CACHE[name] = load_actor("jax", CKPT[name])
    return _CACHE[name]
