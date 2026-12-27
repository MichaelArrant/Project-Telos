"""Phase 5 start states. Every set is fixed by a rule, so nobody can pick favourable ones.

    python experiments/phase5/seeds.py      # prints the two reserved sets and checks that nothing overlaps
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEV = list(range(6000, 6050))          # 5A and 5B. Never used before Phase 5.
VERIFY = [1000, 1001, 1002]            # closed-loop model checks only (old development seeds)
_POOL = np.arange(100000, 1000000)


def _listed(path):
    block = re.search(r"```\n(.*?)\n```", (ROOT / path).read_text(encoding="utf-8"), re.S).group(1)
    return [int(x) for x in block.split()]


def _draw(rng_seed, used):
    pool = _POOL[~np.isin(_POOL, sorted(used))]
    return sorted(np.random.default_rng(rng_seed).choice(pool, 100, replace=False).tolist())


def used_before():
    """The 300 reserved start states already spent in Phases 1 and 3 (E030, E042, E3)."""
    old = set(_listed("docs/VALIDATION_SEEDS.md")) | set(_listed("docs/phase3/VALIDATION_P3.md"))
    return old | set(_draw(20261225, old))      # the E3 rule, docs/plans/2026-12-24_followup_protocol.md


def final_set():
    """Set F: the one-time 5C test of the existing policies."""
    return _draw(20261226, used_before())


def retrain_set():
    """Set R: opened only if retraining is approved. Set F may influence that decision, so it cannot judge the result."""
    return _draw(20261227, used_before() | set(final_set()))


def phase4_set():
    """Set H: the one-time Phase 4 held-out test (docs/phase4/HELD_OUT_PROTOCOL.md)."""
    return _draw(20261228, used_before() | set(final_set()) | set(retrain_set()))


if __name__ == "__main__":
    import json
    e3 = json.loads((ROOT / "results/followup/e3/episodes.json").read_text())["seeds"]
    old, f, r = used_before(), final_set(), retrain_set()
    assert set(e3) <= old and len(old) == 300
    assert not (set(f) & set(r)) and not (set(f) | set(r)) & old and len(set(f)) == len(set(r)) == 100
    h = phase4_set()
    assert not set(h) & (old | set(f) | set(r)) and len(set(h)) == 100
    for name, s in (("F", f), ("R", r), ("H", h)):
        print(name)
        for i in range(0, 100, 10):
            print(" ".join(map(str, s[i:i + 10])))
