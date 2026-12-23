"""Print the 100 reserved final-validation seeds from docs/VALIDATION_SEEDS.md (space separated) and check them
against the documented generator, so a script can never silently use a different set."""
import re
from pathlib import Path

txt = (Path(__file__).resolve().parents[1] / "docs" / "VALIDATION_SEEDS.md").read_text(encoding="utf-8")
seeds = [int(s) for s in re.search(r"```\n(.*?)\n```", txt, re.S).group(1).split()]
try:
    import numpy as np
    ref = sorted(np.random.default_rng(20261222).choice(np.arange(100000, 1000000), 100, replace=False).tolist())
    assert seeds == ref, "documented seeds differ from the generator"
except ImportError:
    pass
assert len(seeds) == 100 and len(set(seeds)) == 100
print(" ".join(map(str, seeds)))
