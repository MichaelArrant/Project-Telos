"""Every condition of Phase 5 and of the Phase 4 held-out test, as frozen in the two protocols."""
from itertools import combinations

from model import AXES, GEOMETRIES, INF, A, Condition

GROUPS = list(A.GROUPS)                                  # abdomen, hips, knees, arms
SPEEDS = (INF, 30.0, 25.0, 20.0, 15.0, 10.0)             # no-load knee speed, rad/s
MIXED = {"hips": 20.0, "abdomen": 20.0, "knees": 60.0, "arms": 60.0}
w = lambda x: "inf" if x == INF else f"{x:g}"


def slow(groups, fc):
    return Condition(f"{'+'.join(groups) if len(groups) < 4 else 'all'}@{fc:g}Hz", {g: fc for g in groups})


def knee(geo, scale=1.0, omega0=INF, fc=None, tag="", **kw):
    return Condition(f"{geo}_T{scale * 100:g}_w{w(omega0)}{tag}", fc or {}, geo, scale, omega0, **kw)


def study_5a():
    out = [Condition("ideal")]
    out += [slow(c, fc) for fc in (10.0, 6.0) for n in (1, 2, 3, 4) for c in combinations(GROUPS, n)]
    out += [slow(c, fc) for fc in (20.0, 4.0) for n in (1, 3, 4) for c in combinations(GROUPS, n)]
    out += [slow((a,), fc) for a in AXES for fc in (20.0, 10.0, 6.0, 4.0)]
    return out


def study_5b():
    out = [knee(g, s, o) for g in GEOMETRIES for s in (1.0, 0.75, 0.5) for o in SPEEDS]
    out += [knee(g, 1.0, o, dict.fromkeys(GROUPS, fc), f"_all{fc:g}Hz") for g in GEOMETRIES for o in (INF, 25.0, 15.0) for fc in (20.0, 10.0)]
    out += [knee(g, 1.0, INF, tag=f"_{m:g}kg" + ("" if g == "rotary" else "_v2"), reflected_mass=m) for g in GEOMETRIES for m in (20.0, 40.0)]
    out += [knee(g, 1.0, INF, tag="_uncompensated", compensated=False) for g in ("peak", "walking")]
    return out


def study_phase4():
    out = [Condition("ideal")] + [Condition(f"delay_{d}ms", delay_ms=float(d)) for d in (3, 6, 9, 12, 15, 18, 21)]
    return out + [slow((g,), 6.0) for g in GROUPS]


for _f, _n in ((study_5a, 73), (study_5b, 80), (study_phase4, 12)):
    _names = [c.name for c in _f()]
    assert len(_names) == len(set(_names)) == _n, (_f.__name__, len(_names))
