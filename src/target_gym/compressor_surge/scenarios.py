"""The compressor's scenario suite (charter Amendment 3, rule 20).

Each scenario is a window of the consumers' demand the family's sources
describe; levels and timing inside it are drawn by the seed. Sources are the
tags of this folder's ``REALITY.md``. Sizes and rates are ours: the sources
name the cases, not their numbers.

Weights (charter J4) are shares of operating time. No source says how often
each window occurs, so each is ours: the normal day in the family range 0.5 to
0.9, the rest split among the upsets.
"""


def _row(name, overrides, **kw):
    """One scenario as a plain row: the package imports nothing outside its
    fingerprint, and the registry builds the ``Scenario``."""
    return dict(name=name, overrides=overrides, **kw)


#: The stream's mean dwells (docs/proposals/long-strata.md, S1; REALITY.md
#: "Stream numbers"): a normal day lasts 24 h, an upset regime a shift of 8 h.
_DAY_H, _SHIFT_H = 24.0, 8.0

#: The evaluation cut: a scenario stays only if removing it hides a named
#: behaviour or changes which controller looks better (PHYSICS.md, Code comment notes).
_SWINGS, _SWINGS_TO_NORMAL = 0.15, 0.57


def compressor_surge_scenarios() -> tuple[dict, ...]:
    return (
        _row(
            "normal",
            {"demand_range": (0.7, 0.95), "demand_ramp_s": 5.0},
            source="[C3, p. 2]",
            description="demand high, the point right of the control line, "
            "the recycle shut or nearly",
            weight=0.7 + _SWINGS_TO_NORMAL * _SWINGS,
            dwell_h=_DAY_H,
        ),
        _row(
            "slow_approach",
            {"demand_range": (0.25, 0.6), "demand_ramp_s": 15.0},
            source="[C3, p. 2]",
            description="demand falls slowly toward the control line",
            weight=0.1 + (1.0 - _SWINGS_TO_NORMAL) * _SWINGS,
            dwell_h=_SHIFT_H,
        ),
        _row(
            "fast_approach",
            {"demand_range": (0.2, 0.6), "demand_ramp_s": 1.0},
            source="[C3, p. 2]",
            description="demand falls fast; rate action or the backup line",
            weight=0.05,
            dwell_h=_SHIFT_H,
        ),
    )
