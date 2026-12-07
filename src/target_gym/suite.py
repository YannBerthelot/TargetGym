"""The capability suite: where a policy stands on each kind of difficulty.

As in bsuite (Osband et al., 2020), every task is tagged with the capabilities
it probes, and a policy's scores are averaged per capability into a profile,
drawn as two radars:

- **Hold**: the holding score ``S`` of ``target_gym.scoring``, 0 at the expert
  and 1 at the ceiling.
- **Reach**: ``log(transient_ratio) / log(best known)``, 0 at the expert and 1
  at the oracle's recorded move ratio. Moves have no ceiling.

Each score is drawn at ``radius = 0.5 + 0.5 * score``, clipped to [0, 1]: the
expert is the 0.5 ring, a policy worse than the expert falls inside it, and 0
is as far below the expert as the ceiling (or the best known) is above. A task
with no room (its expert already within the ceiling, or a best known move
under ``MIN_REACH_ROOM`` times cheaper than the expert's) has no point, and a
capability is the mean of its tasks' points. Only a scored task
(``charter.FLAGSHIP``) has a point: the tags of the others say what they will
probe when they join.

Profile a policy::

    from target_gym.suite import plot_profile, references, run_suite

    out = run_suite(make_policy, seeds=10)  # make_policy(name) -> a policy
    fig = plot_profile({**references(), "mine": out["profile"]})

docs/capability-profile.md says how to read it and why each task has its tags.
"""

from __future__ import annotations

import math

import numpy as np

from target_gym import scoring
from target_gym.charter import FLAGSHIP

__all__ = ["AXES", "CAPABILITIES", "LABELS", "plot_profile", "profile"]
__all__ += ["MIN_REACH_ROOM", "radius", "references", "run_suite"]

#: The capabilities, in their order around the radar. An Extra task carries no
#: tag (owner, 2026-11-24), so an axis is here only while a core task carries
#: it: instability and inverse response, which only boiler_drum and four_tank
#: carried, and multi-agent, which only formation carried, come back when a
#: core task is shown to carry them.
AXES = (
    "basic",
    "nonlinearity",
    "delay",
    "coupling",
    "disturbance",
    "moving_target",
    "economic",
    "partial_observability",
    "safety",
)

LABELS = {
    "basic": "basic",
    "nonlinearity": "nonlinearity",
    "delay": "delay and slow",
    "coupling": "coupling",
    "disturbance": "disturbance",
    "moving_target": "moving target",
    "economic": "economic",
    "partial_observability": "partial observability",
    "safety": "safety",
}

#: The capabilities each task probes, from its PHYSICS.md. The evidence for
#: every tag is the table in docs/capability-profile.md, which a test keeps in
#: step with this one.
CAPABILITIES = {
    "first_order": (),  # a sanity fixture: it runs, and moves no spoke
    "cstr": ("basic", "nonlinearity"),
    # Extra (owner, 2026-11-15): its room measures a perfect state reading,
    # not control, so it moves no spoke (pc_gym/unstable_cstr/PHYSICS.md).
    "unstable_cstr": (),
    "ph_neutralization": ("nonlinearity", "disturbance"),
    "four_tank": (),  # Extra: a lab rig (pc_gym/four_tank/PHYSICS.md, Status)
    "distillation": ("coupling", "delay"),
    "boiler_drum": (),  # Extra, as solved (boiler_drum/PHYSICS.md, Status)
    "cement_kiln": ("delay", "partial_observability", "nonlinearity"),
    "glass_furnace": ("delay", "partial_observability"),
    "hvac": ("delay", "economic", "partial_observability"),
    "reactor": ("delay", "partial_observability", "economic", "moving_target"),
    "compressor_surge": ("safety", "nonlinearity", "disturbance"),
    "wind_turbine": ("disturbance", "economic", "safety"),
    # Extra (owner, 2026-11-15): out of the capability claims, so like the
    # first_order fixture it moves no spoke (energy/battery/PHYSICS.md, Status).
    "battery": (),
    # Scored (owner, 2026-12-07): the cruise costs its fuel and time.
    "plane": ("economic", "disturbance"),
    "plane_energy": ("moving_target", "coupling"),
    "plane_sine": ("moving_target",),
    "plane3d_heading": ("coupling",),
    # Extra (owner, 2026-11-24, the aircraft five-task review): circle and
    # figure8 have no airliner duty, patrol and patrol_range_bearing are solved,
    # formation is several agents (each package's PHYSICS.md, Status).
    "plane3d_circle": (),
    "plane3d_racetrack": ("moving_target",),
    "plane3d_figure8": (),
    "patrol": (),
    "patrol_range_bearing": (),
    "wake_surf": ("economic", "safety"),
    "formation": (),
}

_NAN = float("nan")

#: The least room a Reach edge may stand for: an oracle reaching new targets
#: less than this many times cheaper than the expert puts the edge so close to
#: the ring that seed noise decides the point, so the task has none.
MIN_REACH_ROOM = 1.25


def radius(s: float) -> float:
    """Where a score sits on the radar: ``0.5 + 0.5 * s`` in [0, 1]."""
    if math.isnan(s):
        return _NAN
    return min(max(0.5 + 0.5 * s, 0.0), 1.0)


def _reach_score(m: dict) -> float:
    """``log(transient_ratio) / log(best known)``; NaN unless the best known
    is at least ``MIN_REACH_ROOM`` times cheaper than the expert."""
    best = m.get("oracle_transient_ratio", _NAN)
    if not best >= MIN_REACH_ROOM:
        return _NAN
    ratio = m["transient_ratio"]
    if math.isinf(best):
        # The best known's moves cost nothing: only a policy that matches it
        # reaches the edge (inf / inf would be NaN, and hide the point).
        return 1.0 if ratio == best else 0.0
    return math.log(max(ratio, 1e-300)) / math.log(best)


def profile(results: dict, tags: dict | None = None) -> dict:
    """``{"hold": {capability: radius}, "reach": {...}}``: per capability, the
    mean radius of its tasks in ``results`` (task -> ``score_policy``'s
    numbers) that have one; NaN where none has. Under the suite's own tags
    only a scored task counts (``charter.FLAGSHIP``); ``tags`` of your own
    count every task they name."""
    counted = tags
    if tags is None:
        tags = CAPABILITIES
        counted = {name: ts for name, ts in tags.items() if name in FLAGSHIP}
    radii = {
        name: {"hold": radius(m["score"]), "reach": radius(_reach_score(m))}
        for name, m in results.items()
    }
    axes = dict.fromkeys(t for ts in tags.values() for t in ts)
    out = {}
    for which in ("hold", "reach"):
        out[which] = {}
        for axis in axes:
            vals = [
                radii[name][which]
                for name, ts in counted.items()
                if axis in ts and name in radii and not math.isnan(radii[name][which])
            ]
            out[which][axis] = float(np.mean(vals)) if vals else _NAN
    return out


def references(rows: dict | None = None, tags: dict | None = None) -> dict:
    """The expert's and the oracle's profiles from the recorded protocol rows
    (``scoring.recorded()``): the expert is the 0.5 ring wherever a task has
    room, and the oracle sits where its recorded hold and moves put it. A task
    no oracle ships for (``wake_surf``) counts for the expert only, and one
    charged in money (``scoring.held``) is not measured here."""
    rows = scoring.recorded() if rows is None else rows
    expert, oracle = {}, {}
    for name, row in rows.items():
        if not scoring.held(row):
            continue
        b = row["pid"]["hold_tracking"]
        best = scoring.best_known(row)["oracle_transient_ratio"]
        known = {"oracle_transient_ratio": best}
        expert[name] = {"score": scoring.score(b, b, row["ceiling"])}
        expert[name] |= {"transient_ratio": 1.0, **known}
        if "mpc" not in row:
            continue
        o = row["mpc"]["hold_tracking"]
        oracle[name] = {"score": scoring.score(o, b, row["ceiling"])}
        oracle[name] |= {"transient_ratio": best, **known}
    return {"expert": profile(expert, tags), "oracle": profile(oracle, tags)}


def run_suite(make_policy, seeds: int = 10, tasks=FLAGSHIP) -> dict:
    """Score ``make_policy(name)`` on the scored tasks, or on ``tasks``, with
    ``scoring.score_policy``, and fold the results into a profile. Any
    registered task can be named; one outside the flagship is scored in
    ``"tasks"`` and moves no spoke.

    ``make_policy(name)`` returns a fresh ``policy(obs)`` or
    ``policy(obs, state)`` for task ``name``; it is called once per episode,
    as ``scoring.score_policy`` resets a policy before each one.
    Returns ``{"tasks": {name: numbers}, "profile": profile(numbers)}``.
    """
    results = {
        name: scoring._score(name, lambda name=name: make_policy(name), seeds, None)
        for name in tasks
    }
    return {"tasks": results, "profile": profile(results)}


# The docs' colours: the expert blue and the oracle orange, as in
# the capability-profile images; other profiles take the next slots.
_FIXED = {"expert": "#2a78d6", "oracle": "#eb6834"}
_COLORS = ("#1baf7a", "#eda100", "#e87ba4", "#008300")


def plot_profile(profiles: dict, axes=AXES):
    """Two radars side by side, hold and reach, with one polygon per profile
    in ``profiles`` (name -> ``profile``), clockwise from the top as on the docs
    page. ``"expert"`` is a dashed blue ring and ``"oracle"`` orange; the
    others take the next categorical colours in order. A capability
    with no point in a polygon is skipped by it, and its label is grayed when
    no profile has one. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt

    angles = np.linspace(0.0, 2.0 * np.pi, len(axes), endpoint=False)
    fig, pair = plt.subplots(
        1, 2, figsize=(13, 6.5), subplot_kw={"projection": "polar"}
    )
    tops = {"hold": "ceiling", "reach": "best known"}
    for ax, which in zip(pair, ("hold", "reach")):
        colors = iter(_COLORS)
        anywhere = np.zeros(len(axes), bool)
        for name, prof in profiles.items():
            r = np.array([prof[which].get(a, _NAN) for a in axes], float)
            ok = ~np.isnan(r)
            anywhere |= ok
            th, rr = np.r_[angles[ok], angles[ok][:1]], np.r_[r[ok], r[ok][:1]]
            color = _FIXED.get(name) or next(colors)
            if name == "expert":
                ax.plot(th, rr, "--", color=color, lw=1.5, label=name)
                continue
            ax.plot(th, rr, "-o", color=color, lw=2, ms=5, label=name)
            ax.fill(th, rr, color=color, alpha=0.12)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(angles, [LABELS[a] for a in axes], fontsize=9)
        ax.tick_params(axis="x", pad=10)
        for label, ok in zip(ax.get_xticklabels(), anywhere):
            label.set_color("#262625" if ok else "#b5b3ad")
        ax.set_ylim(0.0, 1.0)
        ticks = ["", "expert", "", tops[which]]
        ax.set_yticks([0.25, 0.5, 0.75, 1.0], ticks, fontsize=8, color="#6b6a65")
        ax.grid(color="#e0dfda", lw=0.8)
        ax.set_title(which.capitalize(), pad=22)
        if not anywhere.any():
            ax.text(
                0.5,
                0.5,
                "nothing recorded yet",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#6b6a65",
            )
    handles, names = pair[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.subplots_adjust(bottom=0.12, wspace=0.45)
    return fig
