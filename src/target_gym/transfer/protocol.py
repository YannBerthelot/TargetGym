"""The zero-shot transfer track: a policy designed on the simulator, scored on
a split's hidden plants with certified values (docs/proposals/
sim-to-real-0.8.0.md, section 2). Not hashed into any fingerprint."""

from __future__ import annotations

import functools

import numpy as np

from target_gym import certified
from target_gym.transfer.plants import apply, list_plants, make_plant

#: The share of plants the worst-case figure averages (CVaR 10 %).
WORST = 0.1


def plant(plant_id) -> certified.Plant:
    """``plant_id`` as ``certified.value`` and ``certified.gap`` take it."""
    env, _ = make_plant(*plant_id)
    return certified.Plant(env, functools.partial(apply, plant_id))


def worst(values) -> float:
    """The mean of the worst ``WORST`` share of ``values`` (the highest), at
    least one of them: on eight plants, the worst plant."""
    x = np.sort(np.asarray(values, float))[::-1]
    return float(x[: max(1, int(np.ceil(WORST * x.size)))].mean())


def saving(policy: certified.Value, reference: certified.Value, z: float = 1.96):
    """``1 - V_policy / V_reference`` and its interval ``(saving, low, high)``,
    by the delta method with the two errors independent. On common random
    numbers they are positively correlated, so the interval is conservative."""
    r = policy.mean / reference.mean
    se = abs(r) * np.hypot(policy.se / policy.mean, reference.se / reference.mean)
    return 1 - r, 1 - r - z * se, 1 - r + z * se


def evaluate(task: str, policy, split: str = "dev", level: int = 1, **kwargs) -> dict:
    """``policy`` on each plant of ``task``'s ``split`` at ``level``.

    Per plant (``plants``): the policy's certified value and gap to the
    design model, the reference's (``reference``, ``reference_gap``), and the
    saving over it; each value carries its ``trip_rate``. Over the plants:
    the policy's value at the median plant and over the worst decile
    (``median``, ``worst``), the gap's (``gap_median``, ``gap_worst``), the
    mean trip rate (``trip_rate``) and the saving on the summed values
    (``saving``). ``kwargs`` go to
    ``certified.value`` and ``certified.gap`` (``method``, ``episodes``,
    ``replicates``, ``seed``), so the policy and the reference run on the same
    seeds.
    """
    from target_gym.api import make_reference

    reference = make_reference(task)
    rows = []
    for plant_id in list_plants(task, split, level):
        hidden = plant(plant_id)
        v = certified.value(task, policy, plant=hidden, **kwargs)
        r = certified.value(task, reference, plant=hidden, **kwargs)
        row = dict(plant=plant_id, value=v, reference=r, saving=saving(v, r))
        row["gap"] = certified.gap(task, policy, hidden, **kwargs)
        row["reference_gap"] = certified.gap(task, reference, hidden, **kwargs)
        rows.append(row)
    n = len(rows)

    def total(key):
        mean = sum(row[key].mean for row in rows) / n
        se = np.sqrt(sum(row[key].se ** 2 for row in rows)) / n
        return certified.Value(float(mean), float(se), 0, "sum")

    values, gaps = (
        [row["value"].mean for row in rows],
        [row["gap"].mean for row in rows],
    )
    return dict(
        task=task,
        split=split,
        level=level,
        plants=rows,
        median=float(np.median(values)),
        worst=worst(values),
        gap_median=float(np.median(gaps)),
        gap_worst=worst(gaps),
        trip_rate=float(np.mean([row["value"].trip_rate for row in rows])),
        saving=saving(total("value"), total("reference")),
    )
