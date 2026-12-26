"""Statistics over a split's hidden plants: a policy's saving over the
reference, plant by plant and over the family (transfer v2, audit s2r-5 to
s2r-9 and s2r-17, 2026-12-25).

A plant's saving is ``1 - P / R``: the policy's certified value ``P`` over
the reference's ``R`` on the same plant, so whatever a plant costs any
controller cancels in the ratio. Two intervals answer two questions:

- :func:`family`, the headline: the mean saving over the plants with a
  Student t interval on ``n - 1`` degrees of freedom, the plants taken as
  draws from the family at that level. It carries both the plant-to-plant
  spread and the Monte Carlo error inside each plant's saving.
- :func:`conditional`: the same mean with the Monte Carlo error alone,
  conditional on these plants. Every plant runs the same seeds and points, so
  the plants' errors are correlated; the error comes from the blocks those
  runs share (replicates under RQMC, batches of episodes under MC, seeds on a
  seed set), each block's mean over the plants.

Not hashed into any fingerprint.
"""

from __future__ import annotations

from math import comb
from typing import NamedTuple

import numpy as np
from scipy import stats as _st


def _half(se, df, level: float) -> float:
    q = (1.0 + level) / 2.0
    mult = _st.norm.ppf(q) if df is None else _st.t.ppf(q, df)
    return float(mult * se)


class Saving(NamedTuple):
    """One plant's saving ``1 - P / R``, its standard error and the error's
    degrees of freedom (None for a normal approximation), and ``z``, its
    linearised blocks (None without blocks)."""

    saving: float
    se: float
    df: int | None
    z: np.ndarray | None

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """``saving +- t se``, t Student's on ``df`` (normal when None)."""
        h = _half(self.se, self.df, level)
        return self.saving - h, self.saving + h


class Estimate(NamedTuple):
    """A mean over plants with its error, degrees of freedom and interval."""

    mean: float
    se: float
    df: int | None
    low: float
    high: float


class Median(NamedTuple):
    """The median plant and its distribution-free interval: order statistics
    covering the family's median with probability ``coverage``."""

    median: float
    low: float
    high: float
    coverage: float


def plant_saving(policy_blocks, reference_blocks) -> Saving:
    """The saving on one plant from the two values' aligned blocks (block
    ``r`` of each drawn on the same points and seeds): ``1 - P / R`` on the
    blocks' means, its error from ``z_r = (P_r - (P / R) R_r) / R``, the
    ratio's linearisation, over ``blocks - 1`` degrees of freedom."""
    p = np.asarray(policy_blocks, float)
    r = np.asarray(reference_blocks, float)
    if p.shape != r.shape or p.ndim != 1 or p.size < 2:
        raise ValueError("two aligned 1-d block arrays of at least 2 blocks")
    ratio = p.mean() / r.mean()
    z = (p - ratio * r) / r.mean()
    se = float(z.std(ddof=1) / np.sqrt(z.size))
    return Saving(float(1.0 - ratio), se, int(z.size - 1), z)


def independent_saving(p: float, p_se: float, r: float, r_se: float) -> Saving:
    """The saving from two values run on different points, their errors
    independent: the delta method on the ratio."""
    ratio = p / r
    se = abs(ratio) * float(np.hypot(p_se / p, r_se / r))
    return Saving(float(1.0 - ratio), se, None, None)


def family(savings, level: float = 0.95) -> Estimate:
    """The mean of the plants' savings and its Student t interval over the
    ``n`` plants, ``n - 1`` degrees of freedom: the family's mean saving."""
    x = np.asarray(savings, float)
    if x.size < 2:
        raise ValueError("a family interval needs at least two plants")
    se = float(x.std(ddof=1) / np.sqrt(x.size))
    h = _half(se, x.size - 1, level)
    m = float(x.mean())
    return Estimate(m, se, int(x.size - 1), m - h, m + h)


def conditional(plants: list[Saving], level: float = 0.95) -> Estimate:
    """The mean of the plants' savings with the Monte Carlo error alone,
    conditional on these plants: from each block's mean over the plants of
    their ``z`` when every plant has aligned blocks, else the bound ``mean of
    the se's``, which holds whatever the plants' correlation."""
    m = float(np.mean([p.saving for p in plants]))
    if all(p.z is not None for p in plants) and len({p.z.size for p in plants}) == 1:
        zbar = np.mean([p.z for p in plants], axis=0)
        se, df = float(zbar.std(ddof=1) / np.sqrt(zbar.size)), int(zbar.size - 1)
    else:
        se, df = float(np.mean([p.se for p in plants])), None
    h = _half(se, df, level)
    return Estimate(m, se, df, m - h, m + h)


def median(values, level: float = 0.9) -> Median:
    """The median of ``values`` and the narrowest order-statistic interval
    ``[x_(k), x_(n+1-k)]`` covering the family's median with probability at
    least ``level``, its coverage ``1 - 2 P(Bin(n, 1/2) <= k - 1)`` exact."""
    x = np.sort(np.asarray(values, float))
    n = x.size

    def coverage(k):
        return 1.0 - 2.0 * sum(comb(n, j) for j in range(k)) / 2.0**n

    ks = [k for k in range(1, n // 2 + 1) if coverage(k) >= level]
    if not ks:
        raise ValueError(f"{n} plants cannot cover the median at {level}")
    k = max(ks)
    return Median(float(np.median(x)), float(x[k - 1]), float(x[n - k]), coverage(k))


def worst_bounds_quantile(n: int, q: float) -> float:
    """The probability that the lowest of ``n`` plants' savings lies at or
    below the family's ``q`` quantile: ``1 - (1 - q)^n``."""
    return 1.0 - (1.0 - q) ** n


def trip_gate(rates: list[dict], allowed: float) -> dict:
    """The trip gate on the worst plant in its worst scenario: ``rates`` holds
    each plant's trip rate by scenario. Returns the worst rate, where it is,
    and whether it is within ``allowed``."""
    worst, where = -1.0, (None, None)
    for i, by_scenario in enumerate(rates):
        for s, r in by_scenario.items():
            if r > worst:
                worst, where = float(r), (i, s)
    return {
        "worst": worst,
        "plant": where[0],
        "scenario": where[1],
        "passes": worst <= allowed,
    }
