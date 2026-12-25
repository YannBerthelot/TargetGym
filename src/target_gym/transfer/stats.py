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


def grouped(blocks, n: int) -> np.ndarray:
    """``blocks`` as the means of ``n`` equal runs of consecutive blocks: MC's
    episodes as batches, which pair with another value's batches."""
    b = np.asarray(blocks, float)
    if n < 1 or b.size % n:
        raise ValueError(f"{b.size} blocks do not split into {n} equal runs")
    return b.reshape(n, -1).mean(axis=1)


def _methods(v) -> dict:
    return {s: x.method for s, x in (v.scenarios or {None: v}).items()}


def _error(v) -> float:
    """A value's error as an estimate of the expectation: on a seed set its
    ``se`` is 0 and the spread over the seeds is ``sample_se``."""
    return v.sample_se if not v.se and v.sample_se is not None else v.se


def saving_of(policy, reference) -> Saving:
    """The saving of ``policy`` over ``reference``, two ``certified.Value``s on
    one plant. When both carry blocks and ran on the same method in every
    scenario (on one seed, block ``r`` of each is drawn on the same points),
    from their blocks grouped to a common count (:func:`plant_saving`);
    otherwise by the delta method with independent errors."""
    pb, rb = policy.blocks, reference.blocks
    if pb is not None and rb is not None and _methods(policy) == _methods(reference):
        n = min(len(pb), len(rb))
        if n >= 2 and len(pb) % n == 0 and len(rb) % n == 0:
            return plant_saving(grouped(pb, n), grouped(rb, n))
    return independent_saving(
        policy.mean, _error(policy), reference.mean, _error(reference)
    )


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


def worst_quantile(n: int, confidence: float = 0.9) -> float:
    """The family quantile ``q`` the lowest of ``n`` plants lies at or below
    with probability ``confidence``: ``1 - (1 - confidence)^(1 / n)``, the
    inverse of :func:`worst_bounds_quantile`."""
    return 1.0 - (1.0 - confidence) ** (1.0 / n)


def over_plants(plants: list[Saving], confidence: float = 0.9) -> dict:
    """The figures over a split's plants of their savings: ``saving``
    (:func:`family`, the headline), ``saving_conditional``
    (:func:`conditional`), ``saving_median`` (:func:`median`, at 0.9) and
    ``saving_worst``, the lowest plant's saving, its position, and the family
    quantile it lies at or below with probability ``confidence``
    (:func:`worst_quantile`)."""
    x = [p.saving for p in plants]
    lowest = int(np.argmin(x))
    return {
        "saving": family(x),
        "saving_conditional": conditional(plants),
        "saving_median": median(x),
        "saving_worst": {
            "saving": x[lowest], "plant": lowest, "confidence": confidence,
            "quantile": worst_quantile(len(x), confidence),
        },
    }  # fmt: skip


def worst_trips(rates: list[dict]) -> dict:
    """The worst plant in its worst scenario: ``rates`` holds each plant's
    trip rate by scenario (None where nothing reports trips). Returns the
    rate, the plant's position and the scenario; all None with no rate."""
    worst = {"worst": None, "plant": None, "scenario": None}
    for i, by_scenario in enumerate(rates):
        for s, r in by_scenario.items():
            if r is not None and (worst["worst"] is None or r > worst["worst"]):
                worst = {"worst": float(r), "plant": i, "scenario": s}
    return worst


def trip_gate(rates: list[dict], allowed: float) -> dict:
    """The trip gate on the worst plant in its worst scenario
    (:func:`worst_trips`), and whether that rate is within ``allowed``."""
    worst = worst_trips(rates)
    return {**worst, "passes": worst["worst"] is None or worst["worst"] <= allowed}
