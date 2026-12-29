"""Statistics over a split's hidden plants: a policy's saving over the
reference, plant by plant and over the family (transfer v2, audit s2r-5 to
s2r-9 and s2r-17, 2026-12-25).

A plant's saving is ``1 - P / R``: the policy's certified value ``P`` over
the reference's ``R`` on the same plant, so whatever a plant costs any
controller cancels in the ratio (``certified.ratio``, its error from the two
values' aligned blocks). Two intervals answer two questions:

- the family saving, the headline: the mean saving over the plants with a
  Student t interval on the Welch-Satterthwaite degrees of freedom of the
  spread and the shared noise, the plants taken as draws from the family at
  that level. Its error is the spread between the
  plants over their count plus the Monte Carlo noise every plant shares, as
  they all run the same seeds (``certified.across``).
- the saving conditional on these plants: the same mean with the Monte Carlo
  error alone, from the plants' aligned blocks (``certified.combine``).

The median plant's order-statistic interval, the worst plant's quantile
statement and the trip gate on the worst plant and scenario are this
module's own. Not hashed into any fingerprint.
"""

from __future__ import annotations

import math
from math import comb
from typing import NamedTuple

import numpy as np
from scipy import stats as _st

from target_gym import certified


def _half(se, df, level: float) -> float:
    q = (1.0 + level) / 2.0
    mult = _st.norm.ppf(q) if df is None else _st.t.ppf(q, df)
    return float(mult * se)


def _error(v) -> float:
    """A value's error as an estimate of the expectation: on a seed set its
    ``se`` is 0 and the spread over the seeds is ``sample_se``."""
    return v.sample_se if not v.se and v.sample_se is not None else v.se


class Saving(NamedTuple):
    """One plant's saving ``1 - P / R``, its standard error and the error's
    degrees of freedom (None for a normal approximation), and ``ratio``, the
    ``certified.Value`` of ``P / R`` it comes from, which keeps the
    linearised blocks the figures over the plants combine."""

    saving: float
    se: float
    df: int | None
    ratio: certified.Value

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


_ZERO = (
    "the reference costs exactly 0 on this plant, so a saving over it is "
    "undefined: compare the two costs instead"
)


def independent_saving(p: float, p_se: float, r: float, r_se: float) -> Saving:
    """The saving from two values run on different points, their errors
    independent: the delta method on the ratio, ``se^2 = p_se^2 / r^2 +
    p^2 r_se^2 / r^4``, which a policy that costs nothing leaves defined."""
    if r == 0:
        raise ValueError(_ZERO)
    se = float(np.sqrt(p_se**2 / r**2 + p**2 * r_se**2 / r**4))
    return Saving(float(1.0 - p / r), se, None, None)


def saving_of(policy, reference) -> Saving:
    """The saving of ``policy`` over ``reference``, two ``certified.Value``s on
    one plant: ``1 - certified.ratio(policy, reference)``, its error from the
    two values' aligned blocks (run on one seed), else the bound that holds
    whatever their correlation."""
    if reference.mean == 0:
        raise ValueError(_ZERO)
    q = certified.ratio(policy, reference)
    return Saving(float(1.0 - q.mean), _error(q), q.df, q)


def _ratios(plants: list[Saving]) -> list:
    """The plants' ratios; refuses a saving made without one."""
    if any(p.ratio is None for p in plants):
        raise TypeError(
            "a saving from independent_saving carries no ratio to combine over "
            "plants: build each plant's saving with saving_of"
        )
    return [p.ratio for p in plants]


def family(plants: list[Saving], level: float = 0.95) -> Estimate:
    """The family's mean saving over ``plants`` (``certified.across``): the
    spread between the plants over their count plus the noise they share, on
    the Welch-Satterthwaite df of the two parts (``n - 1`` where the spread
    dominates, falling toward the blocks' df where the shared noise does)."""
    return _saving(certified.across(_ratios(plants)), level)


def conditional(plants: list[Saving], level: float = 0.95) -> Estimate:
    """The mean saving over these ``plants`` with the Monte Carlo error alone
    (``certified.combine``): from their aligned blocks, else the bound mean
    of the se's, which holds whatever their correlation."""
    ratios = dict(enumerate(_ratios(plants)))
    return _saving(certified.combine(ratios), level)


def _saving(v, level: float = 0.95) -> Estimate:
    """``1 - v`` for a ``certified.Value`` ``v`` of the policy over the
    reference, with its t interval."""
    se = _error(v)
    h = _half(se, v.df, level)
    m = float(1.0 - v.mean)
    return Estimate(m, se, v.df, m - h, m + h)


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
    (:func:`worst_quantile`). Beside them: ``shared``, the noise the plants
    share against their spread (:func:`shared`), and ``saturated``, whether
    the savings pile up on one value (:func:`saturated`), the two cases where
    the t interval's and the order statistics' assumptions fail."""
    x = [p.saving for p in plants]
    lowest = int(np.argmin(x))
    return {
        "shared": shared(plants),
        "saturated": saturated(x),
        "saving": family(plants),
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


def one_sided_p(e: Estimate) -> float:
    """The p-value of "the saving is above 0" for ``e``: ``1 - F(mean / se)``,
    ``F`` Student's t on ``e.df`` (normal when None). A saving known exactly
    (``se`` 0) has p 0 above 0 and 1 otherwise."""
    if e.se == 0:
        return 0.0 if e.mean > 0 else 1.0
    z = e.mean / e.se
    return float(_st.norm.sf(z) if e.df is None else _st.t.sf(z, e.df))


def holm(ps, alpha: float = 0.05) -> list[bool]:
    """Holm's step-down procedure over ``ps`` at family-wise ``alpha``: the
    ``k``-th smallest p (from 1, of ``m``) is rejected while ``p <= alpha /
    (m - k + 1)``, and none after the first that is not. Returns whether
    each null is rejected, in the order of ``ps``."""
    ps = [float(p) for p in ps]
    if any(math.isnan(p) for p in ps):
        raise ValueError(f"a p-value is NaN: {ps}")
    m, out = len(ps), [False] * len(ps)
    for k, i in enumerate(sorted(range(m), key=ps.__getitem__)):
        if ps[i] > alpha / (m - k):
            break
        out[i] = True
    return out


#: How close three plants' savings are to count as one value: a tenth of a
#: percentage point.
SATURATION = 1e-3


def saturated(savings, tol: float = SATURATION) -> bool:
    """Whether three or more of ``savings`` lie within ``tol`` of one of them,
    where the t interval's normality over the plants fails (re-audit item
    reaudit-s2r-5)."""
    x = np.asarray(savings, float)
    return bool(max((np.abs(x - v) <= tol + 1e-12).sum() for v in x) >= 3)


#: The share of the family error's noise the plants share, against their
#: spread, above which the median and worst-plant statements are flagged.
SHARED_FLAG = 0.25


def shared(plants: list[Saving]) -> dict:
    """The noise the plants share against the spread between them: ``c /
    s2`` from ``certified.across_parts`` (``fraction``, None when the plants
    do not spread), ``bound`` True where a plant has no aligned blocks (``c``
    is then the bound mean se^2, an overstatement), and ``flag`` True above
    ``SHARED_FLAG``. The median and worst-plant statements take the plants'
    estimates as independent, which holds only while ``c`` is small against
    ``s2`` (re-audit item reaudit-s2r-5)."""
    ratios = _ratios(plants)
    s2, c = certified.across_parts(ratios)
    fraction = None if s2 <= 0 else float(c / s2)
    return {
        "fraction": fraction,
        # the bound wherever the plants' blocks do not align, by count or
        # absence (``certified.combine`` then has no blocks)
        "bound": certified.combine(dict(enumerate(ratios))).blocks is None,
        "flag": fraction is not None and fraction > SHARED_FLAG,
    }
