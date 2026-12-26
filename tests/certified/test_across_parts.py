"""The two parts of a family mean's error (owner's call on re-audit item 5,
relayed by the transfer stream: transfer pages report the shared share).

Contract (``across`` and ``across_parts`` docstrings): over ``P`` plants run
on the same seeds, ``across``'s error is ``se^2 = s^2 / P + c``, where
``s^2`` is the variance of the plants' means (``ddof=1``) and ``c`` the mean
covariance of two plants' errors, the noise the plants share.
``across_parts(values)`` returns ``(s^2, c)``. So:

- plants whose episodes all differ from one another by a constant (the same
  draws, shifted) share all their noise: ``c`` is one plant's ``se^2``, and
  ``s^2`` is the variance of the shifts;
- plants on independent draws share no noise: ``c`` is near 0 (the covariance
  of independent errors), clipped at 0 from below;
- without blocks, ``c`` is the bound ``across`` takes, the mean ``se^2``;
- ``across``'s error is ``sqrt(s^2 / P + c)`` on the parts it reports;
- its ``df`` combines the two parts by Welch-Satterthwaite (the owner's
  choice of 2026-12-26 on re-audit 2): ``s^2 / P`` on ``P - 1`` df and ``c``
  on the df of the aligned blocks ``nu``, so ``df = (s^2/P + c)^2 /
  ((s^2/P)^2 / (P - 1) + c^2 / nu)``. Where ``c`` dominates and rests on few
  blocks, ``df`` falls toward ``nu``, not ``P - 1``;
- for plants that share all their noise (shifted copies), where the blocks
  give at least ``P - 1`` df, the family interval is never narrower than the
  interval on these plants alone (``combine``'s mean):
  shifted plants share the conditional error exactly, and ``t(df) sqrt(1 +
  x) >= t(nu)`` for every spread ratio ``x`` once ``nu >= P - 1``. (With
  fewer blocks than plants,
  Satterthwaite can give an interval up to about 7 % narrower; the docs say
  so.)

Oracles: shifts and the sample variance by hand; Satterthwaite's formula
(Satterthwaite 1946, Welch 1947).
"""

from __future__ import annotations

import numpy as np
import pytest

from target_gym import certified


def _value(blocks):
    b = np.asarray(blocks, float)
    se = float(b.std(ddof=1) / np.sqrt(b.size))
    return certified.Value(float(b.mean()), se, b.size, "mc", df=b.size - 1,
                           blocks=tuple(b.tolist()))  # fmt: skip


E = np.random.default_rng(0).normal(0.0, 1.0, 256)
SHIFTS = np.array([0.0, 0.3, -0.2, 0.5])


def test_shifted_plants_share_all_their_noise():
    plants = [_value(E + d) for d in SHIFTS]
    s2, c = certified.across_parts(plants)
    assert s2 == pytest.approx(SHIFTS.var(ddof=1), rel=1e-9)
    assert c == pytest.approx(plants[0].se ** 2, rel=1e-9)


def test_plants_on_independent_draws_share_little_noise():
    rng = np.random.default_rng(1)
    plants = [_value(rng.normal(d, 1.0, 256)) for d in SHIFTS]
    _, c = certified.across_parts(plants)
    # Independent errors: c estimates 0, within a few of its own errors; one
    # plant's se^2 is about 1/256, so c stays far below it.
    assert 0.0 <= c < 0.5 * plants[0].se ** 2


def test_without_blocks_the_shared_part_is_the_mean_squared_error():
    plants = [certified.Value(m, se, 64, "mc") for m, se in [(1.0, 0.1), (1.2, 0.2)]]
    s2, c = certified.across_parts(plants)
    assert s2 == pytest.approx(0.02)  # var([1.0, 1.2], ddof=1)
    assert c == pytest.approx((0.01 + 0.04) / 2)


def test_the_family_error_is_built_from_the_two_parts():
    plants = [_value(E + d) for d in SHIFTS]
    s2, c = certified.across_parts(plants)
    assert certified.across(plants).se == pytest.approx(np.sqrt(s2 / 4 + c), rel=1e-9)


E4 = np.array([1.3, -0.4, 0.8, -1.1])  # four blocks: c rests on 3 df


def _satterthwaite(a, va, b, vb):
    return (a + b) ** 2 / (a**2 / va + b**2 / vb)


def test_where_the_shared_noise_dominates_the_df_falls_to_the_blocks():
    shifts = 0.01 * np.arange(8)  # a spread far below the shared noise
    plants = [_value(E4 + d) for d in shifts]
    s2, c = certified.across_parts(plants)
    v = certified.across(plants)
    assert c > 100 * s2 / 8
    assert v.df == pytest.approx(_satterthwaite(s2 / 8, 7, c, 3), rel=1e-9)
    assert v.df < 3.1


def test_where_the_spread_dominates_the_df_is_the_plants():
    shifts = 10.0 * np.arange(8)
    plants = [_value(E4 + d) for d in shifts]
    s2, c = certified.across_parts(plants)
    v = certified.across(plants)
    assert v.df == pytest.approx(_satterthwaite(s2 / 8, 7, c, 3), rel=1e-9)
    assert v.df > 6.9


@pytest.mark.parametrize("scale", [0.0, 0.003, 0.01, 0.03, 0.1, 1.0])
def test_with_enough_blocks_the_family_interval_is_never_narrower(scale):
    P = 8  # 256 blocks give 255 df, past P - 1
    plants = [_value(E + d) for d in scale * np.arange(P)]
    lo, hi = certified.across(plants).interval()
    clo, chi = certified.combine(dict(enumerate(plants))).interval()
    assert hi - lo >= (chi - clo) * (1 - 1e-9)
