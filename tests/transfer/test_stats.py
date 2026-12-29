"""Transfer v2's statistics over a split's plants (``transfer.stats``).

Contract (audit items s2r-5, s2r-7, s2r-8, s2r-9 and s2r-17 with the owner's
answer "Rebuild as transfer v2", 2026-12-25), on the certified combinations
the oracle stream owns (``certified.ratio``, ``across``, ``combine``):

- A plant's saving is ``1 - P / R``, the policy's value over the reference's
  on that plant (``1 - certified.ratio``). When both carry aligned blocks
  (replicates under RQMC, episodes under MC grouped by stride, ``i mod r``,
  seeds on a seed set), its error comes from the linearised blocks
  ``z_r = (P_r - (P / R) R_r) / R``, with ``blocks - 1`` degrees of freedom;
  on a seed set this is the spread over the seeds, so the interval is not
  zero wide (s2r-5). Without aligned blocks the error is the bound
  ``(se_P + (P / R) se_R) / R``, which holds whatever the correlation.
- The family saving, the headline, is the mean of the plants' savings with a
  Student t interval on ``n - 1`` degrees of freedom: the plants as draws
  from the level's family. Its error is the spread between the plants over
  their count plus the Monte Carlo noise the plants share, since every plant
  runs the same seeds (``certified.across``, s2r-8).
- The interval conditional on these plants carries the Monte Carlo error
  alone, from the plants' aligned blocks, and without blocks the bound mean
  of the se's (``certified.combine``, s2r-9).
- The median plant's interval is distribution-free: the order statistics
  ``[x_(k), x_(n+1-k)]`` with their exact binomial coverage (s2r-8).
- The trip gate reads the worst plant in its worst scenario (s2r-17).
- The worst of ``n`` plants lies below the family's ``q`` quantile with
  probability ``1 - (1 - q)^n``; at 0.9 on eight plants, ``q`` is 0.2501.

Expected values are worked out by hand in the comments.
"""

import numpy as np
import pytest

from target_gym import certified
from target_gym.transfer import stats


def _value(blocks, method="rqmc"):
    """A certified value with ``blocks`` as its independent draws."""
    b = np.asarray(blocks, float)
    se = float(b.std(ddof=1) / np.sqrt(b.size))
    if method == "seed_set":
        return certified.Value(float(b.mean()), 0.0, b.size, method, sample_se=se,
                               df=b.size - 1, blocks=tuple(b))  # fmt: skip
    return certified.Value(float(b.mean()), se, b.size, method, df=b.size - 1,
                           blocks=tuple(b))  # fmt: skip


def test_a_plants_saving_and_its_error_from_aligned_blocks():
    # P = [1, 2, 3, 2] (mean 2), R = [2, 4, 4, 2] (mean 3): saving 1 - 2/3.
    # z = (P - 2/3 R) / 3 = [-1, -2, 1, 2] / 9; its sd (ddof 1) is
    # sqrt(10 / 81 / 3) = 0.20286, so se = 0.20286 / 2 = 0.10143, df 3.
    s = stats.saving_of(_value([1, 2, 3, 2]), _value([2, 4, 4, 2]))
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx(np.sqrt(10 / 243) / 2)
    assert s.df == 3


def test_episodes_group_by_stride_to_line_up_with_a_records_batches():
    # 16 MC episodes; episode i meets the seed of block i mod 4 of a record
    # that kept four batches. Columns of the 4 x 4 layout: means [1, 2, 3, 2],
    # paired with the record's [2, 4, 4, 2]: the saving of the first test.
    episodes = [1, 2, 3, 2, 1, 2, 3, 2, 0, 1, 2, 1, 2, 3, 4, 3]
    s = stats.saving_of(_value(episodes, "mc"), _value([2, 4, 4, 2], "mc"))
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx(np.sqrt(10 / 243) / 2)
    assert s.df == 3


def test_a_seed_set_saving_has_an_interval_of_its_seeds_spread():
    # Values exact on their seeds still vary seed to seed: the saving's
    # interval is that spread, not zero wide.
    p, r = _value([1.0, 1.2, 0.9], "seed_set"), _value([1.1, 1.3, 1.2], "seed_set")
    s = stats.saving_of(p, r)
    low, high = s.interval()
    assert s.se > 0 and low < s.saving < high


def test_values_on_other_methods_take_the_bound():
    # An MC policy beside an RQMC reference: block r of each is not drawn on
    # the same points. P = 2, R = 3, q = 2/3: se = (se_P + q se_R) / 3.
    p, r = _value([1, 2, 3, 2], "mc"), _value([2, 4, 4, 2], "rqmc")
    s = stats.saving_of(p, r)
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx((p.se + 2 / 3 * r.se) / 3)
    assert s.df == 3


def test_a_seed_set_value_without_blocks_reads_its_seeds_spread():
    # se 0 on its seeds (s2r-5): P = 2, sample_se 0.1; R = 4, sample_se 0.2;
    # q = 0.5: the bound (0.1 + 0.5 * 0.2) / 4 = 0.05, not 0.
    p = certified.Value(2.0, 0.0, 10, "seed_set", sample_se=0.1)
    r = certified.Value(4.0, 0.0, 10, "seed_set", sample_se=0.2)
    assert stats.saving_of(p, r).se == pytest.approx(0.05)


def _exact(saving):
    """A plant whose policy costs ``1 - saving`` times the reference in every
    block: its saving carries no Monte Carlo error."""
    ref = [2.0, 4.0, 4.0, 2.0]
    return stats.saving_of(_value(np.multiply(1 - saving, ref)), _value(ref))


def test_the_family_saving_is_a_t_interval_over_the_plants():
    # Savings 0.1, 0.2, 0.3, 0.4, each exact: mean 0.25, sd 0.129099, se
    # 0.0645497; t(0.975, 3) = 3.182446, half-width 0.205426.
    f = stats.family([_exact(x) for x in (0.1, 0.2, 0.3, 0.4)])
    assert f.mean == pytest.approx(0.25)
    assert f.df == 3
    assert f.low == pytest.approx(0.25 - 0.205426, abs=1e-6)
    assert f.high == pytest.approx(0.25 + 0.205426, abs=1e-6)


def _shared():
    # Two plants on two blocks, the reference exact at 1: plant 1's policy
    # [0.8, 1.0] (saving 0.1, z = [-0.1, 0.1], se 0.1), plant 2's [0.4, 1.0]
    # (saving 0.3, z = [-0.3, 0.3], se 0.3). Their errors move together.
    ref = _value([1.0, 1.0])
    return [stats.saving_of(_value(p), ref) for p in ([0.8, 1.0], [0.4, 1.0])]


def test_the_family_error_carries_the_noise_the_plants_share():
    # Between plants: var(0.1, 0.3) / 2 = 0.02 / 2 = 0.01. Shared noise: the
    # mean of the two errors has blocks [-0.2, 0.2], se^2 0.04, and the mean
    # se^2 is 0.05, so the covariance is (2 * 0.04 - 0.05) / 1 = 0.03.
    # se^2 = 0.01 + 0.03: se 0.2, where the spread alone gives 0.1. Its df by
    # Welch-Satterthwaite (owner, re-audit 2): the spread on P - 1 = 1 df and
    # the shared part on the two blocks' 1 df, (0.01 + 0.03)^2 / (0.01^2 / 1
    # + 0.03^2 / 1) = 0.0016 / 0.001 = 1.6.
    f = stats.family(_shared())
    assert f.mean == pytest.approx(0.2)
    assert f.se == pytest.approx(0.2)
    assert f.df == pytest.approx(1.6)


def test_the_conditional_interval_follows_the_blocks_of_all_plants():
    # The same two plants: the per-block mean of the errors is [-0.2, 0.2],
    # se 0.2 over two blocks, df 1. Treated as independent, the plants' se
    # (0.1 and 0.3) would give hypot(0.1, 0.3) / 2 = 0.158, too narrow.
    c = stats.conditional(_shared())
    assert c.mean == pytest.approx(0.2)
    assert c.se == pytest.approx(0.2)
    assert c.df == 1


def test_without_blocks_the_conditional_error_is_the_sum_bound():
    # Correlation unknown: the bound mean of the se's, (0.1 + 0.3) / 2,
    # holds whatever it is.
    ref = certified.Value(1.0, 0.0, 4, "mc")
    plants = [
        stats.saving_of(certified.Value(1 - x, se, 4, "mc"), ref)
        for x, se in ((0.1, 0.1), (0.3, 0.3))
    ]
    c = stats.conditional(plants)
    assert c.se == pytest.approx(0.2)


def test_the_median_interval_of_eight_plants_is_the_second_to_seventh():
    # P(Bin(8, 1/2) <= 1) = 9 / 256, so [x(2), x(7)] covers the family's
    # median with 1 - 18 / 256 = 0.9297; [x(3), x(6)] would cover 0.711.
    x = [8.0, 1.0, 7.0, 2.0, 6.0, 3.0, 5.0, 4.0]
    m = stats.median(x, level=0.9)
    assert m.median == 4.5
    assert (m.low, m.high) == (2.0, 7.0)
    assert m.coverage == pytest.approx(1 - 18 / 256)


def test_the_worst_of_n_bounds_a_family_quantile():
    # The lowest of 8 lies at or below the family's 30th percentile with
    # probability 1 - 0.7^8 = 0.9424.
    assert stats.worst_bounds_quantile(8, 0.3) == pytest.approx(1 - 0.7**8)


def test_the_trip_gate_reads_the_worst_plant_in_its_worst_scenario():
    # A rare scenario that always trips fails the gate, though its share of
    # operating time keeps the weighted rate low.
    rates = [{"normal": 0.0, "rare": 1.0}, {"normal": 0.01, "rare": 0.0}]
    gate = stats.trip_gate(rates, allowed=1 / 30)
    assert gate == {"worst": 1.0, "plant": 0, "scenario": "rare", "passes": False}
    ok = stats.trip_gate([{"normal": 0.02}], allowed=1 / 30)
    assert ok["passes"] and ok["worst"] == 0.02


def test_the_worst_of_eight_bounds_the_lower_quartile_at_ninety_percent():
    # 1 - (1 - q)^8 = 0.9: q = 1 - 0.1^(1/8) = 1 - 0.749894 = 0.250106.
    q = stats.worst_quantile(8, 0.9)
    assert q == pytest.approx(0.250106, abs=1e-6)
    assert stats.worst_bounds_quantile(8, q) == pytest.approx(0.9)


def test_the_worst_trips_name_their_plant_and_scenario():
    # A scenario that reports no trips (None) is passed over.
    rates = [{"normal": 0.0, "rare": None}, {"normal": 0.05}]
    assert stats.worst_trips(rates) == {"worst": 0.05, "plant": 1, "scenario": "normal"}


# Re-audit items reaudit-s2r-11 and -12 (2026-12-26). Contracts: a saving made
# without a ratio (``independent_saving``) is refused by the figures over
# plants with a TypeError that names ``saving_of``; a saving over a reference
# that costs exactly 0 is undefined and refused with a ValueError, not a
# ZeroDivisionError.
def test_figures_over_plants_refuse_a_saving_without_a_ratio():
    s = stats.independent_saving(0.8, 0.04, 1.0, 0.03)
    for figure in (stats.family, stats.conditional):
        with pytest.raises(TypeError, match="saving_of"):
            figure([s, s])


def test_a_saving_over_a_reference_that_costs_nothing_is_refused():
    p = certified.Value(0.5, 0.1, 8, "mc", df=7)
    r = certified.Value(0.0, 0.0, 8, "mc", df=7)
    with pytest.raises(ValueError, match="costs exactly 0"):
        stats.saving_of(p, r)


# Re-audit item reaudit-s2r-5 (owner answer "Report c/s² and flag",
# 2026-12-26). Contract: a split's savings saturate when three or more plants
# lie within ``stats.SATURATION`` (0.001, a tenth of a percentage point) of
# one plant's saving; the t interval's normality then fails, and
# ``over_plants`` says so in ``saturated``.
@pytest.mark.parametrize(
    "savings, want",
    [
        (
            [0.5, 0.5005, 0.4995, 0.1, 0.2, 0.3, 0.35, 0.4],
            True,
        ),  # three within 0.001 of 0.5
        ([0.5, 0.5005, 0.3, 0.1, 0.2, 0.25, 0.35, 0.4], False),  # only two
        (
            [0.5, 0.5009, 0.5018, 0.1, 0.2, 0.25, 0.35, 0.4],
            True,
        ),  # all within 0.001 of 0.5009
        (
            [0.5, 0.5011, 0.5022, 0.1, 0.2, 0.25, 0.35, 0.4],
            False,
        ),  # 0.0011 apart: none holds three
    ],
)
def test_savings_saturate_when_three_plants_share_one_value(savings, want):
    assert stats.saturated(savings) is want


# Contract (item 5): ``stats.shared(plants)`` reports the noise the plants
# share against the spread between them, ``fraction = c / s2``
# (``certified.across_parts``), flagged above ``stats.SHARED_FLAG`` (0.25);
# ``bound`` is True where a plant has no aligned blocks, so ``c`` is the bound
# mean se^2 and the fraction overstates the shared share; ``fraction`` is None
# when the plants do not spread (s2 = 0).
def test_the_shared_noise_fraction_of_two_plants_moving_together():
    # Savings 0.1 and 0.3: s2 = 0.02. Errors z1 = [-0.1, 0.1], z2 = [-0.3,
    # 0.3]: the covariance of their means is (0.03 + 0.03) / 1 / 2 = 0.03.
    # c / s2 = 1.5, flagged.
    out = stats.shared(_shared())
    assert out["fraction"] == pytest.approx(1.5)
    assert (out["bound"], out["flag"]) == (False, True)


def test_without_blocks_the_shared_fraction_is_a_bound():
    # se 0.1 and 0.3, no blocks: c is the mean se^2 = 0.05; s2 = 0.02.
    plants = [
        stats.saving_of(
            certified.Value(m, s, 8, "mc", df=7),
            certified.Value(1.0, 0.0, 8, "mc", df=7),
        )
        for m, s in ((0.9, 0.1), (0.7, 0.3))
    ]
    out = stats.shared(plants)
    assert out["fraction"] == pytest.approx(0.05 / 0.02)
    assert out["bound"] is True


def test_plants_that_do_not_spread_have_no_fraction():
    ref = _value([1.0, 1.0])
    same = [stats.saving_of(_value([0.8, 1.0]), ref)] * 2
    assert stats.shared(same) == {"fraction": None, "bound": False, "flag": False}


# Re-audit round 2, item 2 (2026-12-26). Contract: the independent saving's
# error is the delta method's sqrt(p_se^2 / r^2 + p^2 r_se^2 / r^4), which
# needs no division by the policy's cost, so a policy that costs nothing has
# a saving of 1 with error p_se / r; a reference that costs exactly 0 is
# refused with the ValueError ``saving_of`` raises.
def test_a_policy_that_costs_nothing_saves_everything_with_its_own_error():
    s = stats.independent_saving(0.0, 0.1, 2.0, 0.05)
    assert (s.saving, s.se) == (pytest.approx(1.0), pytest.approx(0.05))  # 0.1 / 2


def test_the_independent_saving_refuses_a_reference_that_costs_nothing():
    with pytest.raises(ValueError, match="costs exactly 0"):
        stats.independent_saving(0.5, 0.1, 0.0, 0.05)


# Re-audit round 3, item 4 (2026-12-26). Contract: ``shared``'s ``bound`` is
# True whenever the plants' error is the bound, as where their blocks do not
# align: plants of 8, 8 and 7 seeds.
def test_the_shared_noise_is_a_bound_where_the_plants_blocks_do_not_align():
    def plant(n):
        c = np.arange(1.0, n + 1)
        v = certified.Value(float(c.mean()), float(c.std(ddof=1) / np.sqrt(n)), n,
                            "mc", df=n - 1, blocks=tuple(c.tolist()))  # fmt: skip
        r = certified.Value(2 * v.mean, 2 * v.se, n, "mc", df=n - 1,
                            blocks=tuple((2 * c + 0.1 * (c % 2)).tolist()))  # fmt: skip
        return stats.saving_of(v, r)

    assert stats.shared([plant(8), plant(8), plant(7)])["bound"] is True


# Re-audit round 3, item 5. Contract: a saving known exactly (se 0) has
# p = 0 when above 0 and p = 1 otherwise; Holm refuses a NaN p-value.
@pytest.mark.parametrize("mean, p", [(0.1, 0.0), (0.0, 1.0), (-0.1, 1.0)])
def test_an_exact_saving_has_p_zero_above_zero_and_one_otherwise(mean, p):
    assert stats.one_sided_p(stats.Estimate(mean, 0.0, 7, mean, mean)) == p


def test_holm_refuses_a_nan_p_value():
    with pytest.raises(ValueError, match="NaN"):
        stats.holm([float("nan"), 0.9])
