"""Transfer v2's statistics over a split's plants (``transfer.stats``).

Contract (audit items s2r-5, s2r-7, s2r-8, s2r-9 and s2r-17 with the owner's
answer "Rebuild as transfer v2", 2026-12-25):

- A plant's saving is ``1 - P / R``, the policy's value over the reference's
  on that plant. When both carry blocks run on the same points (replicates
  under RQMC, batches of episodes under MC, seeds on a seed set), its error
  comes from the linearised blocks ``z_r = (P_r - (P / R) R_r) / R``, with
  ``blocks - 1`` degrees of freedom; on a seed set this is the spread over
  the seeds, so the interval is not zero wide (s2r-5).
- The family saving is the mean of the plants' savings, with a Student t
  interval on ``n - 1`` degrees of freedom over the plants: the plants as
  draws from the level's family (s2r-8, the headline).
- The interval conditional on these plants carries the Monte Carlo error
  alone, from the per-block mean over plants of each plant's ``z_r``: every
  plant runs the same seeds and points, so the plants' errors are not
  independent (s2r-9).
- The median plant's interval is distribution-free: the order statistics
  ``[x_(k), x_(n+1-k)]`` with their exact binomial coverage (s2r-8).
- The trip gate reads the worst plant in its worst scenario (s2r-17).
- Two certified values on one plant pair block for block when both carry
  blocks and ran on the same method: MC's episodes then group into batches
  of consecutive episodes, as a record stores them. Otherwise the saving
  takes the delta method with independent errors, reading a seed set's
  ``sample_se`` where its ``se`` is 0 (s2r-5).
- The worst of ``n`` plants lies below the family's ``q`` quantile with
  probability ``1 - (1 - q)^n``; at 0.9 on eight plants, ``q`` is 0.2501.

Expected values are worked out by hand in the comments.
"""

import numpy as np
import pytest

from target_gym import certified
from target_gym.transfer import stats


def test_a_plants_saving_and_its_error_from_aligned_blocks():
    # P = [1, 2, 3, 2] (mean 2), R = [2, 4, 4, 2] (mean 3): saving 1 - 2/3.
    # z = (P - 2/3 R) / 3 = [-1, -2, 1, 2] / 9; its sd (ddof 1) is
    # sqrt(10 / 81 / 3) = 0.20286, so se = 0.20286 / 2 = 0.10143, df 3.
    s = stats.plant_saving([1, 2, 3, 2], [2, 4, 4, 2])
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx(np.sqrt(10 / 243) / 2)
    assert s.df == 3
    np.testing.assert_allclose(s.z, np.array([-1, -2, 1, 2]) / 9)


def test_a_seed_set_saving_has_an_interval_of_its_seeds_spread():
    # Values exact on their seeds still vary seed to seed: the saving's
    # interval is that spread, not zero wide.
    s = stats.plant_saving([1.0, 1.2, 0.9], [1.1, 1.3, 1.2])
    low, high = s.interval()
    assert s.se > 0 and low < s.saving < high


def test_unaligned_values_take_the_delta_method_with_independent_errors():
    # P = 2 +- 0.1, R = 4 +- 0.2: r = 0.5, se = 0.5 * hypot(0.05, 0.05).
    s = stats.independent_saving(2.0, 0.1, 4.0, 0.2)
    assert s.saving == pytest.approx(0.5)
    assert s.se == pytest.approx(0.5 * np.hypot(0.05, 0.05))
    assert s.df is None and s.z is None


def test_the_family_saving_is_a_t_interval_over_the_plants():
    # Savings 0.1, 0.2, 0.3, 0.4: mean 0.25, sd 0.129099, se 0.0645497;
    # t(0.975, 3) = 3.182446, half-width 0.205426.
    f = stats.family([0.1, 0.2, 0.3, 0.4])
    assert f.mean == pytest.approx(0.25)
    assert f.df == 3
    assert f.low == pytest.approx(0.25 - 0.205426, abs=1e-6)
    assert f.high == pytest.approx(0.25 + 0.205426, abs=1e-6)


def test_the_conditional_interval_follows_the_blocks_of_all_plants():
    # Two plants whose z move together block for block: z1 = [-1, 1] / 10,
    # z2 = [-3, 3] / 10. The per-block mean is [-0.2, 0.2], sd 0.28284, se
    # 0.2 over two blocks, df 1. Treated as independent, the plants' se
    # (0.1 and 0.3) would give hypot(0.1, 0.3) / 2 = 0.158, too narrow.
    plants = [
        stats.Saving(0.10, 0.1, 1, np.array([-1.0, 1.0]) / 10),
        stats.Saving(0.30, 0.3, 1, np.array([-3.0, 3.0]) / 10),
    ]
    c = stats.conditional(plants)
    assert c.mean == pytest.approx(0.2)
    assert c.se == pytest.approx(0.2)
    assert c.df == 1


def test_without_blocks_the_conditional_error_is_the_sum_bound():
    # Correlation unknown: the bound mean of the se's, (0.1 + 0.3) / 2,
    # holds whatever it is.
    plants = [stats.Saving(0.1, 0.1, None, None), stats.Saving(0.3, 0.3, None, None)]
    c = stats.conditional(plants)
    assert c.se == pytest.approx(0.2)
    assert c.df is None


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


def _value(blocks, method="rqmc"):
    """A certified value with ``blocks`` as its independent draws."""
    b = np.asarray(blocks, float)
    se = float(b.std(ddof=1) / np.sqrt(b.size))
    return certified.Value(float(b.mean()), se, b.size, method, df=b.size - 1,
                           blocks=tuple(b))  # fmt: skip


def test_two_values_on_the_same_points_pair_block_for_block():
    # The blocks of the first test: saving 1/3, se sqrt(10 / 243) / 2, df 3.
    s = stats.saving_of(_value([1, 2, 3, 2]), _value([2, 4, 4, 2]))
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx(np.sqrt(10 / 243) / 2)
    assert s.df == 3


def test_episodes_group_into_batches_that_line_up_with_a_records():
    # 16 MC episodes in batches of four consecutive ones have means
    # [1, 2, 3, 2]; the record kept its 16 episodes as the four batch means
    # [2, 4, 4, 2]. Paired batch for batch: the saving of the first test.
    episodes = [0, 2, 1, 1, 1, 3, 2, 2, 2, 4, 3, 3, 1, 3, 2, 2]
    s = stats.saving_of(_value(episodes, "mc"), _value([2, 4, 4, 2], "mc"))
    assert s.saving == pytest.approx(1 / 3)
    assert s.se == pytest.approx(np.sqrt(10 / 243) / 2)
    assert s.df == 3


def test_values_on_other_methods_take_the_delta_method():
    # An MC policy beside an RQMC reference: block r of each is not drawn on
    # the same points. P = 2, R = 3: se = (2 / 3) hypot(se_P / 2, se_R / 3).
    p, r = _value([1, 2, 3, 2], "mc"), _value([2, 4, 4, 2], "rqmc")
    s = stats.saving_of(p, r)
    assert s.saving == pytest.approx(1 / 3)
    assert s.df is None and s.z is None
    assert s.se == pytest.approx(2 / 3 * np.hypot(p.se / 2, r.se / 3))


def test_a_seed_set_value_without_blocks_reads_its_seeds_spread():
    # se 0 on its seeds (s2r-5): P = 2, sample_se 0.1; R = 4, sample_se 0.2,
    # so se = 0.5 hypot(0.05, 0.05), not 0.
    p = certified.Value(2.0, 0.0, 10, "seed_set", sample_se=0.1)
    r = certified.Value(4.0, 0.0, 10, "seed_set", sample_se=0.2)
    assert stats.saving_of(p, r).se == pytest.approx(0.5 * np.hypot(0.05, 0.05))


def test_the_worst_of_eight_bounds_the_lower_quartile_at_ninety_percent():
    # 1 - (1 - q)^8 = 0.9: q = 1 - 0.1^(1/8) = 1 - 0.749894 = 0.250106.
    q = stats.worst_quantile(8, 0.9)
    assert q == pytest.approx(0.250106, abs=1e-6)
    assert stats.worst_bounds_quantile(8, q) == pytest.approx(0.9)


def test_the_worst_trips_name_their_plant_and_scenario():
    # A scenario that reports no trips (None) is passed over.
    rates = [{"normal": 0.0, "rare": None}, {"normal": 0.05}]
    assert stats.worst_trips(rates) == {"worst": 0.05, "plant": 1, "scenario": "normal"}
