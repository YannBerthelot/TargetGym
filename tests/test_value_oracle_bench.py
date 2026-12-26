"""The statistics of ``scripts/value_oracle_bench.py``.

Contract, from the analysis plan in docs/value-oracle-costs.md:

- ``pool`` combines independent estimates of one quantity with equal weights:
  the mean of the means, its error the root sum of squared errors over k;
- ``honesty`` is the observed standard deviation of replicate means over the
  root mean square of their reported errors, with the 95 % band that ratio has
  under an honest error: sqrt(F(R - 1, R d)) for R replicates whose errors have
  d degrees of freedom each;
- ``coverage`` is the share of intervals mean +- mult * se that hold the truth;
- ``slope`` is the least-squares slope of log error against log episodes;
- ``cpu_to`` scales a call's CPU seconds to a target error as cost * (se /
  target)^2 (the error falls as one over the square root of the work), and the
  target is 1 % of the value: none where the value is 0;
- ``to_go`` is the value of a state as the docs define it: the remaining cost
  in the window plus the remaining edge charge, over the window's length; the
  charge is the store lost between the window's start and the end, a gain
  counted only where the task credits one, nothing once the window is over;
- ``agreement`` compares state values with runs on from the states: per-state
  z-scores where either side has an error, the relative difference otherwise;
- ``se_spread`` is the coefficient of variation of reported errors over the
  one a sample standard deviation with d degrees of freedom has under a normal
  law, sqrt(1 - c4^2) / c4 (1 when the errors scatter as expected).

Oracles: sums worked by hand, scipy's F and t quantiles, and the
tabled c4 constant (0.9650 for 8 samples, 7 degrees of freedom).
"""

import importlib
import math
import pathlib
import sys

import numpy as np
import pytest
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
bench = importlib.import_module("value_oracle_bench")


def test_pooling_two_estimates_halves_the_root_sum_of_their_variances():
    mean, se = bench.pool([1.0, 3.0], [0.3, 0.4])
    assert mean == pytest.approx(2.0)
    assert se == pytest.approx(0.25)  # sqrt(0.09 + 0.16) / 2


def test_honest_replicates_give_a_ratio_of_one_inside_its_band():
    # Means 1 and 3: sample sd sqrt(2); reported errors all sqrt(2).
    h = bench.honesty([1.0, 3.0], [math.sqrt(2.0)] * 2, dof=7)
    assert h["ratio"] == pytest.approx(1.0)
    lo, hi = np.sqrt(stats.f.ppf([0.025, 0.975], 1, 14))
    assert (h["lo"], h["hi"]) == pytest.approx((lo, hi))
    assert h["lo"] < 1.0 < h["hi"]


def test_an_error_bar_half_the_spread_reads_as_a_ratio_of_two():
    h = bench.honesty([1.0, 3.0], [math.sqrt(2.0) / 2] * 2, dof=255)
    assert h["ratio"] == pytest.approx(2.0)


def test_coverage_counts_the_intervals_that_hold_the_truth():
    means, ses = [0.0, 1.0, 2.5], [1.0, 1.0, 1.0]
    assert bench.coverage(means, ses, truth=0.5, mult=1.0) == pytest.approx(2 / 3)
    assert bench.coverage(means, ses, truth=0.5, mult=2.0) == pytest.approx(1.0)


def test_the_t_multiplier_for_eight_replicates_is_students_at_seven():
    assert bench.t_mult(7) == pytest.approx(stats.t.ppf(0.975, 7))
    assert bench.t_mult(7) == pytest.approx(2.3646, abs=1e-4)


def test_an_error_falling_as_one_over_root_episodes_has_slope_minus_a_half():
    assert bench.slope([64, 256, 1024], [0.8, 0.4, 0.2]) == pytest.approx(-0.5)
    assert bench.slope([64, 1024], [1.0, 1.0 / 16]) == pytest.approx(-1.0)


def test_cpu_to_one_percent_scales_with_the_squared_error_ratio():
    # 2 s at se 0.02 on a value of 1: 1 % needs (0.02 / 0.01)^2 = 4 times more.
    assert bench.cpu_to(2.0, se=0.02, mean=1.0) == pytest.approx(8.0)
    assert bench.cpu_to(2.0, se=0.02, mean=-1.0) == pytest.approx(8.0)
    assert bench.cpu_to(2.0, se=0.02, mean=0.0) is None


def test_a_state_in_the_window_is_worth_its_remaining_cost_and_store_lost():
    # Window [10, 20), from t = 15: cost 3 so far ahead, the store 5 at the
    # window's start falls to 4 by the end: (3 + 1) / 10.
    v = bench.to_go(3.0, t=15, a=10, b=20, start=5.0, end=4.0, credit=False)
    assert v == pytest.approx(0.4)


def test_a_store_gained_counts_only_where_the_task_credits_it():
    kw = dict(t=15, a=10, b=20, start=4.0, end=5.0)
    assert bench.to_go(3.0, credit=False, **kw) == pytest.approx(0.3)
    assert bench.to_go(3.0, credit=True, **kw) == pytest.approx(0.2)


def test_without_a_store_or_past_the_window_no_charge_is_left():
    assert bench.to_go(3.0, t=15, a=10, b=20, start=None, end=None, credit=False) == (
        pytest.approx(0.3)
    )
    assert bench.to_go(0.0, t=20, a=10, b=20, start=5.0, end=1.0, credit=False) == 0.0


def test_agreement_reads_z_scores_where_there_is_noise():
    a = bench.agreement([1.0, 2.0], [0.3, 0.0], [1.0, 2.5], [0.4, 0.0])
    assert a["z"][0] == pytest.approx(0.0)
    assert math.isnan(a["z"][1])  # no noise on either side
    assert a["rel"][1] == pytest.approx(0.2)  # |2 - 2.5| / 2.5
    assert a["max_rel"] == pytest.approx(0.2)


def test_an_error_at_float_rounding_counts_as_no_noise():
    # Deterministic runs on both sides still differ by float32 rounding, and a
    # mean of equal float32 values carries an error near 1e-15: no z-score.
    a = bench.agreement([0.1576004], [0.0], [0.1576005], [3.5e-18])
    assert math.isnan(a["z"][0])
    assert a["z_sd"] is None and a["max_abs_z"] is None
    assert a["max_rel"] == pytest.approx(1e-7 / 0.1576005, rel=1e-3)


def test_equal_errors_have_no_spread():
    assert bench.se_spread([0.2, 0.2, 0.2], 7) == pytest.approx(0.0)


def test_error_spread_is_read_against_a_sample_sd_with_its_dof():
    # [1, 2]: population sd 0.5 over mean 1.5, a CV of 1/3. A sample sd with
    # 7 dof has CV sqrt(1 - 0.9650^2) / 0.9650 = 0.2718 (c4 tabled for n = 8).
    assert bench.se_spread([1.0, 2.0], 7) == pytest.approx((1 / 3) / 0.2718, rel=1e-3)


def test_zero_errors_are_left_out_of_the_spread():
    assert bench.se_spread([0.0, 1.0, 2.0], 7) == pytest.approx(
        bench.se_spread([1.0, 2.0], 7)
    )
    assert bench.se_spread([0.0, 1.0], 7) is None
