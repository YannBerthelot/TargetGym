"""``transfer.evaluate`` (docs/proposals/sim-to-real-0.8.0.md, section 2) and
its figures. At level 0 every plant is the design model: each gap is 0 and
the figures over plants are the design model's.

Transfer v2 (audit items s2r-7, s2r-8 and s2r-9, 2026-12-25): each plant's
saving pairs the policy's blocks with the reference's on that plant
(``stats.saving_of``); over the plants, ``saving`` is the family's mean with a
t interval over the plants, ``saving_conditional`` the same mean with the
Monte Carlo error alone, ``saving_median`` the median plant's order-statistic
interval and ``saving_worst`` the lowest plant's saving. At level 0 every
plant's saving is the design model's: no spread between plants, and since the
plants share all their Monte Carlo noise, both the family's error and the
conditional one are one plant's."""

import jax.numpy as jnp
import pytest

import target_gym as tg
from target_gym import certified, transfer
from target_gym.transfer.protocol import saving, worst

from .conftest import CSTR


def test_the_worst_decile_is_the_worst_plant_of_eight_and_two_of_fifteen():
    assert worst([3.0, 1.0, 7.0, 2.0, 5.0, 4.0, 6.0, 0.5]) == 7.0
    assert worst(range(15)) == 13.5  # 1.5 plants round up to 2: (14 + 13) / 2


def test_saving_and_its_delta_method_interval():
    # r = 0.8 / 1.0, se = 0.8 * hypot(0.04 / 0.8, 0.03 / 1.0) = 0.046648.
    s, lo, hi = saving(
        certified.Value(0.8, 0.04, 9, "mc"), certified.Value(1.0, 0.03, 9, "mc")
    )
    assert s == pytest.approx(0.2)
    assert (s - lo, hi - s) == pytest.approx(
        (1.96 * 0.046648, 1.96 * 0.046648), rel=1e-4
    )


@pytest.mark.medium
def test_at_level_zero_every_plant_scores_as_the_design_model(catalogue):
    catalogue("cstr", CSTR)

    def policy(obs):
        return jnp.zeros(2)

    kw = dict(scenario="normal", method="mc", episodes=2)
    report = transfer.evaluate("cstr", policy, "dev", 0, **kw)
    design = certified.value("cstr", policy, **kw)
    reference = certified.value("cstr", tg.make_reference("cstr"), **kw)
    assert len(report["plants"]) == 8
    for row in report["plants"]:
        for gap in (row["gap"], row["reference_gap"]):
            assert (gap.mean, gap.se) == (0.0, 0.0)
        assert (row["value"].mean, row["reference"].mean) == (
            design.mean,
            reference.mean,
        )
    assert report["median"] == report["worst"] == design.mean
    assert report["trip_rate"] == design.trip_rate
    assert report["saving"][0] == pytest.approx(1 - design.mean / reference.mean)
    # v2: each plant pairs its blocks with the reference's, and at level 0
    # every plant is the design model: the design's ratio to the reference.
    one = certified.ratio(design, reference)
    for row in report["plants"]:
        assert row["saving"].saving == pytest.approx(1 - one.mean)
        assert (row["saving"].se, row["saving"].df) == (pytest.approx(one.se), one.df)
    # The plants agree, so no spread between them; they share all their Monte
    # Carlo noise, so the family's error is one plant's, on 7 df.
    family = report["saving"]
    assert (family.se, family.df) == (pytest.approx(one.se), 7)
    conditional = report["saving_conditional"]
    assert (conditional.se, conditional.df) == (pytest.approx(one.se), one.df)
    assert report["saving_median"].low == pytest.approx(report["saving_median"].high)
    assert report["saving_worst"]["saving"] == pytest.approx(1 - one.mean)
