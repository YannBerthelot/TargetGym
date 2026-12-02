"""``transfer.evaluate`` and its figures (docs/proposals/sim-to-real-0.8.0.md,
section 2): per plant the certified value, the gap and the saving over the
reference; over plants the median, the worst decile (CVaR 10 %) and the
saving on the summed values. At level 0 every plant is the design model, so
each gap is 0 and the figures are the design model's."""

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
        assert (row["gap"].mean, row["gap"].se) == (0.0, 0.0)
        assert (row["value"].mean, row["reference"].mean) == (
            design.mean,
            reference.mean,
        )
    assert report["median"] == report["worst"] == design.mean
    assert report["saving"][0] == pytest.approx(1 - design.mean / reference.mean)
