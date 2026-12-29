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
    # Carlo noise, so the family's error is one plant's, on the one plant's
    # df (Welch-Satterthwaite, #454; owner, "Approve the edit", 2026-12-27).
    family = report["saving"]
    assert (family.se, family.df) == (pytest.approx(one.se), one.df)
    conditional = report["saving_conditional"]
    assert (conditional.se, conditional.df) == (pytest.approx(one.se), one.df)
    assert report["saving_median"].low == pytest.approx(report["saving_median"].high)
    assert report["saving_worst"]["saving"] == pytest.approx(1 - one.mean)


# Re-audit item reaudit-s2r-1 (2026-12-26). Contract: ``runs`` pairs each plant
# with the design model on the same points, as ``certified.gap`` does, so a
# plant whose sensor memory keeps the reset's reading (cstr's thick thermowell)
# runs under RQMC; with one plant its gap is ``certified.gap``'s on the same
# settings. Oracle: ``certified.gap`` itself, an independent path.
@pytest.mark.medium
def test_rqmc_runs_pair_a_plant_whose_memory_keeps_the_reset_reading():
    from target_gym.transfer.plants import list_plants

    pid = list_plants("cstr", "dev", 1)[0]
    policy = lambda obs: jnp.zeros(2)  # noqa: E731
    kw = dict(method="rqmc", episodes=8, replicates=4, seed=0)
    out = transfer.protocol.runs("cstr", policy, [pid], ["normal"], **kw)
    want = certified.gap(
        "cstr", policy, "normal", plant=transfer.protocol.plant(pid), **kw
    )
    got = out["gaps"][0]["normal"]
    assert got.method == "rqmc"
    assert got.mean == pytest.approx(want.mean, rel=1e-9, abs=1e-12)
    assert got.se == pytest.approx(want.se, rel=1e-9, abs=1e-12)


class _OwnMemory:
    """Keeps its own memory (``reset``), so it runs on the host."""

    def reset(self):
        self.steps = 0

    def __call__(self, obs):
        return jnp.zeros(2)


# Re-audit item reaudit-s2r-6 (2026-12-26). Contract: on the host, ``runs``
# gives each plant the value and the gap ``certified.value`` and
# ``certified.gap`` give on the same seeds, and the design's value.
@pytest.mark.medium  # 6 host episodes of cstr's normal scenario
def test_host_runs_match_certified_value_and_gap():
    from target_gym.transfer.plants import list_plants

    pid = list_plants("cstr", "dev", 1)[0]
    h, kw = transfer.protocol.plant(pid), dict(method="mc", episodes=2, seed=0)
    out = transfer.protocol.runs("cstr", _OwnMemory(), [pid], ["normal"], **kw)
    for got, want in [
        (out["design"]["normal"], certified.value("cstr", _OwnMemory(), "normal", **kw)),
        (out["values"][0]["normal"], certified.value("cstr", _OwnMemory(), "normal", plant=h, **kw)),
        (out["gaps"][0]["normal"], certified.gap("cstr", _OwnMemory(), "normal", plant=h, **kw)),
    ]:  # fmt: skip
        assert (got.mean, got.se) == (pytest.approx(want.mean), pytest.approx(want.se))


# Re-audit item reaudit-s2r-4 (2026-12-26). Contract: on a seed set a value's
# se is 0 and its spread over the seeds is sample_se; protocol.saving takes the
# spread, so its interval is not zero wide. By hand: r = 0.9, se = 0.9 *
# hypot(0.05 / 0.9, 0.05 / 1.0) = hypot(0.05, 0.045) = 0.0672681; t(0.975, 7)
# = 2.364624, half-width 0.159063.
def test_saving_on_seed_sets_reads_the_spread_over_the_seeds():
    p = certified.Value(0.9, 0.0, 8, "seed_set", sample_se=0.05, df=7)
    r = certified.Value(1.0, 0.0, 8, "seed_set", sample_se=0.05, df=7)
    s, lo, hi = saving(p, r)
    assert s == pytest.approx(0.1)
    assert (s - lo, hi - s) == pytest.approx((0.159063, 0.159063), rel=1e-4)
