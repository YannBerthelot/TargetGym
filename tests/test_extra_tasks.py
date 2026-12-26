"""Extra tasks (charter rule 5): kept in the registry, listed with their reason,
never scored. The benchmark is the registry minus them.

Contract, from the charter's Extra rule and Amendment 3's per-task table, not
from the code: four_tank is Extra (a lab rig with no industrial job); cstr,
unstable_cstr and compressor_surge are back in the benchmark. battery is Extra by
the owner's decision of 2026-11-15: it failed acceptance (J2), so it leaves the
core pool, the headline and the capability claims, with its code kept.
unstable_cstr was Extra from the same day (its room measured a perfect state
reading, not control) until the owner scored it in kg of polymer (2026-12-06),
so it is no longer Extra (owner, 2026-12-14). boiler_drum is Extra by the owner's
decision of 2026-11-24, as solved (charter J5): its reference costs nothing on
normal days and what room remains is worth GBP 90 to 170 a year. The same day
the owner set one rule for the radar: an Extra task carries no capability tag
and moves no spoke, four_tank included. Also on 2026-11-24 the owner sent five
aircraft tasks to Extra on the aircraft five-task review: patrol and
patrol_range_bearing as solved (a follower already holds the source's 10 ft
after the start), formation as several agents (outside the charter's one plant,
one agent), and plane3d_circle and plane3d_figure8 as solved with no airliner
duty behind them. plane_sine has been Extra since 2026-11-08 (no duty: no
source has an aircraft follow a periodic altitude) and plane_energy since the
same day; plane_energy was re-opened for a build on 2026-12-06 and parked again
on 2026-12-07 once its reference, levelling off as AIM 4-4-10 asks, left it
solved as scored (plane/EXTRA.md). Neither was re-opened since.
"""

import pytest

from target_gym import registry


def test_four_tank_is_extra_with_its_reason():
    spec = registry.get("four_tank")
    assert spec.extra and "lab" in spec.extra
    assert "four_tank" not in {s.name for s in registry.benchmark_specs()}


def test_battery_is_extra_with_its_reason():
    spec = registry.get("battery")
    assert spec.extra and "J2" in spec.extra
    assert "battery" not in {s.name for s in registry.benchmark_specs()}


def test_battery_moves_no_capability_spoke():
    """Out of the capability claims: like the first_order fixture, it keeps an
    entry in the suite and its score enters no aggregate."""
    from target_gym import suite

    assert suite.CAPABILITIES["battery"] == ()
    high = {"score": 0.9, "transient_ratio": 3.0, "oracle_transient_ratio": 3.0}
    hvac = {"score": 0.1, "transient_ratio": 1.0, "oracle_transient_ratio": 3.0}
    profile = suite.profile({"battery": high, "hvac": hvac})
    assert profile["hold"]["economic"] == pytest.approx(suite.radius(0.1))


def test_boiler_drum_is_extra_with_its_reason():
    spec = registry.get("boiler_drum")
    assert spec.extra and "solved" in spec.extra
    assert "boiler_drum" not in {s.name for s in registry.benchmark_specs()}


@pytest.mark.parametrize(
    "name, reason",
    [
        ("patrol", "solved"),
        ("patrol_range_bearing", "solved"),
        ("formation", "agent"),
        ("plane3d_circle", "duty"),
        ("plane3d_figure8", "duty"),
    ],
)
def test_the_five_reviewed_aircraft_tasks_are_extra_with_their_reason(name, reason):
    spec = registry.get(name)
    assert spec.extra and reason in spec.extra
    assert name not in {s.name for s in registry.benchmark_specs()}


@pytest.mark.parametrize(
    "name, reason", [("plane_energy", "solved"), ("plane_sine", "duty")]
)
def test_the_two_2d_aircraft_variants_are_extra_with_their_reason(name, reason):
    spec = registry.get(name)
    assert spec.extra and reason in spec.extra
    assert name not in {s.name for s in registry.benchmark_specs()}


def test_an_extra_task_carries_no_capability_tag():
    """Owner's rule, 2026-11-24: an Extra task moves no spoke."""
    from target_gym import suite

    extra = [name for name, spec in registry.REGISTRY.items() if spec.extra]
    assert {
        "four_tank",
        "battery",
        "boiler_drum",
        "patrol",
        "patrol_range_bearing",
        "formation",
        "plane3d_circle",
        "plane3d_figure8",
        "plane_energy",
        "plane_sine",
    } <= set(extra)
    assert {name: suite.CAPABILITIES[name] for name in extra} == dict.fromkeys(
        extra, ()
    )


@pytest.mark.parametrize("name", ["cstr", "compressor_surge", "ph_neutralization"])
def test_the_process_tasks_brought_back_are_in_the_benchmark(name):
    assert registry.get(name).extra is None
    assert name in {s.name for s in registry.benchmark_specs()}


def test_an_extra_task_still_builds_and_steps():
    """Extra tasks stay in the repository and keep working."""
    import jax

    spec = registry.get("four_tank")
    env, p = spec.make_env(), spec.make_test_params()
    obs, s = env.reset_env(jax.random.PRNGKey(0), p)
    obs, s, r, *_ = env.step_env(
        jax.random.PRNGKey(1), s, env.action_space(p).sample(jax.random.PRNGKey(2)), p
    )
    assert obs.shape == env.obs_shape
