"""Physics validation for the single-zone building HVAC model.

Enforces ``src/target_gym/hvac/PHYSICS.md``. Assertions are emergent figures of
merit checked against published values for a well-insulated heavyweight
dwelling -- time constant, design heat load, free-float drift -- plus
structural invariants that need no source (energy-balance signs, monotonicity,
node ordering).
"""

import jax
import jax.numpy as jnp
import pytest

from target_gym.hvac.env import (
    HVACParams,
    compute_next_state,
    hour_of_day,
    internal_gain,
    is_occupied,
    outdoor_temperature,
    solar_gain,
    solve_air_and_surface,
    split_gains,
    steady_state,
    total_heat_loss_coefficient,
    zone_conductances,
)
from target_gym.hvac.env_jax import BuildingHVAC

# The 5R1C mass beside the separate TABS slab is ISO 13790's "light" class
# (owner, 2026-11-25 and 2026-11-26, the hvac review's finding 5). ISO
# 13790:2008 Table 12 sets the class capacities per floor area: very light 80,
# light 110, medium 165 kJ/(m^2 K). On this zone's 150 m^2 and the hand-derived
# 159.4 W/K (test_hvac_storey_and_storage.py), the light mass's time constant
# lies strictly between its two neighbours': 80e3 * 150 / 159.4 / 3600 = 20.9 h
# and 165e3 * 150 / 159.4 / 3600 = 43.1 h, rounded inward so neither neighbour
# passes. The slab carries the building's heavy store, and test_hvac_reality.py
# checks its own time constant.
TAU_RANGE_H = (21.0, 43.0)
DESIGN_LOAD_RANGE_W_PER_M2 = (25.0, 55.0)
HEATER_MARGIN_RANGE = (1.3, 2.0)


@pytest.fixture(scope="module")
def params():
    return HVACParams()


def _steady_free_float(params, hours, T_out_fixed, T_start=20.0):
    """Free-float (no heating) with a constant outdoor temperature."""
    env = BuildingHVAC()
    steps = int(hours * 3600 / params.delta_t)
    p = params.replace(
        max_steps_in_episode=steps + 1,
        T_out_amplitude=0.0,
        T_out_mean=T_out_fixed,
        T_out_noise_std=0.0,
        gain_occupied=0.0,
        gain_unoccupied=0.0,
        solar_peak=0.0,
    )
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, p)
    state = state.replace(T_mass=T_start, T_core=T_start, weather_dev=0.0)
    _jstep = jax.jit(env.step_env)
    for _ in range(steps):
        _, state, _, terminated, _ = _jstep(key, state, jnp.array([-1.0]), p)
        if bool(terminated):
            break
    return state


# ---------------------------------------------------------------------------
# 1. Structural invariants (first principles)
# ---------------------------------------------------------------------------


def test_conductances_are_positive_and_ordered(params):
    """Film conductances dwarf envelope losses -- that is what 5R1C encodes."""
    c = zone_conductances(params)
    for name, value in c.items():
        assert value > 0.0, f"{name} = {value}"
    # Internal surface coupling is far stronger than heat loss to outdoors.
    assert c["H_tr_is"] > 10 * c["H_tr_op"]
    assert c["H_tr_ms"] > 10 * c["H_tr_op"]


def test_envelope_series_split_is_consistent(params):
    """1/H_tr_op = 1/H_tr_em + 1/H_tr_ms, the standard's series decomposition."""
    c = zone_conductances(params)
    reconstructed = 1.0 / (1.0 / c["H_tr_em"] + 1.0 / c["H_tr_ms"])
    assert reconstructed == pytest.approx(c["H_tr_op"], rel=1e-6)


def test_air_sits_between_outdoor_and_mass_when_heating_is_off(params):
    """With no heat input the air must lie between the two things driving it."""
    T_air, T_surface = solve_air_and_surface(
        T_mass=20.0, T_core=20.0, T_out=0.0, phi_st=0.0, phi_ia=0.0, params=params
    )
    assert 0.0 < T_air < 20.0
    assert 0.0 < T_surface < 20.0
    # The surface is closer to the mass than the air is (it couples to it directly).
    assert T_surface > T_air


def test_heating_raises_air_temperature(params):
    """Monotonicity: a warmer slab core, warmer air."""
    temps = [
        solve_air_and_surface(20.0, core, 0.0, 0.0, 0.0, params)[0]
        for core in (20.0, 25.0, 30.0)
    ]
    assert temps[0] < temps[1] < temps[2]


def test_colder_outdoors_lowers_air_temperature(params):
    temps = [
        solve_air_and_surface(20.0, 25.0, t, 0.0, 0.0, params)[0]
        for t in (-10.0, 0.0, 10.0)
    ]
    assert temps[0] < temps[1] < temps[2]


def test_gain_split_follows_the_iso_convention(params):
    """The node shares sum to the total *minus* the glazing re-transmission.

    ISO 13790 withholds ``H_tr_w / (9.1 * A_tot)`` of the remainder -- the
    radiant fraction absorbed by the windows and passed straight back
    outdoors. Asserting plain conservation would be asserting a different
    standard than the one implemented.
    """
    phi_int, phi_sol = 1200.0, 3000.0
    phi_ia, phi_st, phi_m = split_gains(phi_int, phi_sol, params)
    c = zone_conductances(params)
    remainder = 0.5 * phi_int + phi_sol
    withheld = remainder * c["H_tr_w"] / (9.1 * c["A_tot"])
    assert phi_ia + phi_st + phi_m == pytest.approx(
        phi_int + phi_sol - withheld, rel=1e-6
    )
    assert all(x >= 0.0 for x in (phi_ia, phi_st, phi_m))
    # The withheld share is a small correction, not a leak of most of the gain.
    assert 0.0 < withheld < 0.05 * (phi_int + phi_sol)


def test_mass_node_is_driven_toward_its_surroundings(params):
    """The mass warms when the zone is hotter than it, and cools when colder.

    Compared at a fixed heat input: what matters is the *sign of the gradient*
    between the mass and everything around it, so both cases use the same
    (zero) heating and the same weather.
    """
    from target_gym.hvac.env import compute_velocity

    cold_outdoors = params.replace(T_out_mean=0.0, T_out_amplitude=0.0)

    def dT_mass(T_mass, p):
        v, _ = compute_velocity(
            jnp.array([T_mass, 20.0]),
            action=params.T_supply_min,
            time=40,
            weather_dev=0.0,
            params=p,
        )
        return float(v[0])

    # A mass far below its surroundings warms; far above, it cools.
    assert dT_mass(-20.0, cold_outdoors) > 0.0
    assert dT_mass(30.0, cold_outdoors) < 0.0
    # And the drive is monotone in the gradient.
    assert dT_mass(-20.0, cold_outdoors) > dT_mass(0.0, cold_outdoors)


# ---------------------------------------------------------------------------
# 2. Schedules and disturbances
# ---------------------------------------------------------------------------


def test_hour_of_day_wraps_over_a_day(params):
    steps_per_day = int(86400 / params.delta_t)
    assert float(hour_of_day(0, params)) == pytest.approx(0.0)
    assert float(hour_of_day(steps_per_day // 2, params)) == pytest.approx(12.0)
    assert float(hour_of_day(steps_per_day, params)) == pytest.approx(0.0)


def test_occupancy_follows_the_schedule(params):
    steps_per_hour = int(3600 / params.delta_t)
    night = 3 * steps_per_hour
    midday = 13 * steps_per_hour
    assert not bool(is_occupied(night, params))
    assert bool(is_occupied(midday, params))


# The week (hvac-v2, audit tasks-energy-6): step 0 is a Monday 00:00, and
# Saturday and Sunday (days 5 and 6 of every week from step 0) are unoccupied
# and priced valle all day, as Spain's 2.0TD tariff prices weekends. Hand
# values: a day is 96 steps of 15 min, so Saturday noon is step 5 x 96 + 48.
DAY = 96
HOUR = 4


@pytest.mark.parametrize(
    "day, hour, occupied",
    [
        (0, 13, True),
        (4, 13, True),
        (5, 13, False),
        (6, 9, False),
        (7, 13, True),
        (12, 13, False),
    ],
)
def test_the_office_is_empty_at_weekends(params, day, hour, occupied):
    assert bool(is_occupied(day * DAY + hour * HOUR, params)) is occupied


@pytest.mark.parametrize(
    "day, hour, price",
    [
        (4, 12, 0.263),
        (5, 12, 0.139),
        (5, 20, 0.139),
        (6, 11, 0.139),
        (7, 12, 0.263),
        (13, 19, 0.139),
    ],
)
def test_weekends_are_priced_valle_all_day(params, day, hour, price):
    from target_gym.hvac.env import electricity_price

    t = day * DAY + hour * HOUR
    assert float(electricity_price(t, params)) == pytest.approx(price)


@pytest.mark.parametrize(
    "day, hour, hours",
    [
        (4, 22, 2.0),  # Friday llano ends at midnight, the weekend's valle starts
        (5, 0, 56.0),  # Saturday 00:00 to Monday 08:00, when llano starts
        (6, 20, 12.0),
        (6, 23, 9.0),  # Monday's night is valle too: no change at midnight
        (0, 3, 5.0),
        (7, 9, 1.0),
    ],
)
def test_the_price_clock_counts_across_the_weekend(params, day, hour, hours):
    from target_gym.hvac.env import hours_to_price_change

    t = day * DAY + hour * HOUR
    assert float(hours_to_price_change(t, params)) == pytest.approx(hours)


def test_the_days_before_step_0_are_working_days(params):
    """The reset settles the building on the working day it has been running
    (``env_jax.reset_env``): the day before step 0 keeps its office hours."""
    assert bool(is_occupied(-DAY + 13 * HOUR, params))


def test_internal_gain_is_higher_when_occupied(params):
    steps_per_hour = int(3600 / params.delta_t)
    assert float(internal_gain(13 * steps_per_hour, params)) > float(
        internal_gain(3 * steps_per_hour, params)
    )


def test_solar_gain_is_zero_at_night_and_peaks_midday(params):
    steps_per_hour = int(3600 / params.delta_t)
    assert float(solar_gain(2 * steps_per_hour, params)) == pytest.approx(0.0)
    assert float(solar_gain(23 * steps_per_hour, params)) == pytest.approx(0.0)
    midday = float(solar_gain(13 * steps_per_hour, params))
    assert midday > 0.0
    assert midday > float(solar_gain(8 * steps_per_hour, params))


def test_outdoor_temperature_is_coldest_before_dawn(params):
    steps_per_hour = int(3600 / params.delta_t)
    pre_dawn = float(outdoor_temperature(3 * steps_per_hour, 0.0, params))
    afternoon = float(outdoor_temperature(15 * steps_per_hour, 0.0, params))
    assert pre_dawn < afternoon
    assert afternoon == pytest.approx(
        params.T_out_mean + params.T_out_amplitude, abs=0.1
    )


# ---------------------------------------------------------------------------
# 3. Validation against published building data (PHYSICS.md §2)
# ---------------------------------------------------------------------------


def test_the_mass_beside_the_slab_has_a_light_class_time_constant(params):
    """tau = C_m / H lies between the very light and the medium classes' at
    this envelope (ISO 13790 Table 12): the light class, tens of hours."""
    c = zone_conductances(params)
    tau_h = c["C_m"] / total_heat_loss_coefficient(params) / 3600.0
    assert TAU_RANGE_H[0] < tau_h < TAU_RANGE_H[1], f"tau = {tau_h:.1f} h"


def test_design_heat_load_matches_a_well_insulated_building(params):
    """Load at -10 C outdoor / 20 C indoor should be 25-55 W/m^2."""
    H = total_heat_loss_coefficient(params)
    load_per_m2 = H * (20.0 - (-10.0)) / params.A_floor
    assert (
        DESIGN_LOAD_RANGE_W_PER_M2[0] < load_per_m2 < DESIGN_LOAD_RANGE_W_PER_M2[1]
    ), f"{load_per_m2:.1f} W/m2"


def test_heating_capacity_holds_setpoint_on_a_design_day(params):
    """The slab must be able to hold 20 C at -10 C outdoors within the
    valve's range."""
    *_, T_supply = steady_state(params, -10.0, 20.0)
    assert params.T_supply_min < float(T_supply) < params.T_supply_max


def test_free_float_drifts_slowly_overnight(params):
    """A heavyweight building loses only a few K over an unheated night."""
    state = _steady_free_float(params, hours=8.0, T_out_fixed=0.0, T_start=20.0)
    drop = 20.0 - float(state.T_mass)
    assert 1.0 < drop < 8.0, f"dropped {drop:.1f} K in 8 h"


def test_free_float_falls_toward_outdoors_until_frost_protection_holds(params):
    """Left alone at 0 C outdoors for 800 h, far past the 200 h time constant,
    the zone falls from 20 C toward outdoors until the plant's frost protection
    takes over below 4.4 C [1]: it ends cold, below the comfort band, and not
    far under the frost threshold."""
    state = _steady_free_float(params, hours=800.0, T_out_fixed=0.0, T_start=20.0)
    assert params.frost_on - 1.0 < float(state.T_air) < params.band_low - 5.0


# ---------------------------------------------------------------------------
# 4. Task interface
# ---------------------------------------------------------------------------


def test_observation_hides_the_thermal_mass(params):
    """The mass governs the response and must not be observable.

    obs = [T_air, T_out, T_out_24h, T_core, T_return, T_supply, sin_h, cos_h,
    band_centre].
    """
    env = BuildingHVAC()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    state = state.replace(T_mass=1234.5, T_surface=6789.0, weather_dev=4321.0)
    obs = env.get_obs(state, params)
    for hidden in (1234.5, 6789.0, 4321.0):
        assert not bool(jnp.any(jnp.isclose(obs, hidden))), (
            f"hidden state {hidden} leaked into the observation"
        )


def test_action_maps_to_the_heating_range(params):
    # With a source large enough to follow the valve: since 2026-11-23 the source
    # has a size, and at +1 the plant's own gives cooler water than the valve asks
    # (tests/hvac/test_hvac_job.py).
    params = params.replace(source_capacity=1000.0)
    env = BuildingHVAC()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    for raw, expected in ((-1.0, params.T_supply_min), (1.0, params.T_supply_max)):
        new_state, _ = compute_next_state(raw, state, params, jax.random.PRNGKey(0))
        assert float(new_state.T_supply) == pytest.approx(expected, abs=1e-3)


# ── The step is exact on the linear network ─────────────────────────────────
#
# Contract (owner, 2026-11-24, "Exact step for linear parts"): the two slow
# nodes are a linear network while the supply, the weather and the gains are
# held and the slab's heat stays in one regime, so the plant's step lands on
# that network's exact solution whatever its length. The oracle is SciPy's
# LSODA on the plant's own field (``compute_velocity``) in float64, which
# shares nothing with the plant's integrator.


@pytest.mark.parametrize("hours", [0.25, 6.0])
def test_a_step_lands_on_the_networks_exact_solution_whatever_its_length(hours):
    import numpy as np
    from scipy.integrate import solve_ivp

    from target_gym.hvac.env import (
        compute_velocity,
        outdoor_mean_ahead,
        slab_heat,
        source_size,
    )

    try:
        from jax import enable_x64
    except ImportError:  # JAX 0.6
        from jax.experimental import enable_x64

    with enable_x64():
        p = HVACParams(delta_t=3600.0 * hours, T_out_noise_std=0.0)
        env = BuildingHVAC()
        _, state = env.reset_env(jax.random.PRNGKey(0), p)
        state = jax.tree_util.tree_map(
            lambda leaf: (
                leaf.astype(jnp.float64)
                if jnp.issubdtype(leaf.dtype, jnp.floating)
                else leaf
            ),
            state.replace(weather_dev=jnp.zeros(()), frost=jnp.zeros(())),
        )
        # Water at 24 C, a little above the slab: heat in proportion to the gap.
        T_supply = 24.0
        raw = (
            2.0 * (T_supply - p.T_supply_min) / (p.T_supply_max - p.T_supply_min) - 1.0
        )
        new, _ = compute_next_state(
            raw, state, p, jax.random.PRNGKey(1), env.integration_method
        )

        def rate(t, x):
            return np.asarray(
                compute_velocity(
                    jnp.asarray(x),
                    T_supply,
                    state.time,
                    0.0,
                    p,
                    outdoor_mean_ahead(state.T_out_level, 1, p),
                )[0]
            )

        solved = solve_ivp(
            rate,
            (0.0, p.delta_t),
            [float(state.T_mass), float(state.T_core)],
            method="LSODA",
            rtol=1e-12,
            atol=1e-12,
        ).y[:, -1]
        # One regime throughout: the slab takes heat, below the source's size.
        for core in (state.T_core, new.T_core):
            assert 0.0 < float(slab_heat(T_supply, core, p)) < float(source_size(p))
    # Kelvin, on values of about 20: LSODA's 1e-12 relative and float64 rounding.
    np.testing.assert_allclose([new.T_mass, new.T_core], solved, rtol=0, atol=1e-9)
