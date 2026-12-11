"""The four levers the owner added on 2026-12-08, written before the code.

Contract, from docs/proposals/glass-furnace-levers.md and the owner's picks of
2026-12-08 (checkers modelled with the timer fixed; crown cycling priced with the 1630 C
limit; a cullet silo held by supply; CO2 at the ETS's 74 EUR/t; boost and port tilt as
proposed), not from any code:

- the action is four raw values in [-1, 1]: the valve, the boost power (0 to 2.4 MW),
  the port tilt (-0.3 to 0.3) and the cullet share charged (0.10 to 0.45). The action
  that asks a valve holds the other three at design: boost off, the design tilt, the
  design cullet share;
- boost heats the glass by Joule heat, 85 % of the electricity into the melt (suppliers'
  80 to 90 %, Barroso's thesis), in the bottom half of the melt under ports 2 to 4
  (ours: the electrode zone). Within one step no other column is touched;
- the tilt moves the firing along the ports, more at the charging end when positive, the
  fuel's heat unchanged;
- the cullet silo is held by supply: it fills at the design share of the pull charged
  (its wander the old cullet walk) and is drawn by the share asked, never below empty.
  What is drawn beyond the supply is charged the gas it would have saved later, 2.5 %
  of the gas per 10 points of cullet (AGC [S22]) at the design point's gas per tonne of
  glass; a draw under the supply is credited alike;
- the crown is charged for its cycling: one campaign, 35 MEUR over 18 years [S37], times
  (s / s_ref)^2, s the hottest face's standard deviation over a day (an exponential
  moment, 24 h), s_ref the deviation of a sine 27.5 K from peak to peak, the middle of
  the 25 to 30 K swings that doubled one crown's corrosion [TR5]. The override holds the
  face 5 K under 1630 C, silica's theoretical limit [S13];
- gas is charged its price and its CO2 at the ETS's 74 EUR/t (ESMA, 2025 average), at
  56.1 t CO2 per TJ (IPCC 2006 default for natural gas); electricity at 183.7 EUR/MWh
  (Eurostat, EU non-household, H2 2025, the gas price's own release);
- the reversal stays fixed at 25 minutes. A checker node's effectiveness follows the
  regenerator efficiency of Hamzeh and Sadrameli's side-port furnace against the
  reversal time (Fig. 11, read off the figure), relative to 25 minutes, so at 25 minutes
  it is the plant's own;
- the observation gains the boost power (MW) and the silo's level (t).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import physical as P

ENV = E.GlassFurnace()
P0 = ENV.default_params


def _quiet(params=P0):
    return params.replace(walk_sd=(0.0,) * len(E.WALKS), sensor_noise_scale=0.0)


@pytest.fixture(scope="module")
def design():
    fuel, cooling, fields = E.design_state()
    return fuel, cooling, P.Fields(**{k: jnp.asarray(v) for k, v in fields.items()})


def _step(s, fuel, cooling, p, **levers):
    return P.plant_step(
        s, fuel, P0.pull, P0.cullet, P0.thickness, cooling, P0.grid, p, **levers
    )


# ---- The action


def test_the_action_is_valve_boost_tilt_and_cullet_in_the_unit_box():
    space = ENV.action_space(P0)
    assert space.shape == (4,)
    np.testing.assert_array_equal(np.asarray(space.low), -np.ones(4))
    np.testing.assert_array_equal(np.asarray(space.high), np.ones(4))
    top = jnp.ones(4)
    assert float(E.to_fuel(top[0], P0)) == pytest.approx(0.75)
    assert float(E.to_boost(top[1], P0)) == pytest.approx(2.4e6)
    assert float(E.to_tilt(top[2], P0)) == pytest.approx(0.3)
    assert float(E.to_cullet(top[3], P0)) == pytest.approx(0.45)
    assert float(E.to_boost(-top[1], P0)) == 0.0
    assert float(E.to_tilt(-top[2], P0)) == pytest.approx(-0.3)
    assert float(E.to_cullet(-top[3], P0)) == pytest.approx(0.10)


def test_asking_a_valve_holds_the_other_levers_at_design():
    a = E.to_action(jnp.asarray(0.5), P0)
    assert a.shape == (4,)
    assert float(E.to_fuel(a[0], P0)) == pytest.approx(0.5, rel=1e-6)
    assert float(E.to_boost(a[1], P0)) == 0.0
    assert float(E.to_tilt(a[2], P0)) == pytest.approx(P0.tilt, abs=1e-7)
    assert float(E.to_cullet(a[3], P0)) == pytest.approx(P0.cullet, rel=1e-6)


# ---- Boost


def test_boost_puts_85_percent_of_its_power_into_the_glass(design):
    fuel, cooling, s = design
    p = P0.plant
    off, _ = _step(s, fuel, cooling, p)
    on, books = _step(s, fuel, cooling, p, boost=2.0e6)
    gained = float(P.stored_energy(on, P0.grid, p) - P.stored_energy(off, P0.grid, p))
    assert gained == pytest.approx(0.85 * 2.0e6 * p.delta_t, rel=1e-2)
    _, books_off = _step(s, fuel, cooling, p)
    assert float(books["in"] - books_off["in"]) == pytest.approx(0.85 * 2.0e6, rel=1e-6)


def test_boost_heats_the_bottom_glass_under_ports_2_to_4_only(design):
    fuel, cooling, s = design
    p = P0.plant
    off, _ = _step(s, fuel, cooling, p)
    on, _ = _step(s, fuel, cooling, p, boost=2.0e6)
    dT = np.asarray(on.T) - np.asarray(off.T)
    a = P.layout(P0.grid)
    bay = np.full(a.nc, -1)
    bay[: a.nm] = np.asarray(a.bay)
    zone = np.isin(bay, [1, 2, 3])  # ports 2, 3 and 4
    np.testing.assert_array_equal(dT[:, ~zone], 0.0)
    assert np.all(dT[:, zone].sum(0) > 0.0)
    assert np.all(dT[-1, zone] > dT[0, zone])  # the electrodes are at the floor


# ---- Port tilt


def test_a_positive_tilt_fires_the_charging_end_harder_on_the_same_fuel(design):
    fuel, cooling, s = design
    p = P0.plant
    flat, _ = _step(s, fuel, cooling, p)
    front, _ = _step(s, fuel, cooling, p, tilt=0.3)
    back, _ = _step(s, fuel, cooling, p, tilt=-0.3)
    assert float(front.T_gas[0]) > float(flat.T_gas[0]) > float(back.T_gas[0])
    assert float(front.T_gas[-1]) < float(flat.T_gas[-1]) < float(back.T_gas[-1])
    for tilt in (-0.3, 0.0, 0.3):  # the ports share the whole firing
        assert float(jnp.sum(P.port_shares(p, tilt))) == pytest.approx(1.0, rel=1e-6)


# ---- The cullet silo


def _run(state, p, action, n):
    for k in range(n):
        _, state, _, _, _ = ENV.step_env(jax.random.PRNGKey(k), state, action, p)
    return state


def _asking(share, p, fuel=None):
    _, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    a = E.to_action(state.fuel if fuel is None else jnp.asarray(fuel), p)
    raw = 2.0 * (share - p.cullet_min) / (p.cullet_max - p.cullet_min) - 1.0
    return state, a.at[3].set(raw)


def test_the_silo_fills_at_the_supply_and_empties_at_the_draw():
    p = _quiet()
    state, a = _asking(0.45, p)
    start = float(state.silo)
    later = _run(state, p, a, 3)
    # supply 0.25 of the pull, draw 0.45 of it: 0.20 * 5.79 kg/s * 120 s a step
    assert float(later.silo) == pytest.approx(
        start - 3 * 0.20 * p.pull * 120.0, rel=1e-5
    )
    obs = ENV.get_obs(later, p)
    assert float(obs[10]) == pytest.approx(0.45, rel=1e-6)
    assert float(obs[14]) == pytest.approx(float(later.silo) / 1000.0, rel=1e-6)


def test_an_empty_silo_gives_only_what_the_supply_brings():
    p = _quiet()
    state, a = _asking(0.45, p)
    later = _run(state.replace(silo=jnp.zeros(())), p, a, 2)
    assert float(later.silo) == pytest.approx(0.0, abs=1e-3)
    assert float(ENV.get_obs(later, p)[10]) == pytest.approx(p.cullet, rel=1e-6)


def test_cullet_drawn_beyond_supply_pays_the_gas_it_would_save_later():
    p = _quiet()
    state, extra = _asking(0.35, p)
    _, held = _asking(0.25, p)
    k = jax.random.PRNGKey(5)
    _, more, _, _, _ = ENV.step_env(k, state, extra, p)
    _, same, _, _, _ = ENV.step_env(k, state, held, p)
    # The design's gas per tonne of glass, its fired energy over the pull, at the gas
    # price and its CO2; 10 points of cullet save 2.5 % of it, so a tonne of cullet
    # saves 0.25 of a tonne of glass's gas.
    fuel0 = E.design_state()[0] * float(P.mean_firing(p.plant))
    mwh_per_t = fuel0 * p.plant.LHV / p.pull / 3.6e9 * 1000.0
    per_t = 0.25 * mwh_per_t * (60.5 + 74.0 * 0.0561 * 3.6)
    tonnes = 0.10 * p.pull * 120.0 / 1000.0
    extra_cost = (
        E.compute_reward_terms(more, p)["running"]
        - E.compute_reward_terms(same, p)["running"]
    )
    assert float(extra_cost) == pytest.approx(per_t * tonnes, rel=2e-3)


# ---- The crown: cycling priced, the hot side a limit


def test_the_crown_is_charged_its_campaign_times_its_day_variance():
    p = _quiet()
    _, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    calm = state.replace(crown_var=jnp.zeros(()))
    swung = state.replace(crown_var=jnp.asarray(4.0))  # 2 K of a day's deviation
    per_step = 35e6 / (18.0 * 365.25 * 24.0) * 120.0 / 3600.0
    s_ref = 27.5 / (2.0 * math.sqrt(2.0))
    charge = (
        E.compute_reward_terms(swung, p)["running"]
        - E.compute_reward_terms(calm, p)["running"]
    )
    assert float(charge) == pytest.approx(per_step * 4.0 / s_ref**2, rel=1e-5)


def test_the_day_moment_of_a_swinging_crown_is_half_its_swing_squared():
    p = P0
    steps_per_h = 3600.0 / p.delta_t
    t = np.arange(int(12 * 24 * steps_per_h))
    hot = 1860.0 + 10.0 * np.sin(2.0 * np.pi * t / (6.0 * steps_per_h))

    def f(mv, h):
        return E.crown_moments(mv[0], mv[1], h, p), None

    (mean, var), _ = jax.lax.scan(f, (jnp.asarray(1860.0), jnp.zeros(())), hot)
    assert float(mean) == pytest.approx(1860.0, abs=1.0)
    assert float(var) == pytest.approx(50.0, rel=0.05)  # 10^2 / 2
    (_, still), _ = jax.lax.scan(f, (jnp.asarray(1860.0), jnp.asarray(50.0)),
                                 np.full_like(hot, 1860.0))  # fmt: skip
    assert float(still) < 0.01


def test_the_override_holds_the_face_5_k_under_1630_c():
    assert P0.crown_high == pytest.approx(1630.0 + 273.15)
    assert P0.override_margin == pytest.approx(5.0)


# ---- Gas with its CO2, and electricity


def test_running_charges_gas_with_its_co2_and_boost_at_the_electricity_price():
    p = _quiet()
    _, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    st = state.replace(fuel=jnp.asarray(0.45), boost=jnp.asarray(1.2e6),
                       crown_var=jnp.zeros(()))  # fmt: skip
    gas_mwh = 0.45 * float(P.mean_firing(p.plant)) * 120.0 * p.plant.LHV / 3.6e9
    co2 = 56.1 / 1000.0 * 3.6  # t per MWh
    power_mwh = 1.2e6 * 120.0 / 3.6e9
    by_hand = gas_mwh * (60.5 + 74.0 * co2) + power_mwh * 183.7
    got = float(E.compute_reward_terms(st, p)["running"])
    assert got == pytest.approx(by_hand, rel=1e-5)


# ---- The checkers against the reversal time


def test_checker_effectiveness_follows_the_reversal_time_and_is_the_plants_at_25_min():
    p = P0.plant
    assert p.reversal_period == pytest.approx(1500.0)
    assert float(P.regenerator_effectiveness(p)) == pytest.approx(p.eps_regen_node)
    long = p.replace(reversal_period=40.0 * 60.0)
    # Fig. 11: 73.4 % at 40 min; 25 min between 24 (75.15) and 28 (74.8) min.
    at_25 = 75.15 + 0.25 * (74.8 - 75.15)
    ratio = float(P.regenerator_effectiveness(long)) / p.eps_regen_node
    assert ratio == pytest.approx(73.4 / at_25, rel=1e-4)
    nodes = jnp.full((P.N_REGEN_NODES,), 1200.0)
    hot_air = P.averaged_stack(nodes, 1200.0, 8.0, 8.5, p)[1]
    cool_air = P.averaged_stack(nodes, 1200.0, 8.0, 8.5, long)[1]
    assert float(cool_air) < float(hot_air)


# ---- What the agent reads


def test_the_observation_reads_the_boost_power_and_the_silo():
    p = _quiet()
    _, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    a = E.to_action(state.fuel, p).at[1].set(0.0)  # half the boost's range
    _, new, _, _, _ = ENV.step_env(jax.random.PRNGKey(1), state, a, p)
    obs = ENV.get_obs(new, p)
    assert obs.shape == (16,)  # the chromatograph's reading follows (2026-12-11)
    assert len(E.OBS_NAMES) == 16
    assert float(obs[13]) == pytest.approx(1.2, rel=1e-6)  # MW
    assert float(obs[14]) == pytest.approx(float(new.silo) / 1000.0, rel=1e-6)
