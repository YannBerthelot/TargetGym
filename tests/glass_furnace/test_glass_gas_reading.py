"""The gas chromatograph the owner added on 2026-12-11, written before the code.

Contract, from the owner's pick of 2026-12-11 ("Add a gas-quality reading") and the
sources in REALITY.md section 1, not from any code:

- the observation gains the gas's net heating value as the plant's process gas
  chromatograph reads it, in the plant's own units, MJ/kg: the fuel's heating value
  times one plus the gas factor the plant fires at. It is appended, so every earlier
  channel keeps its index;
- a process chromatograph analyses discontinuously, one result a cycle of 3 to 5 min
  (Emerson 770XA, 3 min; ABB NGC8206, about 5 min): here 4 min, two control steps. A
  result reports the sample taken at its cycle's start, so it appears one cycle old and
  is held until the next. The sample line's own dead time, which no source gives, is
  taken as none (ours);
- its scatter is the analyser's repeatability over its temperature range, 0.025 % of
  the value (ABB NGC8206: 0.25 Btu at 1000 Btu), 0.0125 MJ/kg at 50 MJ/kg
  (tests/test_industrial_readings.py holds it with the other instruments);
- the reference feeds the reading forward as practice does: the gas set point is the
  energy set point over the measured net heating value (STG's energy-based control for
  glass furnaces, GWI/HVG GasqualitaetGlas, 2018, pp. 109-111). So the valve its
  balance asks, times the heating value read, holds the heat;
- the MPC's filter weighs the reading at its scatter.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import oracle as O
from target_gym.glass_furnace.physical_scenarios import GAS_STEP
from target_gym.registry import REGISTRY

SPEC = REGISTRY["glass_furnace"]
ENV = SPEC.make_env()
NAME = "gas heating value read, MJ/kg"


def _heating_value(state, p):
    """MJ/kg the plant fires at in ``state``: its LHV times one plus the gas factor."""
    gas = E.gas_factor(state.walk, state.time, state, p)
    return float(p.plant.LHV) / 1.0e6 * (1.0 + float(gas))


def test_the_reading_is_appended_after_the_earlier_channels():
    p = SPEC.make_test_params()
    _, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    assert E.OBS_NAMES.index(NAME) == len(E.OBS_NAMES) - 1 == 15
    assert ENV.get_obs(state, p).shape == (16,)


@pytest.mark.medium  # 300 steps of the 2D plant
def test_the_chromatograph_reads_the_heating_value_one_cycle_late_and_holds_it():
    # A gas swing half an hour in, so the value moves; no scatter, to read the timing.
    # With the cycle and its age both two steps, the reading at step t is the plant's
    # heating value at step 2 * (t // 2) - 2 (base.Reading: interval * (t // interval)
    # - dead_time), held for two steps.
    p = SPEC.make_test_params(
        gas_swing=GAS_STEP, pull_change_window_h=(0.5, 0.6), sensor_noise_scale=0.0
    )
    key = jax.random.PRNGKey(2)
    obs, state = ENV.reset_env(key, p)
    action = E.to_action(state.fuel, p)
    step = jax.jit(ENV.step_env)
    read, true = [float(obs[15])], [_heating_value(state, p)]
    for t in range(300):
        obs, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        read.append(float(obs[15]))
        true.append(_heating_value(state, p))
    t = np.arange(4, len(read))
    expected = np.asarray(true)[2 * (t // 2) - 2]
    assert expected.max() / expected.min() - 1.0 > 0.03  # the premise: the swing shows
    np.testing.assert_allclose(np.asarray(read)[t], expected, rtol=1e-6)


def test_the_references_balance_holds_the_heat_the_reading_reports():
    # The gas set point is the energy set point over the heating value read (STG,
    # GasqualitaetGlas pp. 109-111): the valve the balance asks times the heating value
    # read is the same at a 6 % richer or leaner gas as at nominal. The raw action maps
    # linearly to kg/s on the valve (env_jax.to_fuel).
    from target_gym.reference.rows.glass_furnace import row

    p = SPEC.make_test_params(sensor_noise_scale=0.0)
    obs, _ = ENV.reset_env(jax.random.PRNGKey(0), p)
    balance = row().balance
    nominal = float(p.plant.LHV) / 1.0e6

    def heat(g):
        o = obs.at[15].set(nominal * (1.0 + g))
        valve = float(E.to_fuel(balance(o, jnp)[0], p))
        return valve * (1.0 + g)

    assert heat(GAS_STEP) == pytest.approx(heat(0.0), rel=1e-5)
    assert heat(-GAS_STEP) == pytest.approx(heat(0.0), rel=1e-5)


@pytest.mark.medium  # 128 copies of the 2D plant over about 6 h
def test_the_filter_places_a_swing_the_chromatograph_shows():
    # A gas swing 2 to 3 h in. Two hours after its onset the reading shows a third of
    # it, 2 % of the heating value, 80 times its scatter: by then most of the filter's
    # weight says the swing has started, and its heating-value estimate is within
    # 0.5 % of the plant's (the reading's age, 4 to 6 min of a ramp of 1 % an hour, is
    # 0.1 % of it).
    n = 128
    p = SPEC.make_test_params(gas_swing=GAS_STEP, pull_change_window_h=(2.0, 3.0))
    filt = O.ReadingsFilter(ENV, p, n)
    key = jax.random.PRNGKey(4)
    y, state = ENV.reset_env(key, p)
    onset = float(state.events[1])
    carry = filt.start(O.OWN, y, jnp.float32(O.NEVER))
    action = E.to_action(jnp.float32(0.47), p)
    step = jax.jit(ENV.step_env)
    hour = float(p.delta_t) / 3600.0

    @jax.jit
    def belief(carry, hours):
        states, logw, _ = carry
        w = jax.nn.softmax(logw)
        g = jax.vmap(lambda s: E.gas_factor(s.walk, s.time, s, p))(states)
        return w @ g, jnp.sum(jnp.where(states.events[:, 1] <= hours, w, 0.0))

    checked = 0
    for t in range(int((onset + 3.0) / hour)):
        y, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        carry, _ = filt.step(carry, action, y, jnp.float32(O.NEVER))
        hours = (t + 1) * hour
        if hours >= onset + 2.0:
            mean, started = belief(carry, hours)
            true = float(E.gas_factor(state.walk, state.time, state, p))
            assert float(started) >= 0.5, hours
            assert abs(float(mean) - true) <= 0.005, hours
            checked += 1
    assert checked >= 25  # the premise: an hour of steps past onset + 2 h was read
