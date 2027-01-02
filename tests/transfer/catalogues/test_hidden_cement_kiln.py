"""cement_kiln's documented deviation: the hot meal's temperature.

Contract (owner, 2026-12-05; ``transfer/catalogues/cement_kiln.py``): the
design's hot meal enters at 800 C, the sources give 850 to 900 C after the
lowest cyclone. The hidden kiln is the design kiln with its hot meal
``hot_meal_rise`` kelvin hotter, from its reset (the lined-out profile on that
feed) through every step. At 0 it is the design model bit for bit; the rise
is not observed.

A hidden kiln is a kiln in operation, lined out where it can run (pilot,
2026-12-07). Its reset lines it out at the nominal coal, as the design's does,
wherever that profile is inside the trips. Where it is not (a cooler drawn near
800 C leaves over 5 % free lime at the nominal coal), the reset lines it out at
the coal whose profile gives the design reset's discharge free lime.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import transfer
from target_gym.cement_kiln.env import check_is_terminal
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.cement_kiln import HotMealKiln, HotMealParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_rise_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("cement_kiln")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (12, 2), minval=-1, maxval=1)
    hidden = widen(params, HotMealParams)
    same_as_design(design, params, HotMealKiln(), hidden, actions, traced)


def test_a_rise_is_the_design_kiln_on_a_hotter_feed():
    design, params = tg.make("cement_kiln")
    hidden = widen(params, HotMealParams, hot_meal_rise=75.0)
    hotter = params.replace(T_feed=params.T_feed + 75.0)
    key = jax.random.PRNGKey(4)
    obs_h, s_h = HotMealKiln().reset_env(key, hidden)
    obs_d, s_d = design.reset_env(key, hotter)
    np.testing.assert_array_equal(np.asarray(obs_h), np.asarray(obs_d))
    a = jnp.array([0.1, -0.2])
    out_h = HotMealKiln().step_env(key, s_h, a, hidden)
    out_d = design.step_env(key, s_d, a, hotter)
    np.testing.assert_array_equal(np.asarray(out_h[0]), np.asarray(out_d[0]))
    assert float(out_h[2]) == float(out_d[2])


def test_the_rise_is_not_observed():
    _, params = tg.make("cement_kiln")
    hidden = widen(params, HotMealParams, hot_meal_rise=75.0)
    obs, _ = HotMealKiln().reset_env(jax.random.PRNGKey(0), hidden)
    assert obs.shape == (8,)


#: The solve halves the coal range (1.2 to 2.4 kg/s) 12 times, so it lands
#: within 0.0003 kg/s of the coal it seeks: well under 0.05 points of free lime.
LIME_TOLERANCE = 5e-4


def _tripped(state, params):
    return bool(check_is_terminal(state, params)[0])


def test_a_kiln_past_its_trip_at_nominal_coal_starts_at_the_designs_free_lime():
    design, params = tg.make("cement_kiln")
    key = jax.random.PRNGKey(2)
    _, at_design = design.reset_env(key, params)
    cold = params.replace(
        T_secondary_air=1103.15
    )  # an 830 C cooler, in its source range
    _, at_nominal = design.reset_env(key, cold)
    assert _tripped(at_nominal, cold)  # the case: over 5 % free lime at nominal coal

    _, state = HotMealKiln().reset_env(key, widen(cold, HotMealParams))

    assert not _tripped(state, cold)
    assert abs(float(state.lime[-1]) - float(at_design.lime[-1])) < LIME_TOLERANCE
    assert float(state.fuel) > params.fuel_nominal


@pytest.mark.medium
def test_no_hidden_kiln_starts_past_a_trip():
    _, params = tg.make("cement_kiln")
    key = jax.random.PRNGKey(0)
    tripped = []
    for split in ("dev", "test"):
        for level in (1, 2, 3):
            for pid in transfer.list_plants("cement_kiln", split, level):
                plant = transfer.plant(pid)
                p = plant.apply(params)
                _, state = jax.jit(plant.env.reset_env)(key, p)
                if _tripped(state, p):
                    tripped.append(pid)
    assert tripped == []


def test_a_restart_after_a_trip_lines_out_on_the_plants_own_feed():
    # Contract (base.failure_kernel): a continuing task's restart after a trip
    # is a fresh draw of the plant's own reset, so it lines the kiln out on the
    # plant's hot meal, ``T_feed`` raised once by ``hot_meal_rise``. The lined-
    # out profile does not depend on the key, so the restart's profile is the
    # reset's. Full coal and full speed overheat the burning zone.
    env, p = transfer.make_plant("cement_kiln", "dev", 0, 1)
    assert p.continuing and float(p.hot_meal_rise) > 0  # the case: a hot meal
    key = jax.random.PRNGKey(0)
    _, reset = env.reset(key, p)
    step = jax.jit(env.step)
    state, tripped = reset, False
    for _ in range(400):
        key, k = jax.random.split(key)
        out = step(k, state, jnp.array([1.0, 1.0]), p)
        state, tripped = out[1], bool(out[-1]["tripped"])
        if tripped:
            break
    assert tripped
    # One kelvin of feed moves the profile by about one kelvin; float rounding
    # between the compiled step and the reset is far below that.
    np.testing.assert_allclose(
        np.asarray(state.T_solid), np.asarray(reset.T_solid), atol=1e-2
    )
    assert float(state.fuel) == float(reset.fuel)
