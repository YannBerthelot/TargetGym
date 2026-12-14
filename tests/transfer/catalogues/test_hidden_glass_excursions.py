"""glass_furnace's hidden couples: local excursions on what the floor and crown couples
read (owner, 2026-12-08, "Hidden plants only"), written before the code.

Contract (the owner's request; sizing in docs/transfer/glass_furnace.md): a couple sits
in one spot of the bath or the crown, where a hot point or a convection plume passing
by moves its reading for a while without moving the bath. So on a hidden plant each of
the three couples (obs 0, the crown; obs 1 and 2, the floor) reads the design model's
value plus a local departure of its own: a time-correlated process with occasional
excursions, not white noise. Excursions come at random, ``EXCURSION_EVERY`` apart on
average, each of either sign, and decay over ``EXCURSION_TAU``. ``floor_excursion`` and
``crown_excursion`` are the departure's standard deviation in kelvin. At 0 the plant
is the design model bit for bit. Only the readings move: the plant itself
(``base.true_obs``) and every other observation are the design model's.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.base import true_obs
from target_gym.glass_furnace.env_jax import OBS_NAMES
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.glass_furnace import (
    EXCURSION_TAU,
    LocalGlassFurnace,
    LocalParams,
)

COUPLES = (0, 1, 2)
FLOOR, CROWN = 1.1, 2.0  # K: two different sizes, so each is checked on its own couples
EPISODES, STEPS, SETTLE = 32, 1200, 120  # 40 h each, the first 4 h (8 decays) left out


@pytest.mark.parametrize("traced", [True, False])
def test_no_excursion_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("glass_furnace")
    size = design.action_space(params).shape
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, *size), minval=-1, maxval=1)
    same_as_design(
        design, params, LocalGlassFurnace(), widen(params, LocalParams), actions, traced
    )


@pytest.fixture(scope="module")
def departures():
    """Per episode, step and couple: what the hidden couple reads minus what the
    design model's reads, both stepped on the same keys and action (reading noise
    off); and per step whether the plant and the other readings stayed the design's."""
    design, params = tg.make("glass_furnace")
    quiet = params.replace(sensor_noise_scale=0.0)
    plant = widen(quiet, LocalParams, floor_excursion=FLOOR, crown_excursion=CROWN)
    env = LocalGlassFurnace()
    action = jnp.zeros(design.action_space(params).shape, jnp.float32)
    couples = np.array(COUPLES)
    others = np.array([i for i in range(len(OBS_NAMES)) if i not in COUPLES])

    def episode(key):
        _, a = env.reset_env(key, plant)
        _, b = design.reset_env(key, quiet)

        def body(both, i):
            a, b = both
            k = jax.random.fold_in(key, i)
            seen, a, *_ = env.step_env(k, a, action, plant)
            want, b, *_ = design.step_env(k, b, action, quiet)
            same = jnp.all(seen[others] == want[others]) & jnp.all(
                true_obs(env, a, plant) == true_obs(design, b, quiet)
            )
            return (a, b), (seen[couples] - want[couples], same)

        return jax.lax.scan(body, (a, b), jnp.arange(STEPS))[1]

    keys = jax.random.split(jax.random.PRNGKey(11), EPISODES)
    gap, kept = jax.jit(jax.vmap(episode))(keys)
    return np.asarray(gap, np.float64)[:, SETTLE:], np.asarray(kept)


def test_only_the_couples_readings_move(departures):
    _, kept = departures
    assert kept.all()


def test_each_couple_departs_by_its_own_size(departures):
    # A departure's variance comes from about 32 * 1080 / 60 = 576 excursions a
    # couple; with a normal jump the variance's relative standard error is about
    # sqrt(3 / 576) = 7 %, so the sd's is about 3.6 %. Bound: 12 %, over 3 errors.
    gap, _ = departures
    sd = gap.reshape(-1, 3).std(axis=0)
    np.testing.assert_allclose(sd, [CROWN, FLOOR, FLOOR], rtol=0.12)


def test_a_departure_is_correlated_over_its_decay_and_comes_in_excursions(departures):
    gap, _ = departures
    dt = 120.0
    lag = int(round(EXCURSION_TAU / dt))
    for c in range(3):
        x = gap[:, :, c]
        x = x - x.mean()
        r = lambda k: float((x[:, :-k] * x[:, k:]).mean() / (x * x).mean())  # noqa: E731
        # Not white: one step apart a departure is nearly the same, e^(-1/15) = 0.936.
        assert r(1) > 0.9
        # One decay time apart, e^-1 = 0.368; about 2300 decay times a couple, so the
        # estimate is good to about 0.03. Bound 0.08.
        assert r(lag) == pytest.approx(np.exp(-1.0), abs=0.08)
        # Excursions, not a gaussian wander: jumps one step in EVERY / dt = 60 that
        # decay with phi = e^(-1/15) give an excess kurtosis of
        # 3 (1 - phi^2) / (p (1 + phi^2)) = 12, against 0 for a gaussian. Bound 4.
        kurt = float((x**4).mean() / (x * x).mean() ** 2 - 3.0)
        assert kurt > 4.0


def test_the_three_couples_depart_on_their_own(departures):
    gap, _ = departures
    r = np.corrcoef(gap.reshape(-1, 3).T)
    assert np.all(np.abs(r[np.triu_indices(3, 1)]) < 0.1)
