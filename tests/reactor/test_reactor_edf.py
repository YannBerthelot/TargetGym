"""The reactor as EDF runs load follow (docs/proposals/reactor-plant-check.md).

Contract, from the sources the plant check cites:

- the observation carries the day's plan, the hours until each ramp starts and 0
  once it has, as the dispatch an operator gets in advance (OAPS, section 1), a day
  ahead at most;
- Tavg costs nothing within 1.6 K of its program, the black rods' dead band (IAEA
  NP-T-3.23, annex II-5.1), and the linear price past it;
- the axial-offset band (0.05 around the reference, IAEA NP-T-3.23, annex II-4.3)
  is a penalty clock since Amendment 3, tested in test_reactor_limits.py;
- Tavg under the criticality floor is a limit with a time to act: the run ends only
  once it has lasted ``floor_allowed``.

Prices by hand: Tavg at spot (owner, 2026-11-28), 0.0023 x $80/MWh x 1000 MW = $184/h
per K, $0.2556 per K over a 5 s sub-step.
"""

import jax
import numpy as np
import pytest

from target_gym.reactor import Reactor, ReactorParams
from target_gym.reactor.env import (
    check_is_terminal,
    compute_next_state,
    compute_reward_terms,
)
from target_gym.reactor.scenarios import WINDOW_DAY


def reset(seed=0):
    # On program at reset: no dilution carried over (reactor-v7's carried debt
    # would start the plant up to 0.8 K cold).
    env, p = Reactor(), ReactorParams(carried_days_range=(0.0, 0.0))
    obs, s = env.reset_env(jax.random.PRNGKey(seed), p)
    return env, p, obs, s


def test_the_observation_carries_the_hours_to_each_ramp():
    """On a load-follow day's window, its ramps 0.5 to 2 h out, inside the day the
    dispatch reads ahead (the default window's ramp lies past it since the 24 h cap
    of 2026-11-29, tested in test_reactor_dispatch_hours.py)."""
    env = Reactor()
    p = ReactorParams(carried_days_range=(0.0, 0.0), **WINDOW_DAY)
    obs, s = env.reset_env(jax.random.PRNGKey(0), p)
    assert obs.shape == (16,)
    np.testing.assert_allclose(obs[8], float(s.ramp_down_at) / 3600.0, rtol=1e-6)
    np.testing.assert_allclose(obs[9], float(s.ramp_up_at) / 3600.0, rtol=1e-6)


def test_a_ramp_that_has_started_reads_zero():
    env, p, obs, s = reset()
    later = s.replace(physics_time=int(float(s.ramp_down_at) / p.delta_t) + 12)
    obs = env.get_obs(later, p)
    assert float(obs[8]) == 0.0
    assert float(obs[9]) > 0.0


def tavg_off_by(s, kelvin):
    return s.replace(T_coolant=s.T_coolant - kelvin, T_cold=s.T_cold - kelvin)


@pytest.mark.parametrize(
    "off, expected",
    [(1.0, 0.0), (1.59, 0.0), (2.6, 0.25556), (-1.59, 0.0), (-2.6, 0.25556)],
)  # negative: hot, charged alike (the physics review's finding 1)
def test_tavg_costs_only_past_the_rods_dead_band(off, expected):
    env, p, obs, s = reset()
    terms = compute_reward_terms(tavg_off_by(s, off), p)
    assert float(terms["tracking"]) == pytest.approx(expected, rel=1e-3, abs=1e-6)


@pytest.mark.parametrize("seconds, ends", [(0.0, False), (895.0, False), (900.0, True)])
def test_the_criticality_floor_ends_the_run_only_after_its_allowed_time(seconds, ends):
    env, p, obs, s = reset()
    s = tavg_off_by(s, 30.0).replace(below_floor=s.n * 0 + seconds)
    terminated, _ = check_is_terminal(s, p)
    assert bool(terminated) is ends


def test_the_time_under_the_floor_counts_up_and_resets():
    env, p, obs, s = reset()
    hold = np.array([1.0 - 2.0 * p.rod_park, 0.0, 1.0])
    # 40 K cold, with boron trimmed so the core stays critical there: the fuel
    # dumps about 8 K of heat into colder water within the step, and at the
    # start-of-cycle MTC an untrimmed cold core heats itself back further.
    extra = p.alpha_coolant * -40.0  # reactivity the cold water adds
    cold = tavg_off_by(s, 40.0).replace(
        below_floor=s.n * 0 + 100.0, boron=s.boron - extra / p.boron_worth
    )
    s1, _ = compute_next_state(hold, cold, p, integration_method=env.integration_method)
    assert float(s1.below_floor) == pytest.approx(100.0 + p.delta_t)
    s2, _ = compute_next_state(
        hold,
        s.replace(below_floor=s.n * 0 + 100.0),
        p,
        integration_method=env.integration_method,
    )
    assert float(s2.below_floor) == 0.0
