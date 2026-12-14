"""unstable_cstr's observation-only MPC (v1 item 5; 2026-12-05 room probe).

Contract, from the task's observation (``get_obs``: the zone thermocouple, the
initiator pump's own rate, the setpoint) and the v1 protocol's reading of
item 5 (the MPC reads the observation only):

- What the controller reads exactly it is told: the setpoint (obs 2) and the
  initiator feed it last ran (obs 1, percent of its span). The belief's
  setpoint is the reading, whatever grade or event the reset drew.
- The scenario's event (feed warming, efficiency lost, feed rise) is neither
  scheduled nor known: in the belief it is present and lasting, its size a
  random walk whose variance over the episode is the scenario's event size
  squared; none on a day without it. The feed's wander is held still in the
  model and read as part of the feed's warming: that walk adds a variance that
  reaches the wander's amplitude squared over a quarter of its period, so the
  filter follows a drift that is coherent, not a walk.

Expected values by hand from the scenario sizes and the params.
"""

import math

import jax
import pytest

from target_gym.pc_gym.unstable_cstr.env import UnstableCSTRParams, events
from target_gym.pc_gym.unstable_cstr.env_jax import UnstableCSTR

P = UnstableCSTRParams()


@pytest.mark.parametrize("step", [0, 900, 1799])
def test_the_belief_reads_the_setpoint_and_the_initiator_it_ran(step):
    from target_gym.pc_gym.unstable_cstr.oracle import observed

    p = P.replace(setpoint_step=24.0)
    env = UnstableCSTR()
    obs, s = env.reset_env(jax.random.PRNGKey(2), p)
    obs = obs.at[1].set(37.0).at[2].set(537.0)
    s = s.replace(time=step)
    known = observed(p)["known"](s, obs)
    assert float(known.I_f) == pytest.approx(0.37 * P.I_f_max, rel=1e-6)
    # The setpoint the model steps toward is the reading, now and later.
    for second in (step, step + 500):
        assert float(events(known, p, second)[0]) == pytest.approx(537.0, rel=1e-7)
    assert float(known.target_T) == pytest.approx(537.0, rel=1e-7)


@pytest.mark.parametrize(
    "overrides, field, size",
    [
        ({"efficiency_drop": 0.2}, "event_size[2]", 0.2),
        ({"feed_flow_step": 0.1}, "event_size[3]", 0.1),
        ({}, "event_size[2]", 0.0),
    ],
)
def test_an_event_walks_by_its_size_over_the_episode(overrides, field, size):
    from target_gym.pc_gym.unstable_cstr.oracle import observed

    walk = observed(P.replace(**overrides))["random_walk"]
    assert walk[field] == pytest.approx(size / math.sqrt(1800), abs=1e-12)


@pytest.mark.parametrize("step", [0.0, 5.0])
def test_the_feeds_warming_walks_by_its_event_and_the_wanders_top_rate(step):
    from target_gym.pc_gym.unstable_cstr.oracle import observed

    walk = observed(P.replace(feed_T_step=step))["random_walk"]
    # The wander, 1 K over 600 s: a variance of 1 K^2 over 150 one-second steps.
    top = 1.0 / math.sqrt(150.0)
    want = math.sqrt((step / math.sqrt(1800)) ** 2 + top**2)
    assert walk["event_size[1]"] == pytest.approx(want, rel=1e-12)
    assert "feed_phase" not in walk


def test_an_event_in_the_belief_is_present_and_lasts():
    from target_gym.pc_gym.unstable_cstr.oracle import observed

    p = P.replace(feed_T_step=5.0)
    env = UnstableCSTR()
    obs, s = env.reset_env(jax.random.PRNGKey(5), p)
    known = observed(p)["known"](s.replace(event_size=s.event_size.at[1].set(3.0)), obs)
    calm = known.replace(event_size=known.event_size.at[1].set(0.0))
    for second in (0.0, 10.0, 1799.0):
        warm = events(known, p, second)[1] - events(calm, p, second)[1]
        assert float(warm) == pytest.approx(3.0, rel=1e-6)


def test_the_model_resets_and_steps_with_the_wander_held_still():
    """The filter's model is a plant it can reset and step (the estimator draws
    its prior from 1,024 resets): its wander moves the feed under 1e-3 K over
    an episode."""
    import jax.numpy as jnp

    from target_gym.pc_gym.unstable_cstr.env import feed_temperature
    from target_gym.pc_gym.unstable_cstr.oracle import without_events

    m = without_events(P.replace(feed_T_step=5.0))
    obs, s = UnstableCSTR().reset_env(jax.random.PRNGKey(1), m)
    assert bool(jnp.all(jnp.isfinite(obs)))
    drift = feed_temperature(1.0, m, 1800.0) - feed_temperature(1.0, m, 0.0)
    assert abs(float(drift)) < 1e-3
