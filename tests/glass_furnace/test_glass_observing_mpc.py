"""The glass furnace's observation-only MPC (``glass_furnace.oracle``), the line
``scripts/record_v1.py`` records as ``mpc``.

Contract, from the v1 protocol's item 5 and ``scripts/record_v1.py``:

- It is built as ``observation_only_mpc(env, params, plan)`` and runs on the
  host: ``policy.reset()``, then ``policy(obs)``; ``tg.score`` must take it as
  a host policy, never compile it.
- It knows only what the readings say. A planned pull change is known once
  the reading of the pull planned ahead (observation 9) announces it, and its
  start is then exact: the env shows ``planned_pull(hours + notice)``, so the
  first moved reading pins where the ramp began. Before that, and on a day
  with no change, nothing is known.
- Its estimate follows the plant: on a normal day, the filter's crown reading
  stays within a few couple scatters (1 K, ``state_filter.py``) of the true
  one.
- A gas swing is never announced. The planner plans one only once most of the
  filter's weight says it has started, at the weighted onset of those that
  say so; otherwise it plans none.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import scenarios
from target_gym.experts.mpc import plan_params
from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import oracle as M
from target_gym.registry import REGISTRY

SPEC = REGISTRY["glass_furnace"]
ENV = SPEC.make_env()


def _params(name, **changes):
    s = {x.name: x for x in scenarios.suite(SPEC)}[name]
    return scenarios.params_for(SPEC, s, sensor_noise_scale=1.0, **changes)


def _held_run(params, seed, steps):
    """The plant under the reset's valve held, on ``seed``: the reset's
    observation, each step's, and the final state."""
    first, state = ENV.reset_env(jax.random.PRNGKey(seed), params)
    action = E.to_action(state.fuel, params)

    def f(s, k):
        o, s1, _, _, _ = ENV.step_env(k, s, action, params)
        return s1, o

    keys = jax.random.split(jax.random.PRNGKey(seed + 1), steps)
    state, obs = jax.jit(lambda s, k: jax.lax.scan(f, s, k))(state, keys)
    return np.asarray(first), np.asarray(obs), state


def test_a_planned_pull_change_is_known_from_its_announcement_exactly():
    # A rise starting at 9 h is announced 8 h ahead, so from 1 h on.
    p = _params("pull_up", pull_change_window_h=(9.0, 9.0))
    _, obs, state = _held_run(p, seed=3, steps=60)
    hours = np.arange(1, 61) * float(p.delta_t) / 3600.0
    tracker = M.PullAnnouncement(p)
    known = [tracker.update(h, o[9]) for h, o in zip(hours, obs)]
    first = next(i for i, k in enumerate(known) if k is not None)
    assert all(k is None for k in known[:first])
    assert hours[first] >= 1.0  # never before the notice opens
    # The env drew the start: the problem's own definition, not the tracker's.
    np.testing.assert_allclose(known[-1], float(state.events[0]), atol=1e-3)


def test_a_normal_day_announces_no_pull_change():
    p = _params("normal")
    _, obs, _ = _held_run(p, seed=5, steps=200)
    tracker = M.PullAnnouncement(p)
    hours = np.arange(1, 201) * float(p.delta_t) / 3600.0
    assert all(tracker.update(h, o[9]) is None for h, o in zip(hours, obs))


def test_a_gas_swing_is_planned_only_once_most_weight_places_it():
    now = 50.0
    onsets = jnp.array([40.0, 44.0, 60.0, 90.0])
    # Weight 0.3 on the two started: no swing planned.
    w = jnp.array([0.1, 0.2, 0.3, 0.4])
    assert float(M.planned_gas_onset(onsets, jnp.log(w), now)) >= M.NEVER
    # Weight 0.75 on them: planned at their weighted onset, (0.25 x 40 + 0.5 x 44) / 0.75.
    w = jnp.array([0.25, 0.5, 0.15, 0.1])
    got = float(M.planned_gas_onset(onsets, jnp.log(w), now))
    assert got == pytest.approx((0.25 * 40.0 + 0.5 * 44.0) / 0.75, rel=1e-6)


def test_tg_score_runs_it_on_the_host():
    from target_gym.scorecard import _form

    p = _params("normal")
    policy = M.observation_only_mpc(ENV, p, plan_params(SPEC, p), particles=8)
    assert _form(policy, True)[0] == "host"


@pytest.mark.medium
def test_the_filter_follows_the_crown_couple_on_a_normal_day():
    # 128 particles over 12 h, the valve held: the estimate's crown within 3 K
    # (three couple scatters) of the true couple, read without noise.
    p = _params("normal")
    first, obs, state = _held_run(p, seed=11, steps=360)
    f = M.ReadingsFilter(ENV, p, 128)
    fuel = float(ENV.reset_env(jax.random.PRNGKey(11), p)[1].fuel)  # held
    carry = f.start(M.OWN, jnp.asarray(first), M.NEVER)
    for y in obs:
        carry = f.step(carry, fuel, jnp.asarray(y), M.NEVER)[0]
    mean = f.averaged(carry, 12.0)
    quiet = p.replace(sensor_noise_scale=0.0)
    est = float(ENV.get_obs(mean, quiet)[0])
    true = float(ENV.get_obs(state, quiet)[0])
    assert abs(est - true) < 3.0
