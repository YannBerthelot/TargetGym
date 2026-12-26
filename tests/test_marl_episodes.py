"""The multi-agent formation's episode bookkeeping (audit of 2026-12-25,
rl-api-12), from Gymnasium's and gymnax's contract for an auto-resetting step:

- a time limit is a truncation, not a termination, so a learner bootstraps
  there: ``info["truncated"]`` is true and ``info["terminated"]`` false;
- a trip that ends the episode (``continuing=False``) is a termination, also
  on the episode's last step;
- the observation before the automatic reset is kept, per agent, as
  ``info["final_observation"]``, and the returned observation is the reset's.

``FormationMARL`` itself folds both into ``dones`` and keeps no final
observation; ``target_gym.wrapper.MultiAgentEpisodes`` adds both without
touching the formation's package, which is hashed into its stamp. The small
tests run it on a stand-in with ``FormationMARL``'s interface whose numbers are
known by hand; the medium ones on the formation itself.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from target_gym.wrapper import MultiAgentEpisodes


@struct.dataclass
class TeamState:
    x: jax.Array
    time: jax.Array


@struct.dataclass
class TeamParams:
    trip_at: float = 100.0
    continuing: bool = True
    restart_in_place: bool = False
    max_steps_in_episode: int = 3


class Team:
    """Two agents, ``x`` up by 1 a step from 0; a trip at ``x >= trip_at``
    ends the episode where the plant is not continuing, as the formation's
    does (``base.failure_kernel``); ``dones`` folds it with the time limit."""

    agents = ["a", "b"]

    @property
    def default_params(self):
        return TeamParams()

    def _obs(self, x):
        return {"a": jnp.array([x]), "b": jnp.array([-x])}

    def reset(self, key, params=None):
        state = TeamState(x=jnp.float32(0.0), time=jnp.int32(0))
        return self._obs(state.x), state

    def step_env(self, key, state, actions, params=None):
        new = TeamState(x=state.x + 1.0, time=state.time + 1)
        tripped = new.x >= params.trip_at
        terminated = tripped & ~params.continuing
        done = terminated | (new.time >= params.max_steps_in_episode)
        dones = {"a": done, "b": done, "__all__": done}
        rewards = {"a": -new.x, "b": -new.x}
        return self._obs(new.x), new, rewards, dones, {"tripped": tripped}


HOLD = {"a": jnp.zeros(1), "b": jnp.zeros(1)}


def _steps(params, n):
    env, key = MultiAgentEpisodes(Team()), jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    out = []
    for _ in range(n):
        obs, state, _, dones, info = env.step(key, state, HOLD, params)
        out.append((obs, dones, info))
    return out


def test_a_time_limit_is_a_truncation_with_the_final_observation():
    *_, (obs, dones, info) = _steps(TeamParams(max_steps_in_episode=2), 2)
    assert bool(dones["__all__"])
    assert bool(info["truncated"]) and not bool(info["terminated"])
    # x = 2 before the reset, 0 after it.
    np.testing.assert_array_equal(info["final_observation"]["a"], [2.0])
    np.testing.assert_array_equal(info["final_observation"]["b"], [-2.0])
    np.testing.assert_array_equal(obs["a"], [0.0])


def test_a_step_inside_the_episode_is_neither():
    (obs, dones, info), *_ = _steps(TeamParams(max_steps_in_episode=3), 1)
    assert not bool(dones["__all__"])
    assert not bool(info["truncated"]) and not bool(info["terminated"])
    np.testing.assert_array_equal(info["final_observation"]["a"], obs["a"])


@pytest.mark.parametrize("trip_at", [1.0, 3.0], ids=["first step", "last step"])
def test_a_trip_that_ends_the_episode_is_a_termination(trip_at):
    params = TeamParams(trip_at=trip_at, continuing=False, max_steps_in_episode=3)
    *_, (_, dones, info) = _steps(params, int(trip_at))
    assert bool(dones["__all__"])
    assert bool(info["terminated"]) and not bool(info["truncated"])


def test_a_trip_in_a_continuing_plant_ends_nothing():
    params = TeamParams(trip_at=1.0, continuing=True, max_steps_in_episode=3)
    (_, dones, info), *_ = _steps(params, 1)
    assert bool(info["tripped"]) and not bool(dones["__all__"])
    assert not bool(info["terminated"]) and not bool(info["truncated"])


# --- On the formation itself (slow: its reset and step run op by op) ----------


@pytest.fixture(scope="module")
def formation():
    from target_gym.formation.marl import FormationMARL

    return MultiAgentEpisodes(FormationMARL(num_wingmen=1))


@pytest.mark.medium
def test_the_formations_time_limit_is_a_truncation(formation):
    params = formation.default_params.replace(max_steps_in_episode=1)
    key = jax.random.PRNGKey(0)
    _, state = formation.reset(key, params)
    hold = {a: jnp.zeros(3) for a in formation.agents}
    obs, _, _, dones, info = formation.step(key, state, hold, params)
    assert bool(dones["__all__"])
    assert bool(info["truncated"]) and not bool(info["terminated"])
    _, key_reset = jax.random.split(key)
    reset_obs, _ = formation.reset(key_reset, params)
    for agent in formation.agents:
        np.testing.assert_array_equal(obs[agent], reset_obs[agent])
        assert not np.array_equal(info["final_observation"][agent], obs[agent])


@pytest.mark.medium
def test_the_formations_lost_trip_is_a_termination(formation):
    # Any separation is too close: the formation trips on its first step.
    params = formation.default_params.replace(
        continuing=False, min_separation=1e9, max_steps_in_episode=5
    )
    key = jax.random.PRNGKey(2)
    _, state = formation.reset(key, params)
    hold = {a: jnp.zeros(3) for a in formation.agents}
    _, _, _, dones, info = formation.step(key, state, hold, params)
    assert bool(info["tripped"]) and bool(dones["__all__"])
    assert bool(info["terminated"]) and not bool(info["truncated"])
