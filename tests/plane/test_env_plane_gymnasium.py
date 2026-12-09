import pytest

from target_gym.plane.env import (
    PlaneParams,
    compute_reward,
)
from target_gym.plane.env_jax import Airplane2D as _Plane
from target_gym.wrapper import GymnasiumEnv


def Airplane2D(env_params=None, render_mode=None):
    return GymnasiumEnv(_Plane(), env_params, render_mode)


def test_a_reset_scores_a_scalar_reward_between_zero_and_one():
    env = Airplane2D()
    obs, info = env.reset()
    env_params = PlaneParams(reward_version=1)
    reward = compute_reward(state=env.state, params=env_params)
    assert reward.shape == ()
    # 1 exactly when the hold starts on its level (Amendment 2 rule 17).
    assert 1 >= reward > 0


def test_idle_on_a_level_pitch_demand_slows_the_engine_and_lowers_the_nose():
    # Still air: the assertion is about the elevator, not a gust.
    env = Airplane2D(env_params=PlaneParams(turbulence_sigma=0.0))
    obs, info = env.reset(seed=42)
    # Idle and a level pitch demand, below the reset's trim pitch (the hold
    # starts established, Amendment 2 rule 17).
    action = (-1.0, 0)
    state = env.state
    # Perform the step transition.
    n_obs, reward, terminated, truncated, new_info = env.step(action)
    new_state = env.state
    assert new_state.x > state.x
    assert float(new_state.x_dot) == pytest.approx(float(state.x_dot), rel=0.1)
    assert new_state.z_dot < state.z_dot
    if new_state.z_dot <= 0:
        assert new_state.z <= state.z
    else:
        assert new_state.z > state.z

    assert new_state.power < state.power
    assert new_state.time == state.time + 1
    assert new_state.theta < state.theta
    assert new_state.gamma < state.gamma
