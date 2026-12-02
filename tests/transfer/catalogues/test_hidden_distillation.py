"""distillation's hidden deviation, tray temperature with column pressure (D1).

Contract (distillation/PHYSICS.md D1; Riggs [D3]; Linsley, OGJ 1997): a column
running ``pressure_offset`` off its curve's pressure has its stage-15 tray
(observation 6) moved as a measured hydrocarbon tray moves with pressure. At 0
the plant is the design model bit for bit. Nothing else in the observation
moves, and the pressure itself is not observed.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.base import true_obs
from target_gym.pc_gym.distillation.env_jax import DistillationColumn
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.distillation import (
    TRAY,
    PressureColumn,
    PressureParams,
)

# Linsley's de-ethanizer bottoms: 191.7 F (361.872 K) at 400 psia, 195.1 F
# (363.761 K) at 440 psia. Worked by hand: 363.761 / 361.872 = 1.005220.
LINSLEY_RATIO = 1.005220


@pytest.mark.parametrize("traced", [True, False])
def test_design_pressure_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("distillation")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, 2), minval=-1, maxval=1)
    hidden = widen(params, PressureParams)
    same_as_design(design, params, PressureColumn(), hidden, actions, traced)


def _readings(offset):
    design, params = tg.make("distillation")
    env = PressureColumn()
    plant = widen(params, PressureParams, pressure_offset=offset)
    obs, state = env.reset_env(jax.random.PRNGKey(3), plant)
    return np.asarray(obs), np.asarray(design.get_obs(state, params)), env, state, plant


def test_ten_percent_more_pressure_moves_the_tray_as_linsleys_did():
    hidden, design, env, state, plant = _readings(0.10)
    np.testing.assert_allclose(hidden[TRAY] / design[TRAY], LINSLEY_RATIO, rtol=2e-6)
    lower, _, _, _, _ = _readings(-0.07)
    assert lower[TRAY] < design[TRAY] < hidden[TRAY]


def test_the_pressure_moves_the_tray_alone_and_is_not_observed():
    hidden, design, env, state, plant = _readings(0.07)
    others = np.arange(hidden.size) != TRAY
    np.testing.assert_array_equal(hidden[others], design[others])
    shape = DistillationColumn().observation_space(plant).shape
    assert env.observation_space(plant).shape == shape == hidden.shape
    # The tray's own temperature moves, not only its instrument.
    plant_now = np.asarray(true_obs(env, state, plant))
    design_now = np.asarray(true_obs(DistillationColumn(), state, plant))
    assert plant_now[TRAY] > design_now[TRAY]
