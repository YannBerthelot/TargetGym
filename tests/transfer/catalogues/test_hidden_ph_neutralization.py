"""ph_neutralization's hidden deviation D1: coated electrodes.

Contract (ph_neutralization/PHYSICS.md, D1; ``transfer/hidden/ph_neutralization.py``):
coating and junction blockage make a real probe sluggish. Both probes (the
discharge, obs 0, and stage 1, obs 4) report through a further first-order lag
of time constant ``coating_lag`` seconds on top of the design's reading; the
reset reads as the design's (the electrode has settled on the established
plant). At 0 the plant is the design model bit for bit.

A first-order lag of time constant tau on a held input leaves exp(-t / tau) of
its starting error after t: on a plant at rest with noise-free readings, a probe
started 0.5 pH off covers all but 1/e of it in tau.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.ph_neutralization import CoatedParams, CoatedPH


@pytest.mark.parametrize("traced", [True, False])
def test_no_coating_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("ph_neutralization")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 2), minval=-1, maxval=1)
    hidden = widen(params, CoatedParams)
    same_as_design(design, params, CoatedPH(), hidden, actions, traced)


def _at_rest(lag):
    """A coated plant at rest: no upset, no buffer noise, noise-free readings."""
    _, params = tg.make("ph_neutralization")
    quiet = dict(acid_upset_size=0.0, flow_swing=0.0, q2_noise_std=0.0)
    params = params.replace(sensor_noise_scale=0.0, **quiet)
    return CoatedPH(), widen(params, CoatedParams, coating_lag=lag)


def test_the_reset_reads_as_the_design_models():
    design, params = tg.make("ph_neutralization")
    key = jax.random.PRNGKey(4)
    want, _ = design.reset_env(key, params)
    coated = widen(params, CoatedParams, coating_lag=60.0)
    got, _ = CoatedPH().reset_env(key, coated)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("lag", [30.0, 120.0])
def test_a_coated_probe_settles_as_a_first_order_lag(lag):
    env, params = _at_rest(lag)
    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, params)
    action = env.initial_action(state, params)
    start = obs[jnp.array([0, 4])]
    state = state.replace(coated=start + 0.5)
    steps = round(lag / params.delta_t)
    for i in range(steps):
        obs, state, *_ = env.step_env(jax.random.fold_in(key, i), state, action, params)
    # The plant holds its rest, so the design's readings stay at ``start``.
    left = np.asarray(obs[jnp.array([0, 4])] - start)
    np.testing.assert_allclose(left, 0.5 * math.exp(-1.0), rtol=1e-3)
