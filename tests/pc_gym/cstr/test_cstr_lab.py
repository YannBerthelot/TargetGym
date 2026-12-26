"""cstr's lab: conversion and feed strength sampled once a shift (cstr-v2).

Contract (owner, 2026-12-26, "Once a shift, held"; audit tasks-process-3):
- a lab sample of the reactor's reactant concentration C_a and of the feed's
  strength is taken at the reset and every 8 h of plant time after it, and held
  in the plant's own state until the next one: observation channels 5 and 6;
- a window (960 steps of 15 s, 4 h) sees one sample, the reset's;
- the lab's noise is held with the sample (ours; the 8 h interval is unsourced);
- the measured reward (``info["measured_reward"]``, what a learner trains on)
  reads the lab's values, not the plant's hidden ones; the scored reward reads
  the plant's.

Oracles: the plant's own C_a and the event's feed strength at the sample's step,
read at sensor noise scale 0.
"""

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.base import measured_reward
from target_gym.pc_gym.cstr.env import events
from target_gym.registry import REGISTRY

SPEC = REGISTRY["cstr"]
ENV = SPEC.make_env()
STEP = jax.jit(ENV.step_env)
#: 8 h at the plant's 15 s step.
SHIFT_STEPS = 8 * 60 * 4


def _params(**kw):
    return SPEC.make_test_params().replace(**kw)


def _feed_strength(state, p):
    return float(events(state, p, state.time * p.delta_t)[1])


def _run(state, p, steps):
    def body(s, k):
        action = ENV.initial_action(s, p)
        obs, s, *_ = ENV.step_env(k, s, action, p)
        return s, obs

    keys = jax.random.split(jax.random.PRNGKey(4), steps)
    return jax.jit(lambda s: jax.lax.scan(body, s, keys))(state)


def test_the_reset_takes_a_lab_sample_of_the_plant():
    p = _params(sensor_noise_scale=0.0)
    obs, state = ENV.reset_env(jax.random.PRNGKey(0), p)
    assert obs.shape == (7,)
    np.testing.assert_allclose(float(obs[5]), float(state.C_a), rtol=1e-6)
    np.testing.assert_allclose(float(obs[6]), _feed_strength(state, p), rtol=1e-6)


def test_a_sample_and_its_noise_hold_through_the_shift():
    p = _params(max_steps_in_episode=10 * SHIFT_STEPS)
    _, state = ENV.reset_env(jax.random.PRNGKey(1), p)
    first = ENV.get_obs(state, p)
    _, obs = _run(state, p, SHIFT_STEPS - 1)
    obs = np.asarray(obs)
    np.testing.assert_array_equal(obs[:, 5], np.full(len(obs), float(first[5])))
    np.testing.assert_array_equal(obs[:, 6], np.full(len(obs), float(first[6])))


def test_the_next_sample_is_taken_a_shift_later():
    p = _params(sensor_noise_scale=0.0, max_steps_in_episode=10 * SHIFT_STEPS)
    _, state = ENV.reset_env(jax.random.PRNGKey(2), p)
    later, obs = _run(state, p, SHIFT_STEPS)
    assert int(later.time) == SHIFT_STEPS
    np.testing.assert_allclose(float(obs[-1, 5]), float(later.C_a), rtol=1e-6)
    np.testing.assert_allclose(float(obs[-1, 6]), _feed_strength(later, p), rtol=1e-6)
    assert float(obs[-1, 5]) != float(obs[-2, 5])


def test_the_measured_reward_reads_the_lab_and_the_score_the_plant():
    p = _params(sensor_noise_scale=0.0)
    _, state = ENV.reset_env(jax.random.PRNGKey(3), p)
    richer = state.replace(C_a=state.C_a - 0.05)  # the plant converts more
    no = jnp.asarray(False)

    def measured(s):
        r = ENV.compute_reward(s, p)
        return float(measured_reward(ENV, s, no, r, p))

    # The hidden concentration moves the score, not what the plant can measure.
    assert float(ENV.compute_reward(richer, p)) != float(ENV.compute_reward(state, p))
    assert measured(richer) == measured(state)
    # A different lab result does move it.
    assert measured(state.replace(lab_C_a=state.lab_C_a - 0.05)) != measured(state)
