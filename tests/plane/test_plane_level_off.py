"""The 2D expert levels off as ATC asks (AIM 4-4-10): "attempt to climb/descend at
a rate of between 500 and 1,500 fpm for the last 1,000 feet" of a level change.

Contract (owner, 2026-12-06, "plane now, energy after a fix"): the recipe expert
of the 2D aircraft keeps its climb and descent within 1,500 fpm once it is within
1,000 ft of its cleared level. Observed on plane_energy's clearances, where the
shipped expert broke it (its level-off charge was all of its cost on the
2026-12-05 probe). The plant's own vertical speed is what AIM limits, so the test
reads the true state, not the expert's demand.

A few seconds over the limit as the aircraft crosses into the last 1,000 ft are
the plant answering a demand that has just dropped: the allowance is 1 % of the
steps inside the band (ours, about 4 s per clearance on a 1,800 s window of 5
clearances).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg

pytestmark = pytest.mark.medium

FPM = 0.3048 / 60.0


def _fly(seed):
    env, params = tg.make("plane_energy")
    expert = tg.make_expert("plane_energy")
    obs, state = env.reset_env(jax.random.PRNGKey(seed), params)

    def step(carry, t):
        m, s, o = carry
        a, m = expert.step(m, o)
        o, s, _, _, _ = env.step_env(
            jax.random.fold_in(jax.random.PRNGKey(seed), t), s, a, params
        )
        return (m, s, o), (s.z, s.z_dot, s.target_altitude)

    steps = jnp.arange(int(params.max_steps_in_episode))
    _, (z, z_dot, level) = jax.jit(
        lambda s, o: jax.lax.scan(step, (expert.reset(), s, o), steps)
    )(state, obs)
    return np.asarray(z), np.asarray(z_dot), np.asarray(level)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_expert_levels_off_within_aims_rate(seed):
    z, z_dot, level = _fly(seed)
    near = np.abs(level - z) < 1000.0 * 0.3048
    assert near.sum() > 100  # the window holds level changes and holds
    fast = np.abs(z_dot[near]) > 1500.0 * FPM
    assert fast.mean() <= 0.01, f"{fast.mean():.3%} of the steps inside 1,000 ft"
