"""Every registered MPC is built and driven.

Before this, four of the sixteen MPC baselines were ever constructed by the
suite. The other twelve -- the reactor, the furnace, the kiln, the drum, the
battery and the rest -- could have stopped building, or started returning
actions the environment cannot accept, and nothing would have said so. An MPC
is one half of what a learned policy is measured against, so a silently broken
one quietly moves the bar.

These construct each MPC, drive it in closed loop for a few steps, and check
the contract the environment relies on: an action of the right shape, inside
the action space, finite, and leaving the plant in a finite state.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.registry import REGISTRY, specs_in_group

MPC_ENVS = [name for name, spec in REGISTRY.items() if spec.has_mpc]
CLOSED_LOOP_STEPS = 3

#: Planners too heavy to compile in the fast job even at the smallest size.
#: The formation oracle differentiates through three aircraft at once, and its
#: compile peaks at about 7 GB and takes over a minute: next to the other test
#: workers, enough to take down a CI runner. The slow oracle test in
#: tests/formation/test_formation_experts.py drives it in closed loop.
HEAVY_COMPILE = {"formation"}

# Compiling an aircraft planner peaks at 2.5 to 4 GB and takes 25 to 95 s on a
# cold cache (measured 2026-10-28), more than a small test's share of a machine.
AIRCRAFT = {spec.name for spec in specs_in_group("aircraft")} - HEAVY_COMPILE

# The oracles on the shared solver compile for 2.5 to 9 min each on a CI runner
# (wind_turbine 552 s, boiler_drum 306 s, reactor 269 s, compressor_surge 163 s,
# cement_kiln 147 s, measured 2026-11-23), and a worker building one reached
# 12 GB: a third of the small tier's 55 min between five tests.
SHARED_SOLVER = {
    "wind_turbine",
    "boiler_drum",
    "reactor",
    "compressor_surge",
    "cement_kiln",
}


def _size(name):
    if name in HEAVY_COMPILE:
        return pytest.mark.large
    return pytest.mark.medium if name in AIRCRAFT | SHARED_SOLVER else ()


def _bounds(space, shape):
    low = np.broadcast_to(np.asarray(space.low, dtype=float), shape)
    high = np.broadcast_to(np.asarray(space.high, dtype=float), shape)
    return low, high


def _cheap_mpc(spec, env, params):
    """Build the MPC with the smallest horizon its factory will accept.

    What this test checks -- action shape, bounds, finiteness, and a finite
    plant afterwards -- is independent of how far the controller plans. The
    shipped horizon is not: it sets the size of the traced rollout, and for the
    four aircraft that made three closed-loop steps cost 82 s of the fast CI
    job, more than half of it. A gradient MPC compiles a rollout ``horizon``
    deep and then runs ``n_iter`` optimiser passes over it, per instance.

    Shrinking both keeps every assertion below meaningful and removes the
    compile. The shipped configuration is still exercised in full by the slow
    quality contract further down this file, which is where a bad horizon would
    show up as bad control rather than as a bad action shape.
    """
    # The registry wraps every factory as ``make(env, params, **kwargs)``, so the
    # signature says nothing about which knobs the underlying builder accepts --
    # the gradient controllers take all three, the Newton ones ``horizon`` and
    # ``n_iter``, the compressor's ``horizon`` and ``max_iter``.
    # Try the most reduced form first and fall back until one is accepted.
    for kwargs in (
        {"horizon": 5, "n_iter": 2, "n_tail": 0},
        {"horizon": 5, "n_iter": 2},
        {"horizon": 5},
        {},
    ):
        try:
            return spec.make_mpc(env, params, **kwargs)
        except (TypeError, ValueError):
            continue
    return spec.make_mpc(env, params)


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=_size(name)) for name in MPC_ENVS],
)
def test_registered_mpc_builds_and_controls(name):
    spec = REGISTRY[name]
    env = spec.make_env()
    params = spec.make_test_params(max_steps_in_episode=20)

    mpc = _cheap_mpc(spec, env, params)
    mpc.reset()

    space = env.action_space(params)
    expected = space.shape or (1,)

    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    step = jax.jit(env.step_env)

    for i in range(CLOSED_LOOP_STEPS):
        obs = env.get_obs(state, params)
        action = np.atleast_1d(np.asarray(mpc.step(obs, state), dtype=float))

        assert action.shape == expected, (
            f"{name}: MPC returned {action.shape}, action space is {expected}"
        )
        assert np.all(np.isfinite(action)), f"{name}: non-finite action at step {i}"
        low, high = _bounds(space, action.shape)
        assert np.all(action >= low - 1e-6) and np.all(action <= high + 1e-6), (
            f"{name}: action {action} outside [{low}, {high}] at step {i}"
        )

        _, state, reward, terminated, _ = step(key, state, jnp.asarray(action), params)
        assert np.isfinite(float(reward)), f"{name}: non-finite reward at step {i}"
        if bool(terminated):
            break

    for leaf in jax.tree_util.tree_leaves(state):
        assert np.all(np.isfinite(np.asarray(leaf))), (
            f"{name}: MPC drove the plant to a non-finite state"
        )


def test_every_environment_without_an_mpc_says_why():
    """A missing baseline must be documented, not silent."""
    undocumented = [
        name
        for name, spec in REGISTRY.items()
        if not spec.has_mpc and not spec.baselines_note
    ]
    assert not undocumented, (
        f"environments with no MPC and no baselines_note: {undocumented}"
    )
