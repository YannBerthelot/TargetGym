"""unstable_cstr's hidden deviation D1: imperfect mixing.

Contract (unstable_cstr/PHYSICS.md, D1; [L1], Caliani et al., ICHEAP-8 2007,
after Chan et al. 1993; ``transfer/hidden/unstable_cstr.py``): the zone the
thermocouple reads is the perfectly mixed share ``1 - tail_share`` of the
vessel, followed by a plug-flow tail in which the polymerisation runs on, and a
share ``recycle`` of the flow leaving the tail, Q_rec / (Q + Q_rec), returns to
the zone. At both 0 the plant is the design model bit for bit. A reset lines
the mixed plant out at its own steady state at the setpoint, so held at the
reset's initiator with no event the zone stays there. Two limits follow from
the model's definition: with no recycle, the zone is a perfectly mixed vessel of
``1 - tail_share`` of the volume, the design model with that ``V``; with no
tail, the recycle returns the zone's own fluid, and the plant is the design
model. Each is checked against the design model's own code under the same
actions, to float32 rounding.

Not asserted: [L4]'s "imperfect mixing makes it more stable" is about Marini and
Georgakis' model, which no open copy gives. On this model a 1 K kick held open
loop for 60 s grows to 1.79 K on the design, 2.86 K with the tail alone, 2.04 K
at recycle 0.15 and 1.31 K at 0.30 (2026-12-07): it steadies only near the top
of Caliani's recycle range, a finding for the task's transfer page.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.pc_gym.unstable_cstr.env_jax import UnstableCSTR
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.unstable_cstr import MixedZoneCSTR, MixingParams

#: Caliani et al.'s fit (p. 5): the mixed share 0.70 of each section, recycle
#: 0.15 and 0.30 in the two sections held at 513 K.
TAIL, RECYCLE = 0.30, 0.30


@pytest.mark.parametrize("traced", [True, False])
def test_perfect_mixing_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("unstable_cstr")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 1), minval=-1, maxval=1)
    hidden = widen(params, MixingParams)
    same_as_design(design, params, MixedZoneCSTR(), hidden, actions, traced)


def _quiet(cls, tail, recycle):
    """``tg.make``'s params with no event and no feed wander, as ``cls``."""
    _, params = tg.make("unstable_cstr")
    params = params.replace(event_window=(1.0e9, 1.0e9), feed_T_wander=0.0)
    return widen(params, cls, tail_share=tail, recycle=recycle)


def _run(env, params, state, actions):
    """``state`` stepped through ``actions`` (key 0), compiled: the zone's
    temperature and the initiator in it after each step."""

    def body(state, xs):
        i, action = xs
        k = jax.random.fold_in(jax.random.PRNGKey(0), i)
        _, state, *_ = env.step_env(k, state, action, params)
        return state, jnp.stack([state.T, state.I])

    steps = jnp.arange(actions.shape[0])
    return np.asarray(
        jax.jit(lambda s, a: jax.lax.scan(body, s, (steps, a))[1])(state, actions)
    )


def _held(env, params, steps):
    """The zone's temperature after ``steps`` seconds from a reset, the
    initiator held where the reset put it."""
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    actions = jnp.tile(env.initial_action(state, params), (steps, 1))
    return float(_run(env, params, state, actions)[-1, 0]), float(params.T_setpoint)


def test_a_reset_lines_the_mixed_plant_out_at_its_setpoint():
    T, setpoint = _held(MixedZoneCSTR(), _quiet(MixingParams, TAIL, RECYCLE), 30)
    assert abs(T - setpoint) < 0.05


def _trajectory(env, params, steps=120):
    """The zone's temperature and the initiator in it over ``steps`` seconds of
    a fixed action sequence around the reset's initiator."""
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    moves = jax.random.uniform(
        jax.random.PRNGKey(5), (steps, 1), minval=-0.2, maxval=0.2
    )
    return _run(env, params, state, moves + env.initial_action(state, params))


@pytest.mark.parametrize(
    "tail, recycle, design_V",
    [(TAIL, 0.0, 1.0 - TAIL), (0.0, RECYCLE, 1.0)],
    ids=["no recycle: a mixed vessel of the zone's volume", "no tail: the design"],
)
def test_the_models_limits_are_the_design_model(tail, recycle, design_V):
    mixed = _quiet(MixingParams, tail, recycle)
    design = _quiet(MixingParams, 0.0, 0.0)
    design = design.replace(V=design.V * design_V)
    got = _trajectory(MixedZoneCSTR(), mixed)
    want = _trajectory(UnstableCSTR(), design)
    np.testing.assert_allclose(got, want, rtol=2e-5)


def test_the_reset_makes_the_design_models_observation_of_the_zone():
    # The zone reads its setpoint in both; only the initiator the mixed plant
    # needs there (obs 1) differs.
    key = jax.random.PRNGKey(3)
    design, params = tg.make("unstable_cstr")
    want, _ = design.reset_env(key, params)
    got, _ = MixedZoneCSTR().reset_env(
        key, widen(params, MixingParams, tail_share=TAIL, recycle=RECYCLE)
    )
    np.testing.assert_array_equal(
        np.asarray(got)[jnp.array([0, 2])], np.asarray(want)[jnp.array([0, 2])]
    )
    assert np.asarray(got)[1] != np.asarray(want)[1]
