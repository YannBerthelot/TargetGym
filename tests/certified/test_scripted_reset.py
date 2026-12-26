"""RQMC's scripted reset and held readings (lens program Rulings, item 4).

Contract: RQMC scripts the reset's draws, but the observation a scripted
reset returns is the observation of the state it returns, as the env reads
that state at any step (``env.get_obs``). A reading held over an interval
then reads the same value at the reset as at step 1. On wake_surf the station
error is held for 1 800 s; scripting its noise at the reset gave 31 false
trips in 512 episodes against 0 by plain MC (2026-12-05).
"""

from __future__ import annotations

import operator

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, v1
from target_gym.base import ChannelReading, FieldReading, measured_state
from target_gym.registry import REGISTRY


def _runs_rqmc(method) -> bool:
    methods = method.values() if isinstance(method, dict) else (method,)
    return any("rqmc" in m for m in methods)


#: The tasks whose certified value scripts its reset on some scenario
#: (``certified.AUTO``, every RQMC method), and wake_surf, where scripted noise
#: was found (2026-12-05).
RQMC = sorted({t for t, m in certified.AUTO.items() if _runs_rqmc(m)} | {"wake_surf"})
#: Those, and every frozen task, whatever its method (audit tests-8).
SCRIPTED = sorted(set(RQMC) | set(v1.frozen()))
#: cement_kiln's scripted reset unrolls its lining-out: 194 s on a laptop CPU
#: (2026-12-26), so its case runs in the medium tier.
SLOW = {"cement_kiln"}


def _held_readings(task):
    """The readings of ``task`` held over more than one step: updated every
    ``interval`` of ``delta_t``'s units, which a step is one of."""
    env, params = tg.make(task)
    dt = float(params.delta_t)
    return [
        (stream, r)
        for stream, r in enumerate(getattr(env, "readings", ()))
        if r.interval > dt
    ]


#: The RQMC tasks with a reading held over more than one step.
HELD = [t for t in RQMC if _held_readings(t)]


def _same(a, b):
    return jax.tree.all(jax.tree.map(lambda x, y: bool(np.all(x == y)), a, b))


@pytest.mark.parametrize("task", sorted(REGISTRY))
def test_a_reset_observes_its_own_state(task):
    # The premise: unscripted, a reset's observation is its state's.
    env, params = tg.make(task)
    obs, state = env.reset_env(jax.random.PRNGKey(3), params)
    assert _same(obs, env.get_obs(state, params))


@pytest.mark.parametrize(
    "task",
    [pytest.param(t, marks=pytest.mark.medium) if t in SLOW else t for t in SCRIPTED],
)
def test_a_scripted_reset_observes_its_own_state(task):
    env, params = tg.make(task)
    width = sum(d["size"] for d in certified.reset_draws(env, params))
    u = np.random.default_rng(0).uniform(size=max(width, 1)).astype(np.float32)
    obs, state = certified.scripted_reset(env)(u, jax.random.PRNGKey(3), params)
    assert _same(obs, env.get_obs(state, params))


def test_distillations_held_analysers_keep_their_reset_reading_at_step_1():
    # The two analysers (obs 0 and 1, readings 0 and 2 on x) are sampled every
    # 5 s and held: step 1 still reports the reset's sample, noise included.
    env, params = tg.make("distillation")
    width = sum(d["size"] for d in certified.reset_draws(env, params))
    u = np.random.default_rng(1).uniform(size=width).astype(np.float32)
    obs, state = certified.scripted_reset(env)(u, jax.random.PRNGKey(5), params)
    action = tg.make_reference("distillation").step(
        tg.make_reference("distillation").reset(), obs
    )[0]
    obs1 = env.step_env(jax.random.PRNGKey(6), state, action, params)[0]
    np.testing.assert_array_equal(np.asarray(obs1)[:2], np.asarray(obs)[:2])


@pytest.mark.parametrize("task", HELD)
def test_a_held_reading_keeps_its_reset_reading_at_step_1(task):
    """After a scripted reset, a reading held over its interval reports at step
    1 what the reset reported: a sampled reading its value, a reading with held
    noise its noise (its value less the plant's, read at sensor noise scale 0).
    A held reading of another kind fails here until this test checks it."""
    env, params = tg.make(task)
    width = sum(d["size"] for d in certified.reset_draws(env, params))
    u = np.random.default_rng(1).uniform(size=max(width, 1)).astype(np.float32)
    obs0, s0 = certified.scripted_reset(env)(u, jax.random.PRNGKey(5), params)
    expert = tg.make_expert(task)  # any action: a hold does not read it
    action = expert.step(expert.reset(), obs0)[0]
    obs1, s1, *_ = env.step_env(jax.random.PRNGKey(6), s0, action, params)
    assert int(s1.time) == 1, "the step restarted the plant"
    quiet = params.replace(sensor_noise_scale=0.0)
    for stream, r in _held_readings(task):
        if isinstance(r, ChannelReading):
            c = r.channel
            noise0 = float(obs0[c]) - float(env.get_obs(s0, quiet)[c])
            noise1 = float(obs1[c]) - float(env.get_obs(s1, quiet)[c])
            # float32: each difference carries an ulp of the channel's value.
            scale = max(1.0, abs(float(obs0[c])), abs(float(obs1[c])))
            assert noise1 == pytest.approx(noise0, abs=1e-5 * scale), (stream, c)
        elif isinstance(r, FieldReading) and r.sampled:
            field = operator.attrgetter(r.field)  # dotted where nested
            m0 = np.asarray(field(measured_state(env, s0, params)))
            m1 = np.asarray(field(measured_state(env, s1, params)))
            i = slice(None) if r.index is None else r.index
            np.testing.assert_array_equal(m1[i], m0[i], err_msg=f"{r.field}[{i}]")
        elif isinstance(r, FieldReading) and r.interval > 0:
            # A field read with noise held over its interval (cstr's lab): the
            # reading less the plant's field is the same draw at step 1.
            field = operator.attrgetter(r.field)
            i = slice(None) if r.index is None else r.index

            def noise(s):
                seen = np.atleast_1d(field(measured_state(env, s, params)))
                return seen[i] - np.atleast_1d(field(s))[i]

            np.testing.assert_allclose(
                noise(s1), noise(s0), atol=1e-6, err_msg=f"{r.field}[{i}]"
            )
        else:
            pytest.fail(f"{task}: held reading {stream} ({r}) is of a kind unchecked")


@pytest.mark.parametrize("task", ["reactor"])  # the tasks with a scoring-run protocol
def test_a_scripted_reset_of_a_scoring_stream_observes_its_own_state(task):
    # The functional record path (scoring_runs.run_functional) resets a stream
    # pinned to a scenario; its observation is the plant's, read under the
    # params of the scenario the stream runs.
    from target_gym import scenarios
    from target_gym.registry import REGISTRY as R
    from target_gym.scoring_runs import stream

    first = scenarios.suite(R[task])[0].name
    s, params = stream(task, first, steps=2)
    width = sum(d["size"] for d in certified.reset_draws(s, params))
    u = np.random.default_rng(0).uniform(size=max(width, 1)).astype(np.float32)
    obs, state = certified.scripted_reset(s)(u, jax.random.PRNGKey(3), params)
    p = s.scenario_params(params, state.scenario)
    assert _same(obs, s.env.get_obs(state.env, p))
