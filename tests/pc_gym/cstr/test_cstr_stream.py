"""The CSTR as a continuing plant (long-strata draft 4, S1).

Contract:
- an event carries its own size: started in one scenario, it runs to its return
  through a switch to another, and lasts ``event_hold`` minutes from its onset;
- the setpoint move, the catalyst loss and the feed rise return; the cooling loss
  still lasts ``cooling_loss`` minutes; a setpoint move ramps over
  ``setpoint_ramp`` minutes both ways (version 8);
- the feed's daily cycle repeats exactly, however long the plant has run;
- a stream starts with no event of the window: only the stream starts events;
- a trip restarts the plant in established production for the world it then
  meets (audit tasks-process-4, cstr-v2): on the setpoint now, with the feed's
  temperature now and an active event's feed strength and rate constant, so the
  three balances are at rest there.

Oracles: the scenario's declared sizes and hold, the cycle's period in steps, and
the balances' time derivatives, zero at an established point.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.stream import StreamEnv, make_stream


def _stream_and_params(name):
    stream = make_stream("cstr")
    names = [s.name for s in stream.scenarios]
    return stream, stream.scenario_params(stream.default_params, names.index(name))


def test_a_setpoint_move_runs_through_a_switch_and_returns_after_its_hold():
    stream, moved = _stream_and_params("setpoint_move")
    _, normal = _stream_and_params("normal")
    env, step = stream.env, jax.jit(stream.env.step_env)
    _, s = env.reset_env(jax.random.PRNGKey(0), normal)
    s = env.start_event(s, jax.random.PRNGKey(1), moved)
    hold = int(round(moved.event_hold / moved.delta_t))  # steps
    action = env.initial_action(s, normal)
    seen = []
    for k in range(hold + 260):
        # Every step after the onset runs on the normal scenario's params.
        obs, s, *_ = step(jax.random.PRNGKey(k), s, action, normal)
        seen.append(float(obs[4]))
    seen = np.array(seen)
    ramp = int(round(moved.setpoint_ramp / moved.delta_t))  # steps
    # Up over the ramp from the onset, held to the return, then down over the ramp.
    np.testing.assert_allclose(seen[ramp // 2 - 1], normal.T_setpoint + 1.0, atol=0.01)
    np.testing.assert_allclose(
        seen[ramp : hold - 1], normal.T_setpoint + 2.0, atol=1e-3
    )
    np.testing.assert_allclose(seen[hold + ramp :], normal.T_setpoint, atol=1e-3)


def test_the_feed_s_day_repeats_exactly_however_long_the_plant_has_run():
    stream, p = _stream_and_params("normal")
    env, step = stream.env, jax.jit(stream.env.step_env)
    _, s = env.reset_env(jax.random.PRNGKey(0), p)
    per_day = int(round(p.feed_T_period / p.delta_t))  # 5760 steps
    action = env.initial_action(s, p)
    key = jax.random.PRNGKey(2)
    early = step(key, s.replace(time=jnp.int32(100)), action, p)[1].T_feed
    late = step(key, s.replace(time=jnp.int32(100 + 2000 * per_day)), action, p)[1]
    assert float(early) == float(late.T_feed)


def test_a_stream_starts_without_the_window_s_event():
    stream = make_stream("cstr")
    moved = next(s for s in stream.scenarios if s.name == "setpoint_move")
    quiet = StreamEnv(
        stream.env,
        stream.default_params,
        [dataclasses.replace(moved, events_per_h=0.0)],
    )
    params = quiet.default_params
    n = int(params.max_steps_in_episode)

    def body(state, k):
        obs, state, *_ = quiet.step(k, state, jnp.zeros(2), params)
        return state, obs[4]

    _, state = quiet.reset(jax.random.PRNGKey(5), params)
    setpoints = jax.lax.scan(
        body, state, jax.random.split(jax.random.PRNGKey(6), 2 * n)
    )[1]
    # The window would move the setpoint 2 K between minutes 30 and 150.
    np.testing.assert_allclose(np.asarray(setpoints), params.T_setpoint, atol=1e-4)


def test_a_trip_restarts_in_established_production_for_the_world_it_meets():
    from target_gym.pc_gym.cstr.env import compute_velocity, events

    stream, _ = _stream_and_params("normal")
    env = stream.env
    p = stream.default_params.replace(
        setpoint_step=2.0, k0_drop=0.2, k0_decay=0.0, feed_rise=0.1, continuing=True
    )
    _, s = env.reset_env(jax.random.PRNGKey(0), p)
    # Mid-day on another feed phase, deep in an event that moved the setpoint,
    # cut the rate constant and strengthened the feed; the reactor past its trip.
    s = s.replace(time=jnp.int32(800), feed_phase=jnp.asarray(2.0))
    s = env.start_event(s.replace(time=jnp.int32(400)), jax.random.PRNGKey(1), p)
    s = s.replace(time=jnp.int32(800), T=jnp.asarray(p.T_trip + 5.0))
    _, r, _, _, info = env.step_env(
        jax.random.PRNGKey(2), s, env.initial_action(s, p), p
    )
    assert bool(info["tripped"])
    target, Caf, k0, _ = events(r, p, r.time * p.delta_t)
    np.testing.assert_allclose(float(r.T), float(r.target_T), atol=1e-4)
    rates = compute_velocity(
        jnp.array([r.C_a, r.T, r.T_j]),
        jnp.array([r.F_w, r.q]),
        p,
        extra=(r.T_feed, Caf, k0),
    )[0]
    # Each balance at rest, to float32 rounding of its terms (mol/L/min, K/min).
    np.testing.assert_allclose(np.asarray(rates), 0.0, atol=1e-4)
