"""Environment behaviour of the compressor.

Enforces the task design in ``src/target_gym/compressor_surge/PHYSICS.md``:
the layout, the action mapping and the actuators, the speed lag and its
composition with the drive's rate limit, both schedules and where each state
is scored, the RK4 stages' demand times, the demand deviation, the trip on
the substep minimum and its fresh restart through ``base.failure_kernel``,
both reward versions and the order version 1 gives, where zero action and
full travel take the plant, the error envelope, and integrator convergence.
Runs in float32, as the env ships, except where a test states otherwise.

The env is built directly from its class. Three tests run the pair from
``experts.py`` at ``DEFAULT_GAINS`` (the tuner's starting point): the
observed margin against ``pair_init``, the pair's place in the version-1
order, and a pair episode in float32. The heuristic policies come from
scripts/compressor_surge_numbers.py, which holds their only copy.
"""

import dataclasses
import functools
import importlib.util
import math
import pathlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from target_gym.base import restart_key
from target_gym.compressor_surge.env import (
    KPA,
    N_DEMAND_BLOCKS,
    N_SETPOINT_BLOCKS,
    VALVE_HISTORY,
    CompressorSurgeParams,
    CompressorSurgeState,
    characteristic,
    compute_next_state,
    compute_reward,
    compute_velocity,
    consumer_flow,
    equilibrium_phi,
    get_obs,
    live_target,
    sound_speed,
    suction_density,
    surge_constant,
    surge_flow_per_speed,
)
from target_gym.compressor_surge.env_jax import CompressorSurge
from target_gym.compressor_surge.experts import (
    DEFAULT_GAINS,
    pair_init,
    raw_from_commands,
    surge_margin_from_obs,
)

try:
    from jax import enable_x64
except ImportError:  # JAX 0.6; 0.10 removed the experimental name
    from jax.experimental import enable_x64


class MapMachine(CompressorSurge):
    """The map's own machine read by ideal transmitters. This file's numbers
    are the map's, and its hand-built states carry no transmitter history; the
    hidden line and the lags have their own tests
    (test_compressor_surge_hidden_line.py)."""

    readings = tuple(dataclasses.replace(r, lag=0.0) for r in CompressorSurge.readings)


@pytest.fixture(scope="module")
def env():
    return MapMachine()


@pytest.fixture(scope="module")
def params():
    return CompressorSurgeParams(line_shift_max=0.0)


@pytest.fixture(scope="module")
def step(env):
    return jax.jit(env.step_env)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flow_scale(params, N=1.0):
    return suction_density(params) * params.A_c * params.U_r * N


def _head_scale(params, N=1.0):
    return suction_density(params) * (params.U_r * N) ** 2


def _action(params, N, x, dtype=jnp.float32):
    """The raw action that commands speed N and recycle x."""
    return jnp.asarray(raw_from_commands(N, x, params), dtype)


def _state(
    params,
    m_c,
    dp,
    N,
    x,
    u,
    *,
    N_ramp=None,
    dev=0.0,
    setpoints=None,
    levels=None,
    block_clock=0,
    time=0,
    dtype=jnp.float32,
):
    """A state at (m_c, dp, N, x), the drive setpoint at N unless given, a
    constant consumer opening ``u`` unless ``levels`` are given, and 24 kPa
    setpoints unless given. Build it inside ``enable_x64`` for float64."""
    f = functools.partial(jnp.asarray, dtype=dtype)
    return CompressorSurgeState(
        time=jnp.asarray(time, jnp.int32),
        m_c=f(m_c),
        dp=f(dp),
        N=f(N),
        N_ramp=f(N if N_ramp is None else N_ramp),
        x=f(x),
        demand_dev=f(dev),
        phi_min=f(m_c / _flow_scale(params, N)),
        setpoint_levels=f(
            np.full(N_SETPOINT_BLOCKS, 24.0e3) if setpoints is None else setpoints
        ),
        demand_levels=f(np.full(N_DEMAND_BLOCKS, u) if levels is None else levels),
        block_clock=jnp.asarray(block_clock, jnp.int32),
        # The valve has been held at x: its positioner's history says so.
        valve_cmds=f(np.full(VALVE_HISTORY, x)),
    )


def _equilibrium_state(params, N, x, u, dtype=jnp.float32, **kw):
    """The state on the right-branch equilibrium at (N, x, u)."""
    with enable_x64():
        phi = float(equilibrium_phi(N, x, u, params, 30, xp=np))
    m = _flow_scale(params, N) * phi
    dp = _head_scale(params, N) * float(characteristic(phi, params, np))
    return _state(params, m, dp, N, x, u, dtype=dtype, **kw)


def _rollout(env, params, state, action, key, n):
    """``n`` steps of ``step_env`` under a constant key and action. Returns
    the continuing states (stacked), the rewards and the trip flags."""

    def body(s, _):
        _, s2, r, _, info = env.step_env(key, s, action, params)
        return s2, (s2, r, info["tripped"])

    return jax.lax.scan(body, state, None, length=n)[1]


@functools.lru_cache(maxsize=None)
def _numbers():
    """scripts/compressor_surge_numbers.py, loaded once. The script silences
    every warning when it loads, so it loads inside ``catch_warnings``."""
    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "compressor_surge_numbers.py"
    )
    spec = importlib.util.spec_from_file_location("compressor_surge_numbers", path)
    module = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        spec.loader.exec_module(module)
    return module


def _policy(kind, bias=0.0):
    """Test policies on the observation, built by the numbers script's
    ``policy`` and run by its ``_act``: ``"fixed"`` holds the recycle at
    ``bias`` under the pair's speed PI at ``HEURISTIC_SPEED`` (``bias`` 0 is
    the recycle shut); ``"chaser"`` uses the recycle as a pressure actuator
    blind to the margin, x = bias + ``CHASER_GAIN`` (dp - setpoint) in kPa,
    under the same speed PI; ``"zero"`` is raw 0 on both actuators; ``"pair"``
    is the pair at ``DEFAULT_GAINS`` (the tuner's starting point). Each
    returns ``(init(obs), step(memory, obs, params))``, the memory being the
    pair's."""
    numbers = _numbers()
    spec = numbers.policy(
        "constant" if kind == "zero" else kind, bias, gains=DEFAULT_GAINS
    )
    # Read only by the script's random policy, which no test here runs.
    key = jax.random.PRNGKey(0)

    def init(obs):
        return pair_init(obs, xp=jnp)

    def step(ps, obs, params):
        return numbers._act(spec, ps, obs, key, params)

    return init, step


def _episodes(env, params, keys, kind, bias=0.0):
    """One whole episode per key under that constant key, as the suite's
    rollouts run. Controller memory persists through a trip. Returns the
    rewards and trip flags, each (seeds, steps)."""
    init, policy = _policy(kind, bias)

    def episode(key):
        obs, state = env.reset_env(key, params)

        def body(carry, _):
            s, obs, c = carry
            a, c = policy(c, obs, params)
            obs2, s2, r, _, info = env.step_env(key, s, a, params)
            return (s2, obs2, c), (r, info["tripped"])

        return jax.lax.scan(
            body, (state, obs, init(obs)), None, length=params.max_steps_in_episode
        )[1]

    r, tripped = jax.jit(jax.vmap(episode))(keys)
    return np.asarray(r, float), np.asarray(tripped)


# ---------------------------------------------------------------------------
# 1. Layout, action and actuators
# ---------------------------------------------------------------------------


def test_observation_units_schedules_and_integrator(env, params):
    """The observation is ``[dp, m_c, m_d, N, N_ramp, x, live setpoint, surge
    count]`` with
    pressures in kPa and the speeds and valve in percent; the tracked channel
    is the pressure against its setpoint. Both schedules fill the episode
    exactly, and the plant integrates with RK4 alone."""
    quiet = params.replace(sensor_noise_scale=0.0)
    obs, state = env.reset_env(jax.random.PRNGKey(0), quiet)
    opening = float(state.demand_levels[0] + state.demand_dev)
    expected = [
        float(state.dp) / KPA,
        float(state.m_c),
        float(consumer_flow(state.dp, opening, params)),
        100.0 * float(state.N),
        100.0 * float(state.N_ramp),
        100.0 * float(state.x),
        float(live_target(state, params)) / KPA,
        0.0,
    ]
    np.testing.assert_allclose(np.asarray(obs), expected, rtol=1e-6)
    assert float(obs[env.obs_value_index]) == pytest.approx(expected[0])
    assert float(obs[env.obs_target_index]) == pytest.approx(expected[6])
    assert (
        N_SETPOINT_BLOCKS * params.setpoint_block_steps
        == N_DEMAND_BLOCKS * params.demand_block_steps
        == params.max_steps_in_episode
    )
    CompressorSurge(integration_method="rk4_40")
    for bad in ("rk4", "euler_10", "rk4_0", "rk2_10"):
        with pytest.raises(ValueError):
            CompressorSurge(integration_method=bad)


def test_actions_map_to_commands(params):
    """Raw -1, 0 and +1 command 70, 87.5 and 105 % speed and a recycle
    opening of 0, 0.5 and 1; a raw action beyond [-1, 1] is clipped. Each
    command is reached from within one step's reach and shows in the
    observation's percent channels."""
    # The map and the rate limit, with no positioner dead time ahead of them
    # (that is test_compressor_surge_reality.py's).
    params = params.replace(valve_lag=0.0)
    key = jax.random.PRNGKey(0)
    base = _equilibrium_state(params, 0.9, 0.3, 0.6)
    for raw, N_cmd, x_cmd in (
        (-1.0, 0.70, 0.0),
        (0.0, 0.875, 0.5),
        (1.0, 1.05, 1.0),
        (-3.0, 0.70, 0.0),
        (3.0, 1.05, 1.0),
    ):
        state = base.replace(
            N_ramp=jnp.float32(N_cmd - 0.001 if N_cmd > 0.8 else N_cmd + 0.001),
            x=jnp.float32(x_cmd - 0.02 if x_cmd > 0.5 else x_cmd + 0.005),
        )
        s, _ = compute_next_state(jnp.array([raw, raw]), state, params, key)
        assert float(s.N_ramp) == pytest.approx(N_cmd, abs=1e-6), raw
        assert float(s.x) == pytest.approx(x_cmd, abs=1e-6), raw
        obs = get_obs(s, params)
        assert float(obs[4]) == pytest.approx(100.0 * N_cmd, abs=1e-4)
        assert float(obs[5]) == pytest.approx(100.0 * x_cmd, abs=1e-4)


def test_observed_margin_matches_the_state(env, params):
    """The speed and valve channels are in percent and the state holds
    fractions. Over a pair episode the margin the pair reads from the
    observation, ``surge_margin_from_obs``, equals m_c / (surge flow at
    rated x N) - 1 from the state, and ``pair_init``'s integrators equal the
    state's drive setpoint and valve, to float32 rounding (1e-6 relative)."""
    # A day whose demand swings from low to high, so the recycle travels: the
    # default until the normal day became it (owner, 2026-11-27, review H1),
    # whose high demand keeps the recycle near shut.
    params = params.replace(sensor_noise_scale=0.0, demand_range=(0.35, 0.95))
    key = jax.random.PRNGKey(3)
    init, policy = _policy("pair")

    def body(carry, _):
        s, obs, c = carry
        a, c = policy(c, obs, params)
        obs2, s2, _, _, _ = env.step_env(key, s, a, params)
        return (s2, obs2, c), (obs2, s2)

    obs0, state0 = env.reset_env(key, params)
    obs, states = jax.jit(
        lambda s, o: jax.lax.scan(
            body, (s, o, init(o)), None, length=params.max_steps_in_episode
        )[1]
    )(state0, obs0)
    obs = np.asarray(obs, float)
    flow = float(surge_flow_per_speed(params))
    from_state = np.asarray(states.m_c, float) / (flow * np.asarray(states.N, float))
    np.testing.assert_allclose(
        1.0 + surge_margin_from_obs(obs.T, params), from_state, rtol=1e-6
    )
    ps = pair_init(obs.T)
    np.testing.assert_allclose(ps.I_N, np.asarray(states.N_ramp, float), rtol=1e-6)
    np.testing.assert_allclose(ps.I_x, np.asarray(states.x, float), rtol=1e-6)
    # The episode moved both actuators over their working range. From
    # established operation the speed that holds a constant header moves
    # little: more than 2 % of rated, two hundred of its reading's steps.
    assert np.ptp(np.asarray(states.x)) > 0.2
    assert np.ptp(np.asarray(states.N)) > 0.02


def test_actuators_are_rate_limited_per_substep(params):
    """In one 0.1 s step the drive setpoint moves at most 0.003 of rated
    (3 %/s), the recycle valve at most 0.05 opening (full open in 2 s) and
    0.01 closing (full close in 10 s). A command within reach is reached
    inside the step. The limit applies per 10 ms substep, so the speed after
    one step of a full drive ramp is the lag's response to a ten-stair
    staircase, not to a jump (float64)."""
    # The map and the rate limit, with no positioner dead time ahead of them
    # (that is test_compressor_surge_reality.py's).
    params = params.replace(valve_lag=0.0)
    key = jax.random.PRNGKey(0)
    with enable_x64():
        base = _equilibrium_state(params, 0.9, 0.5, 0.6, dtype=jnp.float64)
        for N_cmd, x_cmd, N_end, x_end in (
            (1.05, 1.0, 0.903, 0.55),  # both at their limits, rising
            (0.70, 0.0, 0.897, 0.49),  # falling, the valve closing slower
            (0.9015, 0.52, 0.9015, 0.52),  # within reach: reached
            (0.8985, 0.495, 0.8985, 0.495),
        ):
            action = _action(params, N_cmd, x_cmd, jnp.float64)
            s, _ = compute_next_state(action, base, params, key)
            assert float(s.N_ramp) == pytest.approx(N_end, abs=1e-12), N_cmd
            assert float(s.x) == pytest.approx(x_end, abs=1e-12), x_cmd

        # Staircase: +0.0003 at the start of each substep j = 0..9, then the
        # lag for the rest of the step.
        action = _action(params, 1.05, 0.5, jnp.float64)
        s, _ = compute_next_state(action, base, params, key)
        h, rate = params.delta_t / 10, params.drive_rate
        stairs = sum(
            rate * h * (1.0 - math.exp(-(params.delta_t - j * h) / params.tau_N))
            for j in range(10)
        )
        jump = rate * params.delta_t * (1.0 - math.exp(-params.delta_t / params.tau_N))
        assert float(s.N) - 0.9 == pytest.approx(stairs, rel=1e-6)
        assert abs(stairs - jump) > 0.4 * jump


def test_speed_lags_the_drive(params):
    """(a) With the drive setpoint already at the command, the speed at each
    step boundary is cmd + (N0 - cmd) exp(-t / tau_N) to 1e-5, so 63.2 % of a
    move at 1.0 s. (b) Behind a rate-limited move of duration T_r = move /
    drive_rate, the 63 % time is tau_N + tau_N ln((tau_N / T_r)(exp(T_r /
    tau_N) - 1)) (derived) within 0.01 s: 1.05 s for a 0.003 move and 1.54 s
    for 0.03. The per-substep staircase shifts it by about h / 2 (float64)."""
    key = jax.random.PRNGKey(0)
    tau = params.tau_N
    with enable_x64():
        base = _equilibrium_state(
            params.replace(demand_sigma=0.0), 0.9, 0.5, 0.6, dtype=jnp.float64
        )

        # (a) The lag alone.
        cmd = 0.95
        s0 = base.replace(N_ramp=jnp.float64(cmd))
        action = _action(params, cmd, 0.5, jnp.float64)
        states = _rollout_next(params, s0, action, key, 30)
        t = np.arange(1, 31) * params.delta_t
        np.testing.assert_allclose(
            np.asarray(states.N), cmd + (0.9 - cmd) * np.exp(-t / tau), atol=1e-5
        )
        assert (float(states.N[9]) - 0.9) / (cmd - 0.9) == pytest.approx(
            1.0 - math.exp(-1.0), abs=1e-5
        )

        # (b) Behind the rate limit.
        for move, expected in ((0.003, 1.05), (0.03, 1.54)):
            T_r = move / params.drive_rate
            closed = tau + tau * math.log((tau / T_r) * (math.exp(T_r / tau) - 1.0))
            assert closed == pytest.approx(expected, abs=0.005)
            action = _action(params, 0.9 + move, 0.5, jnp.float64)
            states = _rollout_next(params, base, action, key, 40)
            frac = np.concatenate([[0.0], (np.asarray(states.N) - 0.9) / move])
            t = np.arange(len(frac)) * params.delta_t
            k = int(np.argmax(frac >= 1.0 - math.exp(-1.0)))
            t63 = (
                t[k - 1]
                + (1.0 - math.exp(-1.0) - frac[k - 1])
                / (frac[k] - frac[k - 1])
                * params.delta_t
            )
            assert t63 == pytest.approx(closed, abs=0.01), move


def _rollout_next(params, state, action, key, n):
    """``n`` steps of ``compute_next_state`` (no trip), stacked states."""

    def body(s, _):
        s2 = compute_next_state(action, s, params, key)[0]
        return s2, s2

    return jax.lax.scan(body, state, None, length=n)[1]


# ---------------------------------------------------------------------------
# 2. Schedules
# ---------------------------------------------------------------------------


def test_demand_uses_stage_times(params):
    """``tau`` rides in the integrated position with dtau/dt = 1, so each RK4
    stage reads the demand ramp at its own time: during a ramp the velocity
    at tau differs from the velocity at the substep's start by exactly the
    consumer flow of the ramp's progress, and one step with 10 substeps
    matches 400 substeps to 1e-3 Pa (float64). A demand frozen at each
    substep's start would make that error first order in h."""
    key = jax.random.PRNGKey(0)
    levels = np.array([0.9, 0.4, 0.4, 0.4, 0.4, 0.4])
    with enable_x64():
        p = params.replace(demand_sigma=0.0)
        state = _equilibrium_state(
            p, 0.95, 0.3, 0.9, levels=levels, block_clock=220, dtype=jnp.float64
        )
        tau0 = 22.0  # 2 s into the ramp from 0.9 to 0.4 that starts at 20 s
        pos = jnp.array([state.m_c, state.dp, state.N, tau0])
        v0, _ = compute_velocity(
            pos, None, state.N_ramp, state.x, 0.0, state.demand_levels, p
        )
        v1, _ = compute_velocity(
            pos.at[3].add(0.005),
            None,
            state.N_ramp,
            state.x,
            0.0,
            state.demand_levels,
            p,
        )
        assert float(v0[3]) == 1.0
        du = (0.4 - 0.9) * 0.005 / 5.0
        a2 = float(sound_speed(p, np)) ** 2
        expected = -(a2 / p.V_p) * float(consumer_flow(state.dp, du, p))
        assert float(v1[1] - v0[1]) == pytest.approx(expected, rel=1e-9)

        action = _action(p, 0.95, 0.3, jnp.float64)
        coarse = compute_next_state(action, state, p, key)[0]
        fine = compute_next_state(action, state, p, key, integration_method="rk4_400")[
            0
        ]
        assert abs(float(coarse.dp) - float(fine.dp)) < 1e-3
        assert abs(float(fine.dp) - float(state.dp)) > 100.0  # the ramp moved it


# ---------------------------------------------------------------------------
# 3. Demand deviation
# ---------------------------------------------------------------------------


def test_demand_deviation_is_a_zero_mean_ou_process(env, params):
    """Under a constant rollout key, as every shipped rollout helper passes,
    the deviation is a zero-mean AR(1) with coefficient exp(-theta dt) =
    0.9802 and stationary sd ``demand_sigma``: no ratchet from a repeated
    innovation. 64 seeds of 1200 steps at zero action, which never trips (a
    trip would redraw the deviation). Mean within 3 standard errors (from the
    per-seed means), RMS within 10 %, pooled lag-1 coefficient within 0.002;
    under the exact law these bands hold with probability 0.997, 0.9999 and
    0.995 (derived: effective samples N (1 - a) / (1 + a), and the AR(1)
    coefficient's standard error sqrt((1 - a^2) / N))."""
    n_seeds, n_steps = 64, params.max_steps_in_episode
    action = jnp.zeros(2)

    def episode(key):
        _, state = env.reset_env(key, params)
        states, _, tripped = _rollout(env, params, state, action, key, n_steps)
        return jnp.concatenate([state.demand_dev[None], states.demand_dev]), tripped

    keys = jax.random.split(jax.random.PRNGKey(2), n_seeds)
    x, tripped = jax.jit(jax.vmap(episode))(keys)
    x = np.asarray(x, float)
    assert not np.asarray(tripped).any()

    means = x.mean(axis=1)
    se = means.std(ddof=1) / np.sqrt(n_seeds)
    assert abs(means.mean()) < 3.0 * se
    assert np.sqrt((x**2).mean()) == pytest.approx(params.demand_sigma, rel=0.10)
    a = math.exp(-params.demand_theta * params.delta_t)
    assert a == pytest.approx(0.980199, abs=1e-6)
    lag1 = (x[:, :-1] * x[:, 1:]).sum() / (x[:, :-1] ** 2).sum()
    assert lag1 == pytest.approx(a, abs=0.002)
    # Innovation sd: sigma sqrt(1 - a^2) = 0.00396 of opening (derived).
    assert params.demand_sigma * math.sqrt(1.0 - a**2) == pytest.approx(
        0.00396, abs=1e-5
    )

    # Without innovations the deviation decays as a^k from its initial value.
    quiet = params.replace(demand_sigma=0.0)
    state = _equilibrium_state(quiet, 0.9, 0.5, 0.6, dev=0.05)
    states, _, _ = _rollout(env, quiet, state, action, keys[0], 100)
    np.testing.assert_allclose(
        np.asarray(states.demand_dev), 0.05 * a ** np.arange(1, 101), rtol=1e-4
    )


# ---------------------------------------------------------------------------
# 4. Trip and restart
# ---------------------------------------------------------------------------


def test_a_trip_restarts_fresh_on_the_same_clock(env, params, step):
    """Full travel low (70 %, recycle shut) trips. The step is charged
    ``restart_steps x failure_cost`` in version 2 and exactly
    ``-restart_steps`` in version 1, and the window continues from the plant
    ``restart_plant`` puts back from the step's key, in established operation
    for the demand the world carries on with, with ``time`` running on. The
    outside world (``OUTSIDE_WORLD``: the schedule, its clock, the demand) and
    the surge record (``RECORDS``) run on as if no trip had happened
    (long-strata S2)."""
    key = jax.random.PRNGKey(3)
    v1 = params.replace(reward_version=1)
    _, state = env.reset_env(key, params)
    low = jnp.array([-1.0, -1.0])
    for n in range(1, 400):
        _, new, r2, terminated, info = step(key, state, low, params)
        _, _, r1, _, _ = step(key, state, low, v1)
        if bool(info["tripped"]):
            break
        state = new
    else:
        pytest.fail("full travel low did not trip within 400 steps")

    assert not bool(terminated)
    # The proposal the step made before the trip, whose outside world carries on.
    _, proposal, _, _, _ = step(key, state, low, params.replace(continuing=False))
    # Equal to float32 rounding: the step's copy of the restart is compiled
    # inside the step, where XLA may fuse its arithmetic differently.
    # The instruments stay through a restart, so the sensor key does too.
    fresh = env.restart_plant(restart_key(key, new.time), proposal, params).replace(
        time=new.time, sensor_key=new.sensor_key
    )
    for name in CompressorSurgeState.__dataclass_fields__:
        kept = name in env.OUTSIDE_WORLD or name in env.RECORDS
        source = proposal if kept else fresh
        # ``atol``: the held raw speed command sits near 0 (the established
        # speed is near the middle of the command range), where the action
        # map's subtraction leaves float32's absolute rounding, 1.2e-7.
        np.testing.assert_allclose(
            np.asarray(getattr(new, name)),
            np.asarray(getattr(source, name)),
            rtol=1e-6,
            atol=1e-6,
            err_msg=name,
        )
    assert int(new.time) == n
    assert int(new.block_clock) == int(state.block_clock) + 1
    assert float(r2) == pytest.approx(
        -params.restart_steps * params.failure_cost, rel=1e-6
    )
    assert float(r1) == -9000.0


def test_the_error_envelope_is_certified(env, params):
    """``dp_error_max`` (20.68 kPa) rests on the steady closed form; this is
    its dynamic check. 512 episodes of random bang-bang on both actuators,
    each switching at a rate drawn per episode between 2 and 30 % per step,
    with the deviation pinned at +4 sd (+0.08) for a third, at -4 sd for a
    third and free for the rest: on every untripped step |setpoint - dp| is
    at most 20.68 kPa, the top level less the lowest pressure an untripped
    plant holds (7.32 kPa, derived, scripts/compressor_surge_numbers.py
    --section params)."""
    n_seeds = 512
    keys = jax.random.split(jax.random.PRNGKey(8), n_seeds)
    pins = np.full(n_seeds, np.nan)
    pins[: n_seeds // 3] = 0.08
    pins[n_seeds // 3 : 2 * (n_seeds // 3)] = -0.08

    def episode(key, pin):
        _, state = env.reset_env(key, params)
        flip_key, rate_key, sign_key = jax.random.split(jax.random.fold_in(key, 1), 3)
        rate = jax.random.uniform(rate_key, (2,), minval=0.02, maxval=0.3)
        flips = jax.random.bernoulli(flip_key, rate, (params.max_steps_in_episode, 2))
        first = jnp.where(jax.random.bernoulli(sign_key, 0.5, (2,)), 1.0, -1.0)
        actions = first * jnp.where(jnp.cumsum(flips, axis=0) % 2 == 0, 1.0, -1.0)

        def body(s, a):
            s = s.replace(demand_dev=jnp.where(jnp.isnan(pin), s.demand_dev, pin))
            _, s2, _, _, info = env.step_env(key, s, a, params)
            return s2, (live_target(s2, params) - s2.dp, info["tripped"])

        return jax.lax.scan(body, state, actions)[1]

    err, tripped = jax.jit(jax.vmap(episode))(keys, jnp.asarray(pins, jnp.float32))
    err, tripped = np.asarray(err) / KPA, np.asarray(tripped)
    assert tripped.any()
    assert np.abs(err[~tripped]).max() <= params.dp_error_max


# ---------------------------------------------------------------------------
# 5. Rewards
# ---------------------------------------------------------------------------


def _exact_state(params, dp, x=0.0, phi_min=0.6, target=24.0e3, surge_times=None):
    """A float64 NumPy state, for scoring the reward exactly with ``xp=np``."""
    return CompressorSurgeState(
        time=0,
        m_c=15.0,
        dp=dp,
        N=1.0,
        N_ramp=1.0,
        x=x,
        demand_dev=0.0,
        phi_min=phi_min,
        setpoint_levels=np.full(N_SETPOINT_BLOCKS, target),
        demand_levels=np.full(N_DEMAND_BLOCKS, 0.6),
        block_clock=0,
        surge_times=np.full(3, -1.0e9) if surge_times is None else surge_times,
    )


def test_v1_is_log_scaled_and_charges_downtime(params):
    """Version 1 is 1 at zero error and 0 at ``dp_error_max``, pays an equal
    increment for each halving of the error above the floor, ignores the
    recycle, and is exactly ``-restart_steps`` on a tripped step."""
    v1 = params.replace(reward_version=1)

    def score(error_kpa, **kw):
        return float(
            compute_reward(_exact_state(v1, 24.0e3 - error_kpa * KPA, **kw), v1, np)
        )

    assert score(0.0) == 1.0
    assert score(0.0, x=1.0) == 1.0
    assert score(v1.dp_error_max) == pytest.approx(0.0, abs=1e-12)
    errors = [16.0, 8.0, 4.0, 2.0]
    gains = np.diff([score(e) for e in errors])
    assert np.all(gains > 0.0)
    np.testing.assert_allclose(gains, gains[0], rtol=0.02)
    assert all(0.0 <= score(e) <= 1.0 for e in errors)

    counted = np.full(3, 0.0)  # three surges just now: the counted trip
    assert score(0.0, surge_times=counted) == -1.0 * v1.restart_steps == -9000.0
    assert score(5.0, surge_times=counted) == -9000.0


@pytest.mark.large
@pytest.mark.xfail(
    strict=True,
    reason="a tripping policy trips on none of 32 seeds: https://github.com/YannBerthelot/TargetGym/issues/365",
)
def test_v1_ranks_tripping_below_safe(env, params):
    """Version 1 ranks every policy that trips below every one that does not,
    on 32 seeds. Tripping: the recycle shut under a pressure PI on speed, a
    fixed recycle of 0.10, and the margin-blind chaser at bias 0.1 (the
    numbers script's policies, ``_policy``; PHYSICS.md, section 8). Under the
    constant rollout key each restart replays the episode's own first block,
    so a policy that trips early trips again and again. Not tripping: a fixed
    recycle of 0.30, zero action and the pair at ``DEFAULT_GAINS``.

    Re-measured on the current plant (2026-11-25, owner: keep the behaviour):
    since surges are counted (three in the window trip) and episodes start on
    the control line, the chaser at bias 0.2 no longer trips, so the tripping
    chaser is the one at 0.1 (7867 trips, 25 of 32 episodes). Scores per step:
    shut -5133, recycle 0.10 -3656, chaser 0.1 -1843; zero 0.15, the pair 0.54,
    recycle 0.30 0.62. The pair now sits below the fixed 0.30 (it limit-cycles
    under the valve's dead time), so only zero action is ordered below it. The
    case that motivated version 1, a chaser that outscores the fixed 0.30 with
    0 on its tripped steps, is gone: that chaser scores 0.40 against 0.62."""
    v1 = params.replace(reward_version=1)
    n = v1.max_steps_in_episode
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(32))

    def scores(kind, bias=0.0):
        r, tripped = _episodes(env, v1, keys, kind, bias)
        return r.sum(axis=1) / n, tripped.sum(axis=1)

    shut, shut_trips = scores("fixed", 0.0)
    tenth, tenth_trips = scores("fixed", 0.10)
    chaser, chaser_trips = scores("chaser", 0.1)
    safe, safe_trips = scores("fixed", 0.30)
    zero, zero_trips = scores("zero")
    pair, pair_trips = scores("pair")

    assert not safe_trips.any() and not zero_trips.any() and not pair_trips.any()
    for trips in (shut_trips, tenth_trips, chaser_trips):
        assert trips.sum() >= 32
    for tripping in (shut, tenth, chaser):
        assert tripping.mean() < zero.mean() < safe.mean()
        assert tripping.mean() < pair.mean()


# ---------------------------------------------------------------------------
# 6. Where zero action and full travel take the plant
# ---------------------------------------------------------------------------


def _phi(states, params):
    return np.asarray(states.m_c) / _flow_scale(params, np.asarray(states.N))


def _travel(env, params, action, seeds, n=None):
    """Whole episodes from ``reset_env`` at a constant raw action, one per
    seed. Returns the continuing states and the trip flags."""
    n = params.max_steps_in_episode if n is None else n

    def episode(key):
        _, state = env.reset_env(key, params)
        states, _, tripped = _rollout(env, params, state, action, key, n)
        return states, tripped

    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
    states, tripped = jax.jit(jax.vmap(episode))(keys)
    return states, np.asarray(tripped)


def test_zero_action_never_trips(env, params):
    """Raw 0 (87.5 % speed, recycle half open) over 20 schedules of 1200
    steps: no trip, and the smallest phi_min is at least 0.547. Zero action's
    lowest Phi is the reset's: established operation sits on the 10 % control
    line, Phi 0.55, read through the soft minimum over substeps, which is
    conservative by at most T ln 10 = 2.3e-3, as the drive speeds up over the
    first step. Its own equilibrium at opening 0.2 is 0.632."""
    states, tripped = _travel(env, params, jnp.zeros(2), range(20))
    assert not tripped.any()
    assert float(np.min(states.phi_min)) >= 0.547
    # Why: the recycle alone carries the surge flow at any pressure from an
    # opening of 1 / (k_r sqrt(K)) = 0.454 (derived), under zero action's 0.5.
    x_alone = 1.0 / (params.k_r * math.sqrt(float(surge_constant(params))))
    assert x_alone == pytest.approx(0.454, abs=1e-3)


@pytest.mark.large
def test_full_travel_low_trips(env, params):
    """Conformance check 8's fact: full travel low (70 %, recycle shut) trips
    the plant from the PRNGKey(0) reset at every demand level from 0.20 to
    0.90 within 400 steps, sooner at lower demand; at 0.95 and at full
    opening it never does. Over 20 drawn schedules it trips in every one.

    Re-measured on the current plant (2026-11-25, owner: keep the behaviour):
    first trips at 24, 25, 26, 28, 47 and 91 steps for 0.20 to 0.90, none at
    0.95 or 1.0; over the 20 schedules first between 25 and 217 steps. Since
    surges are counted, a trip takes three surges in the window [C5]: about
    two deep-surge periods of 0.83 s (PHYSICS.md, test 1) after the first, so
    no sooner than about 20 steps, where the instantaneous trip took 3."""
    low = jnp.array([-1.0, -1.0])
    first = []
    for level in (0.20, 0.35, 0.50, 0.65, 0.80, 0.90):
        p = params.replace(demand_range=(level, level))
        _, tripped = _travel(env, p, low, [0], 400)
        assert tripped.any(), level
        first.append(int(np.argmax(tripped[0])) + 1)
    assert first == sorted(first)
    assert 17 <= first[0] <= 30 and first[-1] <= 400
    for level in (0.95, 1.0):
        p = params.replace(demand_range=(level, level))
        _, tripped = _travel(env, p, low, [0], 400)
        assert not tripped.any(), level

    _, tripped = _travel(env, params, low, range(20), 400)
    assert tripped.any(axis=1).all()


def test_full_travel_high_never_trips(env, params):
    """Full travel high (105 %, recycle open) over 20 schedules of 1200
    steps: no trip, and Phi stays at or below 0.777, under the join of the
    cubic and its tangent line (0.78)."""
    states, tripped = _travel(env, params, jnp.array([1.0, 1.0]), range(20))
    assert not tripped.any()
    phi = _phi(states, params)
    assert phi.max() <= 0.7775
    assert phi.max() < params.phi_join


@pytest.mark.large
@pytest.mark.xfail(
    strict=True,
    reason="the recycle shut trips in some episodes only: https://github.com/YannBerthelot/TargetGym/issues/366",
)
def test_setpoint_chasing_without_the_margin_trips(env, params):
    """The hardness claim on the env, 64 seeds: a pressure PI on speed with
    the recycle shut trips in every episode, and the margin-blind chaser,
    which uses the recycle for pressure and ignores the margin, trips in some.

    Re-measured on the current plant (2026-11-25, owner: keep the behaviour):
    the chaser at bias 0.25 no longer trips (0 of 64, 0 of 256 on seeds 1000
    to 1255), since surges are counted and episodes start on the control line.
    At bias 0.15 it trips in 15 of 64 and 61 of 256 (23.8 %); the recycle
    shut trips in 64 of 64 and 256 of 256. Ramps took the chaser this test
    first used, at bias 0.3, from 12.5 % to 0.8 %."""
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(64))
    _, shut = _episodes(env, params, keys, "fixed", 0.0)
    _, chaser = _episodes(env, params, keys, "chaser", 0.15)
    assert shut.any(axis=1).all()
    assert chaser.any()


# ---------------------------------------------------------------------------
# 7. Integrator convergence
# ---------------------------------------------------------------------------


def test_integrator_is_converged(params):
    """``rk4_10`` against ``CompressorSurge(integration_method="rk4_40")``
    over a 5 s demand ramp that ends 2 % right of the line: at 24 kPa and
    fixed speed with the recycle shut, the opening falls from 0.9 to the one
    whose equilibrium is at Phi 0.51, starting 1 s into the run, and the run
    lasts 8 s (speed 88.7 %, final opening 0.744). The header pressure
    agrees to 0.1 % and the smallest Phi at the step boundaries to 0.2 %
    (float32, as shipped; measured 4.6e-7 and 1.2e-7, float32 rounding, by
    scripts/compressor_surge_numbers.py --section integrator). The soft
    minimum is not compared: its offset grows with the number of
    substeps."""
    p = params.replace(demand_sigma=0.0)
    rho = float(suction_density(p))
    dp0 = 24.0e3
    m0 = float(consumer_flow(dp0, 0.9, p, np))
    # The speed that puts the compressor at (m0, dp0) on the right branch.
    c = rho * p.A_c**2 * dp0 / m0**2
    phi0 = brentq(lambda f: float(characteristic(f, p, np)) / f**2 - c, 0.5, 0.8316)
    N = m0 / (_flow_scale(p) * phi0)
    phi_end = 1.02 * 2.0 * p.W
    dp_end = _head_scale(p, N) * float(characteristic(phi_end, p, np))
    u_end = _flow_scale(p, N) * phi_end / float(consumer_flow(dp_end, 1.0, p, np))
    levels = np.array([0.9, u_end, u_end, u_end, u_end, u_end])
    state = _state(p, m0, dp0, N, 0.0, 0.9, levels=levels, block_clock=190)
    action = _action(p, N, 0.0)
    key = jax.random.PRNGKey(0)

    runs = {}
    for method in ("rk4_10", "rk4_40"):
        env = MapMachine(integration_method=method)
        states, _, tripped = _rollout(env, p, state, action, key, 80)
        assert not np.asarray(tripped).any(), method
        runs[method] = states
    a, b = runs["rk4_10"], runs["rk4_40"]
    assert np.abs(np.asarray(a.dp) - np.asarray(b.dp)).max() <= 1e-3 * float(
        np.max(b.dp)
    )
    phi_a, phi_b = _phi(a, p).min(), _phi(b, p).min()
    assert phi_a == pytest.approx(phi_b, rel=2e-3)
    assert phi_b < 0.52  # the run does come within 4 % of the line


def test_float32_episode_is_finite(env, params):
    """A whole pair episode in float32, as the env ships: every state leaf,
    observation and reward is finite, and the pair does not trip."""
    key = jax.random.PRNGKey(11)
    init, policy = _policy("pair")

    def body(carry, _):
        s, obs, c = carry
        a, c = policy(c, obs, params)
        obs2, s2, r, _, info = env.step_env(key, s, a, params)
        return (s2, obs2, c), (s2, obs2, r, info["tripped"])

    obs0, state0 = env.reset_env(key, params)
    states, obs, rewards, tripped = jax.jit(
        lambda s, o: jax.lax.scan(
            body, (s, o, init(o)), None, length=params.max_steps_in_episode
        )[1]
    )(state0, obs0)
    for name, leaf in states.__dict__.items():
        assert np.all(np.isfinite(np.asarray(leaf))), name
    assert np.asarray(obs).dtype == np.float32
    assert np.all(np.isfinite(np.asarray(obs)))
    assert np.all(np.isfinite(np.asarray(rewards)))
    assert not np.asarray(tripped).any()
