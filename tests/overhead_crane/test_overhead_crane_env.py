"""overhead_crane's contract, from its spec (docs/proposals/new-tasks-specs.md,
page 5) and from mechanics, never from the implementation.

- The load hangs on a rigid rope of length L from the trolley: held still, a
  small swing has the pendulum's period 2 pi sqrt(L / g), and with no damping
  its energy g L (1 - cos theta) + (L omega)^2 / 2 per unit mass is conserved.
- Score: every step the load is not landed costs one step of crane time, the
  operator's median pay of $68,080 a year over 2 080 hours (BLS OOH, May 2025),
  so 68080 / 2080 * 0.05 / 3600 = $4.5459e-4 a 50 ms step. Landed means the
  load's whole swing stays within 4 cm of the target: the trolley's offset plus
  the hook's swing amplitude, L sqrt(sin^2 theta + omega^2 / omega_n^2) on the
  small swing's ellipse, at most 4 cm, with the trolley moving under 2 cm/s.
- Trip: the hook more than 0.5 m from the trolley, or the trolley past its end
  stops, charges the window plus a 5 minute recovery, (1200 + 6000) steps.
- Observation: trolley position, drive speed, rope length, rope angle, target.
- The expert (ZVD shaper plus a P loop) lands a clean move and holds it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.overhead_crane.env import CraneParams
from target_gym.overhead_crane.env_jax import OverheadCrane
from target_gym.overhead_crane.experts import zvd_expert

G = 9.81
STEP_PRICE = 68080.0 / 2080.0 * 0.05 / 3600.0  # dollars per 50 ms step


@pytest.fixture(scope="module")
def env():
    return OverheadCrane()


def quiet(**kw):
    """The design plant with no sensor noise and no damping unless asked."""
    return CraneParams(sensor_noise_scale=0.0, **{"damping_ratio": 0.0, **kw})


def state_at(env, params, **fields):
    _, s = env.reset_env(jax.random.PRNGKey(0), params)
    return s.replace(**{k: jnp.float32(v) for k, v in fields.items()})


def hold_still(env, params, state, steps):
    def body(s, _):
        _, s, r, _, info = env.step_env(jax.random.PRNGKey(1), s, jnp.zeros(1), params)
        return s, (s.theta, s.omega, r)

    return jax.lax.scan(body, state, None, length=steps)[1]


def test_small_swing_has_the_pendulum_period(env):
    L = 4.0
    p = quiet(rope=(L, L))
    theta, _, _ = hold_still(env, p, state_at(env, p, theta=0.01, L=L), 400)
    th = np.asarray(theta, float)
    t = 0.05 * np.arange(1, len(th) + 1)
    up = np.where((th[:-1] < 0) & (th[1:] >= 0))[0]
    crossings = t[up] - th[up + 1] * 0.05 / (th[up + 1] - th[up])  # interpolated
    np.testing.assert_allclose(
        np.diff(crossings), 2 * np.pi * np.sqrt(L / G), atol=0.01
    )


def test_undamped_swing_conserves_energy(env):
    L = 6.0
    p = quiet(rope=(L, L))
    theta, omega, _ = hold_still(
        env, p, state_at(env, p, theta=0.07, L=L), 1200
    )  # 0.42 m, inside the trip
    energy = (
        G * L * (1 - np.cos(np.asarray(theta))) + 0.5 * (L * np.asarray(omega)) ** 2
    )
    e0 = G * L * (1 - np.cos(0.07))
    # float32 over 6 000 RK4 substeps: rounding, not truncation, sets the error.
    np.testing.assert_allclose(energy, e0, rtol=1e-3)


def test_an_accelerating_trolley_leaves_the_load_behind(env):
    # From rest, a constant acceleration a swings the rope back about its new
    # equilibrium -atan(a / g), so theta stays in [-2 a / g, 0) at first; the
    # drive's ramp a_max = 0.63 m/s^2 bounds a.
    L = 10.0
    p = quiet(rope=(L, L))
    s = state_at(env, p, L=L)

    def body(s, _):
        _, s, _, _, _ = env.step_env(jax.random.PRNGKey(1), s, jnp.ones(1), p)
        return s, s.theta

    theta = np.asarray(jax.lax.scan(body, s, None, length=20)[1])  # 1 s
    a_max = 2 * float(p.actuator_rate) * float(p.v_max)
    assert (theta < 0).all() and theta.min() >= -2 * a_max / G


@pytest.mark.parametrize(
    "fields",
    [
        {"x": 5.0, "target": 5.0},  # at rest on the spot
        # 1 cm off, the hook swinging 2.5 cm: the swing's far edge 3.5 cm off
        {"x": 5.01, "target": 5.0, "L": 4.0, "omega": 0.025 / 4.0 * np.sqrt(G / 4.0)},
    ],
)
def test_landed_load_costs_nothing(env, fields):
    p = quiet()
    s = state_at(env, p, **fields)
    assert float(env.compute_reward(s, p)) == 0.0


@pytest.mark.parametrize(
    "fields",
    [
        {"x": 5.05, "target": 5.0},  # 5 cm off, at rest
        {"x": 5.0, "target": 5.0, "v": 0.03},  # on the spot, trolley at 3 cm/s
        {"x": 5.0, "target": 5.0, "L": 4.0, "theta": 0.0125},  # swung 5 cm off
        # 2 cm off, the hook passing the vertical with a 2.5 cm swing: 4.5 cm
        {"x": 5.02, "target": 5.0, "L": 4.0, "omega": 0.025 / 4.0 * np.sqrt(G / 4.0)},
    ],
)
def test_a_step_not_landed_costs_one_step_of_crane_time(env, fields):
    p = quiet()
    s = state_at(env, p, **fields)
    np.testing.assert_allclose(float(env.compute_reward(s, p)), -STEP_PRICE, rtol=1e-5)


@pytest.mark.parametrize(
    "fields", [{"L": 4.0, "theta": 0.16}, {"x": 16.2, "target": 10.0}]
)
def test_a_trip_charges_the_window_plus_recovery(env, fields):
    p = quiet()
    s = state_at(env, p, **fields)
    _, _, r, _, info = env.step_env(jax.random.PRNGKey(0), s, jnp.zeros(1), p)
    assert bool(info["tripped"])
    np.testing.assert_allclose(float(r), -(1200 + 6000) * STEP_PRICE, rtol=1e-5)


def test_observation_reads_trolley_drive_rope_angle_and_target(env):
    p = quiet()
    s = state_at(env, p, x=3.0, v=0.2, L=5.0, theta=0.05, target=9.0)
    np.testing.assert_allclose(env.get_obs(s, p), [3.0, 0.2, 5.0, 0.05, 9.0], atol=1e-6)


def test_a_clean_reset_puts_the_load_at_rest_and_the_target_within_reach(env):
    p = CraneParams()
    keys = jax.random.split(jax.random.PRNGKey(3), 256)
    obs, s = jax.vmap(lambda k: env.reset_env(k, p))(keys)
    distance = np.asarray(s.target - s.x)
    assert distance.min() >= 2.0 and distance.max() <= 12.0
    assert float(s.L.min()) >= 2.0 and float(s.L.max()) <= 10.0
    assert float(jnp.abs(s.theta).max()) == 0.0 and float(jnp.abs(s.omega).max()) == 0.0
    np.testing.assert_array_equal(obs[:, 4], s.target)


def test_an_off_centre_pick_swings_the_load_by_the_drawn_amplitude(env):
    p = CraneParams(swing=(0.05, 0.3))
    keys = jax.random.split(jax.random.PRNGKey(4), 256)
    _, s = jax.vmap(lambda k: env.reset_env(k, p))(keys)
    # Small-swing amplitude of the hook's offset, L sin(theta) and its rate.
    amplitude = np.asarray(s.L * jnp.sqrt(jnp.sin(s.theta) ** 2 + s.omega**2 * s.L / G))
    assert amplitude.min() >= 0.05 - 1e-5 and amplitude.max() <= 0.3 + 1e-5


def test_zvd_expert_lands_a_clean_move_and_holds_it(env):
    D, L = 6.0, 4.0
    p = quiet(distance=(D, D), rope=(L, L))
    expert = zvd_expert(p)
    obs, s = env.reset_env(jax.random.PRNGKey(0), p)

    def body(carry, _):
        obs, s, m = carry
        u, m = expert.act(m, obs)
        obs, s, r, _, info = env.step_env(jax.random.PRNGKey(1), s, u, p)
        return (obs, s, m), (r, info["tripped"], s.theta)

    _, (r, tripped, theta) = jax.lax.scan(body, (obs, s, expert.init_state), None, 1200)
    landed = np.asarray(r) == 0.0
    first = int(np.argmax(landed))
    # The recipe's trapezoid at 90 % of the drive's top speed and 75 % of its
    # ramp (Siemens' P6 rule), plus
    # ZVD's one period, plus three time constants of the recipe's position
    # loop, whose gain is a quarter of the speed loop's frequency.
    v, a = 0.9 * float(p.v_max), 0.75 * 2 * float(p.actuator_rate) * float(p.v_max)
    settle = 3.0 / (float(p.drive_freq) / 4.0)
    budget = D / v + v / a + 2 * np.pi * np.sqrt(L / G) + settle
    assert landed.any() and 0.05 * (first + 1) <= budget
    assert landed[first:].all(), "the load left the band after landing"
    assert not np.asarray(tripped).any()
    assert float(np.abs(np.asarray(theta)).max()) < np.radians(2.0)


def test_the_oracles_horizon_covers_the_longest_swing():
    """H26 (owner's amendment, 2026-12-08): a physics horizon covers the longest
    period of the dominant mode. The crane's is the swing on its longest rope,
    2 pi sqrt(10 / 9.81) = 6.34 s (PHYSICS.md: ropes 3 to 10 m)."""
    from target_gym import records

    row = records.load_row("oracle_horizons", "overhead_crane")
    longest_rope = CraneParams().rope[1]
    planned_s = row["P"] * row["T_c_steps"] * CraneParams().delta_t
    assert longest_rope == 10.0
    assert planned_s >= 2 * np.pi * np.sqrt(longest_rope / G)
