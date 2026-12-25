"""Physics validation for the 3D aircraft's roll extension.

Enforces ``src/target_gym/plane3d/PHYSICS.md``. The longitudinal aerodynamics
are shared with the 2D model and validated in ``tests/plane/``; this file
covers only what the third dimension adds -- banked turns, load factor, and
heading as a derived quantity.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.patrol.env import WakeSurfParams
from target_gym.plane3d.env import PlaneParams3D
from target_gym.registry import REGISTRY

G = 9.81


@pytest.fixture(scope="module")
def params():
    return PlaneParams3D()


# ---------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------


def test_roll_damping_is_in_the_transport_aircraft_range(params):
    """C_lp must be negative (damping) and of transport magnitude."""
    assert -0.6 < params.C_lp < -0.3


def test_wingspan_matches_the_reference_airframe(params):
    """The A320-233's published span, 34.1 m: the airframe of the plant's
    engines and mass (audit tasks-aircraft-9, owner 2026-12-25)."""
    assert params.wingspan == pytest.approx(34.1, rel=0.02)


@pytest.mark.parametrize("make", [PlaneParams3D, WakeSurfParams])
def test_the_span_and_the_aspect_ratio_describe_one_wing(make):
    """The span the roll damping and the wake use is the span the lift slope's
    aspect ratio comes from: A = b^2 / S = 34.1^2 / 122.6 = 9.485."""
    p = make()
    assert p.aspect_ratio == pytest.approx(p.wingspan**2 / p.wings_surface, rel=1e-3)


def test_aileron_moment_arm_is_inside_the_semi_span(params):
    """An aileron cannot act outboard of the wingtip."""
    assert 0.5 < params.moment_arm_aileron / (params.wingspan / 2) < 1.0


# ---------------------------------------------------------------------------
# 2. Banked flight -- the behaviour the third dimension exists for
# ---------------------------------------------------------------------------


def _fly_bank(target_deg, steps=900, tail=500):
    """Demand a bank angle, then measure the resulting turn."""
    spec = REGISTRY["plane3d_heading"]
    env = spec.make_env()
    params = spec.params_cls().replace(max_steps_in_episode=steps + 10)
    step = jax.jit(env.step_env)
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)

    demand = jnp.array([0.2, 0.2, target_deg / 45.0])
    phis, psis, speeds = [], [], []
    for _ in range(steps):
        _, next_state, _, _, info = step(key, state, demand, params)
        # A trip no longer ends the episode: base.failure_kernel restarts the
        # aircraft from a fresh draw, with a new heading. Stop at the trip, as
        # the terminated flag used to, so the measured turn is one flight.
        if bool(info["tripped"]):
            break
        state = next_state
        phis.append(float(state.phi))
        psis.append(float(state.psi))
        speeds.append(float(np.hypot(float(state.x_dot), float(state.y_dot))))

    assert len(psis) >= tail, f"tripped after {len(psis)} steps, before a full tail"
    phi = float(np.mean(phis[-tail:]))
    V = float(np.mean(speeds[-tail:]))
    unwrapped = np.unwrap(psis[-tail:])
    rate = float((unwrapped[-1] - unwrapped[0]) / (len(unwrapped) * params.delta_t))
    return phi, V, rate


@pytest.mark.large
@pytest.mark.parametrize("bank_deg", [10.0, 20.0, 30.0])
def test_banked_turn_matches_the_coordinated_turn_relation(bank_deg):
    """psi_dot = g tan(phi) / V, and nothing in the model computes it.

    Heading falls out of the horizontal velocity, which falls out of the
    tilted lift vector. Reproducing the analytic turn rate means the force
    decomposition and the heading derivation agree -- an agreement that a sign
    error or a missing cos(phi) destroys immediately.
    """
    phi, V, rate = _fly_bank(bank_deg)
    assert abs(np.rad2deg(phi) - bank_deg) < 2.0, "bank hold failed"
    analytic = G * np.tan(phi) / V
    assert rate == pytest.approx(analytic, rel=0.05)


@pytest.mark.large
def test_steeper_bank_turns_faster_and_tighter():
    shallow_phi, shallow_V, shallow_rate = _fly_bank(10.0)
    steep_phi, steep_V, steep_rate = _fly_bank(30.0)
    assert abs(steep_rate) > abs(shallow_rate)
    # Turn radius V / psi_dot must shrink.
    assert abs(steep_V / steep_rate) < abs(shallow_V / shallow_rate)


def test_turn_radius_at_cruise_is_kilometres():
    """Which is why the circle task's reference path is km-scale."""
    phi, V, rate = _fly_bank(30.0)
    radius = abs(V / rate)
    assert 2_000.0 < radius < 40_000.0


def test_load_factor_grows_with_bank():
    """n = 1/cos(phi): the wing must carry more than the weight in a turn."""
    loads = [1.0 / np.cos(np.deg2rad(b)) for b in (0.0, 30.0, 60.0)]
    assert loads[0] == pytest.approx(1.0)
    assert loads[1] == pytest.approx(1.155, rel=0.01)
    assert loads[2] == pytest.approx(2.0, rel=0.01)
    assert loads[0] < loads[1] < loads[2]


def test_a_constant_aileron_commands_a_rate_not_an_angle():
    """Real roll behaviour: hold the stick over and the aircraft keeps rolling.

    This is why the plant carries a bank loop, and it is worth pinning: a model
    that settled at a bank angle for constant aileron would need none. The roll
    moment does not depend on the bank, so the rate where aileron meets damping is
    a steady one at every bank angle.
    """
    from target_gym.plane3d.dynamics import compute_acceleration_3d

    params = PlaneParams3D()
    action = (40_000.0, 0.0, 0.05)

    def roll_accel(phi, rate):
        velocities = jnp.array([200.0, 0.0, 0.0, 0.0, rate])
        positions = jnp.array([0.0, 0.0, 5500.0, 0.02, phi])
        return float(
            compute_acceleration_3d(velocities, positions, action, params)[0][4]
        )

    steady = 0.1 * roll_accel(0.0, 0.0) / (roll_accel(0.0, 0.0) - roll_accel(0.0, 0.1))
    assert steady > 0.0
    for phi in (0.0, 0.5, 1.0):
        assert abs(roll_accel(phi, steady)) < 1e-3


def test_wings_level_reproduces_the_two_dimensional_model(params):
    """At zero bank the 3D aircraft must fly like the 2D one.

    Same lift curve, same drag polar, same atmosphere -- the modules share the
    code path, and this pins that they stay shared.
    """
    from target_gym.plane.env import PlaneParams

    p2 = PlaneParams()
    for attr in ("cl0", "cl_alpha", "aoa_stall", "CL_max", "wings_surface"):
        assert getattr(params, attr) == pytest.approx(getattr(p2, attr)), attr


# ---------------------------------------------------------------------------
# 3. The rolling gust (PHYSICS.md section on turbulence)
# ---------------------------------------------------------------------------
#
# Contract, from MIL-F-8785C's Dryden model: turbulence varies across the span,
# so the wing meets it as a roll rate p_g. It adds to the aircraft's own rate in
# the damping moment, which is C_lp (p - p_g) b / 2V q S b. Above 2000 ft the
# scale length is 533.4 m, and p_g's one-sided spectrum starts at
# Phi_0 = sigma_w^2 / (V L) 0.8 (pi L / 4b)^(1/3), rolling off at pi V / 4b,
# 20 rad/s here, well past the 1 s step. So a 1 s step holds white draws, sized
# to keep Phi_0: a held draw of std s has Phi_0 = s^2 T / pi.


def test_a_rolling_gust_rolls_a_wings_level_aircraft(params):
    from target_gym.plane3d.dynamics import compute_acceleration_3d

    p_g = 0.02  # rad/s
    gusty = params.replace(gust_roll_rate=p_g)
    velocities = jnp.array([230.0, 0.0, 0.0, 0.0, 0.0])
    positions = jnp.array([0.0, 0.0, 5500.0, 0.02, 0.0])
    action = (40_000.0, 0.0, 0.0)

    accel, _ = compute_acceleration_3d(velocities, positions, action, gusty)

    # At 5500 m, rho = 0.6972: q = 18 441 Pa. I_x = m k_x^2 = 73 500 x 5.039^2
    # = 1.866e6 kg m^2 (JSBSim's A320 radius of gyration). L_p = C_lp b^2 q S /
    # (2 V I_x) = -0.4 * 34.1^2 * 18 441 * 122.6 / (2 * 230 * 1.866e6) = -1.225 /s,
    # so a gust of 0.02 rad/s on a still aircraft rolls it at +0.0245 rad/s^2.
    np.testing.assert_allclose(accel[4], 0.0245, rtol=0.01)


def test_the_rolling_gust_keeps_drydens_low_frequency_level(params):
    from target_gym.plane3d.dynamics import rolling_gust

    keys = jax.random.split(jax.random.PRNGKey(0), 20_000)
    draws = jax.vmap(lambda k: rolling_gust(k, 230.0, params))(keys)

    # sigma_w 2 m/s (the OU gust's own std), V 230, L 533.4, b 34.1:
    # Phi_0 = 4 / (230 * 533.4) * 0.8 * (pi * 533.4 / (4 * 34.1))^(1/3)
    #       = 3.261e-5 * 0.8 * 12.29^(1/3) = 3.261e-5 * 0.8 * 2.307
    #       = 6.02e-5 (rad/s)^2 per rad/s,
    # and s = sqrt(pi Phi_0 / 1 s) = 0.01375 rad/s. Sampling error of a std
    # over 20 000 draws is 1 / sqrt(2 * 20 000) = 0.35%, so 1.5% is 4 sigma.
    assert float(jnp.std(draws)) == pytest.approx(0.01375, rel=0.015)
    assert abs(float(jnp.mean(draws))) < 4 * 0.01375 / np.sqrt(20_000)


def test_still_air_has_no_rolling_gust(params):
    from target_gym.plane3d.dynamics import rolling_gust

    still = params.replace(turbulence_sigma=0.0)
    assert float(rolling_gust(jax.random.PRNGKey(0), 230.0, still)) == 0.0


def test_a_rolling_gust_draw_is_the_dryden_size_times_the_normal_draw(params):
    from target_gym.plane3d.dynamics import rolling_gust

    key = jax.random.PRNGKey(3)
    # The same Phi_0 as above: s = sqrt(pi Phi_0 / 1 s) = 0.013751 rad/s at
    # 230 m/s, times the step's standard normal draw.
    expected = 0.013751 * float(jax.random.normal(key))
    assert float(rolling_gust(key, 230.0, params)) == pytest.approx(expected, rel=1e-3)


def test_still_air_gust_has_a_finite_derivative_in_airspeed(params):
    """A planner's model zeroes the turbulence (plan_params). The gust's
    derivative in airspeed must then be 0, not inf * 0 = NaN, or the NaN
    reaches every action the planner differentiates through."""
    from target_gym.plane3d.dynamics import rolling_gust

    still = params.replace(turbulence_sigma=0.0)
    slope = jax.grad(lambda v: rolling_gust(jax.random.PRNGKey(0), v, still))(230.0)
    assert float(slope) == 0.0


@pytest.mark.medium  # reverse mode through an RK4 aircraft: 36 to 54 s on CI
@pytest.mark.parametrize("task", ["plane3d_circle", "plane3d_heading"])
def test_the_planners_model_of_each_aircraft_task_has_a_finite_gradient(task):
    """Every gradient planner on these tasks differentiates the summed reward
    of a rollout of its own model (turbulence zeroed) in the actions. Five
    steps from the start are enough: on the unguarded gust every step's
    gradient was NaN from the first. formation and the patrol tasks read the
    same ``rolling_gust``, whose still-air derivative the test above holds;
    their three-aircraft gradient stopped a CI runner, so it is not run here."""
    from target_gym.experts.mpc import plan_params

    spec = REGISTRY[task]
    env = spec.make_env()
    params = spec.make_test_params()
    _, state = env.reset_env(jax.random.PRNGKey(100), params)
    model = plan_params(spec, params)
    key = jax.random.PRNGKey(0)

    def total_reward(actions):
        def step(s, a):
            _, s2, r, _, _ = env.step_env(key, s, a, model)
            return s2, r

        return jnp.sum(jax.lax.scan(step, state, actions)[1])

    n = env.action_space(params).shape[0]
    grad = jax.grad(total_reward)(jnp.zeros((5, n)))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_scored_turbulence_reaches_the_bank():
    """The review's finding: in the scored turbulence with nothing commanded the
    bank stayed exactly 0. Now p_g works on the roll axis and the inner loop works
    against it. With a held white gust of s = 0.0146 rad/s at 200 m/s and a bank
    loop of time constant T = 1.5 s, the bank's RMS is s sqrt(T / 2) = 0.7 deg, so
    0.2 to 2 deg, and the aileron answers it, Kp_roll times that of its travel."""
    spec = REGISTRY["plane3d_heading"]
    env = spec.make_env()
    # The zone over the whole run, at the 2 m/s stationary gust the derivation
    # above was made for (the scored zone's 0.55 m/s is smaller, Amendment 2).
    params = spec.make_test_params().replace(
        max_steps_in_episode=200, zone_onset_range=(0.0, 0.0), turbulence_sigma=2.0
    )

    def attitude(seed):
        key = jax.random.PRNGKey(seed)
        _, state = env.reset_env(key, params)

        def body(state, k):
            state = env.step_env(k, state, jnp.array([0.0, 0.12, 0.0]), params)[1]
            return state, (state.phi, state.aileron)

        return jax.lax.scan(body, state, jax.random.split(key, 120))[1]

    phi, aileron = jax.jit(jax.vmap(attitude))(jnp.arange(16))
    rms = float(jnp.degrees(jnp.sqrt(jnp.mean(phi[:, 30:] ** 2))))
    assert 0.2 < rms < 2.0
    assert float(jnp.max(jnp.abs(aileron[:, 30:]))) > 0.0


def test_the_3d_engine_shares_the_lag_and_the_idle():
    # As tests/plane/test_plane_physics.py, at 3 000 m (low enough to be under
    # VMO, which this unamended plant trips on): theta = 0.9323, delta = 0.6919,
    # delta / sqrt(theta) = 0.7166, a 2.372 s lag, so 0.05 + 0.95 (1 -
    # e^(-3 / 2.372)) = 0.7317.
    spec = REGISTRY["plane3d_heading"]
    env = spec.make_env()
    params = spec.params_cls().replace(
        turbulence_sigma=0.0,
        target_altitude_range=(3000.0, 3000.0),
        initial_altitude_range=(3000.0, 3000.0),
        initial_altitude_offset_range=(0.0, 0.0),
    )
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    state = state.replace(power=jnp.float32(0.05))
    for _ in range(3):
        _, state, _, _, _ = env.step_env(key, state, jnp.array([1.0, 0, 0]), params)
    assert float(state.power) == pytest.approx(0.7317, abs=2e-3)


def test_the_3d_airframe_is_the_2d_one():
    """PlaneParams3D does not inherit from PlaneParams, so the A320's numbers are
    written twice; every field the two share must agree, or the 3D aircraft is
    another aeroplane. The scored overrides (turbulence, episode, bands) are the
    tasks', not the airframe's, and are left out by taking the class defaults."""
    from target_gym.plane.env import PlaneParams
    from target_gym.plane3d.env import PlaneParams3D

    task_fields = {
        "max_steps_in_episode", "target_altitude_range", "initial_altitude_range",
        "turbulence_sigma", "max_alt", "failure_cost", "rho_floor",
        "rho_floor_tracking", "initial_altitude_offset_range", "economy_weight",
    }  # fmt: skip
    two, three = PlaneParams(), PlaneParams3D()
    shared = (
        set(PlaneParams.__dataclass_fields__) & set(PlaneParams3D.__dataclass_fields__)
    ) - task_fields
    differ = {
        name: (getattr(two, name), getattr(three, name))
        for name in sorted(shared)
        if isinstance(getattr(two, name), float)
        and getattr(two, name) != getattr(three, name)
    }
    assert not differ, differ


# -- The fuel law (owner, 2026-11-24: the 3D A320 takes it, the Hornet does not) ---
#
# Contract: the A320 is one aircraft across tasks, so the 3D one burns by the 2D
# one's law (``plane.dynamics.fuel_flow``, Mattingly's for high-bypass turbofans
# as Roux and Scholz adjusted it [HAMMAMI eq. 2.2]): fuel per newton of thrust is
# ``fuel_speed_slope V + fuel_static sqrt(T / T0)``. The Hornet, on the same 3D
# plant, keeps its constant dry figure, 0.81 lb/(lbf h) [F404]: its parameters
# carry the law's two numbers at zero, which ``fuel_flow`` reads as no law.
#
# Hand-derived: at 5 000 m the standard air is 288.15 - 0.0065 x 5 000 = 255.65 K,
# sqrt(255.65 / 288.15) = 0.94192. At 150 m/s the A320 burns 3.38e-8 x 150 +
# 1.04e-5 x 0.94192 = 5.070e-6 + 9.796e-6 = 1.4866e-5 kg/(N s), so 40 kN of thrust
# cost 0.59464 kg/s; at 250 m/s, 8.450e-6 + 9.796e-6 = 1.8246e-5, 0.72984 kg/s. The
# Hornet's 0.81 lb/(lbf h) is 0.81 x 0.45359 / (4.44822 x 3600) = 2.2943e-5
# kg/(N s), so 0.91773 kg/s for 40 kN at any speed and level.


@pytest.mark.parametrize("speed, kg_per_s", ((150.0, 0.59464), (250.0, 0.72984)))
def test_the_3d_a320_burns_by_the_2d_aircrafts_fuel_law(speed, kg_per_s):
    from target_gym.plane.dynamics import fuel_flow
    from target_gym.plane.env import PlaneParams

    burned = float(fuel_flow(40_000.0, speed, 5_000.0, PlaneParams3D()))
    assert burned == pytest.approx(kg_per_s, rel=1e-3)
    two = float(fuel_flow(40_000.0, speed, 5_000.0, PlaneParams()))
    assert burned == pytest.approx(two, rel=1e-6)


@pytest.mark.parametrize("speed, z", ((150.0, 5_000.0), (250.0, 9_000.0)))
def test_the_hornet_keeps_its_constant_fuel_figure(speed, z):
    from target_gym.patrol.env import PatrolParams
    from target_gym.plane.dynamics import fuel_flow

    burned = float(fuel_flow(40_000.0, speed, z, PatrolParams()))
    assert burned == pytest.approx(0.91773, rel=1e-3)


def test_wake_surfs_a320_burns_by_the_law_too():
    """``wake_surf`` flies an A320 on the patrol's plant: the same aircraft."""
    from target_gym.patrol.env import WakeSurfParams
    from target_gym.plane.dynamics import fuel_flow

    burned = float(fuel_flow(40_000.0, 150.0, 5_000.0, WakeSurfParams()))
    assert burned == pytest.approx(0.59464, rel=1e-3)


def test_a_step_of_level_flight_burns_what_the_law_gives():
    """Established in trim at 5 000 m, the heading task's aircraft burns in one
    second what the law gives for its trim thrust and airspeed, within 2 %
    (the engine and the speed move a little inside the step)."""
    import target_gym as tg
    from target_gym.plane import dynamics as D

    env, params = tg.make("plane3d_heading")
    params = params.replace(
        turbulence_sigma=0.0,
        sensor_noise_scale=0.0,
        target_altitude_range=(5_000.0, 5_000.0),
        target_heading_range=(0.0, 0.0),
    )
    key = jax.random.PRNGKey(5)
    obs, state = env.reset_env(key, params)
    _, after, *_ = env.step_env(key, state, env.trim_action(state, params), params)
    speed = float(obs[env.obs_index["airspeed"]])
    thrust = float(
        D.compute_thrust_output(
            power=state.power,
            thrust_output_at_sea_level=params.thrust_output_at_sea_level,
            rho=D.compute_air_density_from_altitude(state.z),
            M=speed / D.compute_speed_of_sound_from_altitude(state.z),
        )
    )
    per_newton = 3.38e-8 * speed + 1.04e-5 * 0.94192
    assert float(state.fuel - after.fuel) == pytest.approx(
        per_newton * thrust, rel=0.02
    )
