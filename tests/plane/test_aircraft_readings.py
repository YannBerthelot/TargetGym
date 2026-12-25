"""The ten aircraft tasks' readings, against docs/proposals/measurement-noise.md.

Contract, from the proposal's Aircraft table and its refutation notes, not from
the code:

- Each reading scatters by its table sigma and lands on its table step.
- ``theta``, ``phi``, ``power``, ``stick`` and ``aileron`` are rounding only.
- ``gamma``, ``psi`` and ``lead.psi`` are worked out from the velocities read, so
  they carry no noise of their own, and their scatter is ``0.03 m/s / V``.
- Path and slot errors are computed from the readings behind them.
- Setpoints, slot geometry and the turn schedule stay exact. The commanded
  airspeed is the schedule at the altitude read, the 3D aircraft's from the
  start and the 2D aircraft's since plane-v2 (audit tasks-aircraft-8, owner
  2026-12-25), so it says no more of the altitude than the altimeter does.
- ``sensor_noise_scale = 0`` gives the stored state, whatever it holds.
- ``patrol_range_bearing`` reads the lead as ADS-B In does (the owner,
  2026-12-08, "Design on ADS-B too"): the lead's GNSS fix, 0.27 m as
  ``patrol``'s, reported in 5.1 m steps and its baro altitude in 25 ft steps
  [patrol/REALITY.md, N1]. Range, azimuth and elevation are worked out from
  those reports and the wingman's own fix, so straight behind at range R they
  scatter, unrounded, by ``0.27 m x sqrt(2)``, ``0.27 m x sqrt(2) / R`` and
  ``0.2 m x sqrt(2) / R``. Elevation has one altitude path with ``lead.z``, so
  rounded it scatters by ``25 ft / sqrt(12) / range``: 0.0088 rad at 250 m. The
  lead's broadcast velocity (obs 21-23, the owner, 2026-12-08, "Add broadcast
  velocity") is its ground velocity in ADS-B's steps, 1 kt a horizontal
  component and 64 ft/min of vertical rate [patrol/REALITY.md, D1].
- A trip stays true: a measured copy is charged the trip it is told about.

Figures are written out here, so a wrong table in the source fails.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import registry
from target_gym.base import measured_state
from target_gym.formation.marl import FormationMARL
from target_gym.plane3d.env import (
    nearest_point_on_twisted_lemniscate,
    racetrack_guidance,
)
from target_gym.reward import tracking_cost

#: Each task compiles its readings in each worker, seconds apiece at 10 tasks.
pytestmark = pytest.mark.medium

FT, KT, DEG = 0.3048, 1852.0 / 3600.0, np.pi / 180.0

SIGMA = {
    "z": 0.2,
    "x_dot": 0.03,
    "y_dot": 0.03,
    "z_dot": 0.03,
    "theta_dot": 4.3e-6,
    "phi_dot": 4.3e-6,
}
STEP = {
    "z": FT,
    "x_dot": 0.125 * KT,
    "y_dot": 0.125 * KT,
    "z_dot": FT / 60.0,
    "theta": 0.010986 * DEG,
    "phi": 0.010986 * DEG,
    "theta_dot": 0.015625 * DEG,
    "phi_dot": 0.015625 * DEG,
    "power": 0.003,
    "stick": 1.6e-3,
    "aileron": 2.6e-3,
}
ROUNDING_ONLY = ("theta", "phi", "power", "stick", "aileron")


def _seat(offset, power):
    """Where one 3D aircraft's readings sit in the observation."""
    channels = dict(
        x_dot=0,
        y_dot=1,
        z=2,
        z_dot=3,
        theta=4,
        theta_dot=5,
        phi=6,
        phi_dot=7,
        gamma=8,
        psi=9,
        power=power,
        stick=power + 1,
        aileron=power + 2,
    )
    return {k: v + offset for k, v in channels.items()}


_PLANE = dict(x_dot=0, z=1, z_dot=2, theta=3, theta_dot=4, gamma=5, power=7, stick=8)
#: Each task's aircraft, as obs channels. The formation has 22 lead values,
#: then 26 per wingman.
SEATS = {
    "plane": [_PLANE],
    "plane_energy": [_PLANE],
    "plane_sine": [_PLANE],
    "plane3d_heading": [_seat(0, 12)],
    "plane3d_circle": [_seat(0, 14)],
    "plane3d_racetrack": [_seat(0, 15)],
    "plane3d_figure8": [_seat(0, 16)],
    "patrol": [_seat(0, 21)],
    "patrol_range_bearing": [_seat(0, 16)],
    "formation": [_seat(0, 12), _seat(22, 21), _seat(48, 21)],
}
#: Channels that must never move: setpoints, slot geometry, the turn rate and
#: the constant-zero targets.
EXACT = {
    "plane": (6,),
    "plane_energy": (6,),
    "plane_sine": (6,),
    "plane3d_heading": (10, 11),
    "plane3d_circle": (10, 13),
    "plane3d_racetrack": (10, 13, 14),
    "plane3d_figure8": (10, 11, 20),
    "patrol": (16, 17, 18, 25),
    "patrol_range_bearing": (13, 14, 15, 20),
    "formation": (10, 11, 15, 38, 39, 40, 47, 64, 65, 66, 73),
}
#: A relative quantity scatters as both ends' readings, sqrt(2) of one.
ROOT2 = float(np.sqrt(2.0))
PATROL_RELATIVE = {
    10: 0.27 * ROOT2,  # e_back
    11: 0.27 * ROOT2,  # e_right
    12: 0.2 * ROOT2,  # e_up
    15: 0.03 * ROOT2,  # rv_up
}
OTHER_SCATTER = {
    "plane3d_circle": {11: 0.27, 12: 0.27},
    "plane3d_racetrack": {11: 0.27, 12: 0.27},
    "patrol": PATROL_RELATIVE,
    # Range, azimuth and elevation scatter with the geometry:
    # ``test_range_and_bearing_are_worked_out_from_the_two_fixes``.
    "formation": {
        16: 0.27 * ROOT2,  # the first wingman's error, in the lead's seat
        17: 0.27 * ROOT2,
        18: 0.2 * ROOT2,
        **{k + 22: v for k, v in PATROL_RELATIVE.items()},
    },
}
TASKS = list(SEATS)
every_task = pytest.mark.parametrize("name", TASKS)
N_DRAWS = 4000
#: The standard error of a scatter from 4000 draws is 1/sqrt(2 * 4000), 0.9%.
SCATTER_REL = 0.05


def _unrounded(env):
    env.readings = tuple(type(r)(**{**vars(r), "step": 0.0}) for r in env.readings)
    return env


@functools.cache
def _task(name):
    """``(env, params, a stepped state, the true observation)``."""
    spec = registry.get(name)
    env, params = spec.env_factory(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    space = env.action_space(params)
    action = jnp.zeros(space.shape, jnp.float32)
    state = env.step_env(key, state, action, params)[1]
    quiet = params.replace(sensor_noise_scale=0.0)
    return env, params, state, np.asarray(env.get_obs(state, quiet), np.float64)


def _read(env, state, params, n=N_DRAWS):
    """The observation of one plant state at ``n`` update indices, each a fresh
    draw, since noise comes from the episode key and the update."""
    obs = jax.vmap(lambda t: env.get_obs(state.replace(time=t), params))
    return np.asarray(jax.jit(obs)(jnp.arange(n)), np.float64)


@functools.cache
def _draws(name):
    """Rounded readings, with noise."""
    env, params, state, _ = _task(name)
    return _read(env, state, params)


@functools.cache
def _unrounded_draws(name):
    _, params, state, _ = _task(name)
    env = _unrounded(registry.get(name).env_factory())
    return _read(env, state, params)


def _speed(name, seat):
    env, params, state, true = _task(name)
    v = [true[seat[k]] for k in ("x_dot", "y_dot", "z_dot") if k in seat]
    return float(np.linalg.norm(v))


def _wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


# ---------------------------------------------------------------------------
# Noise reaches the expected channels
# ---------------------------------------------------------------------------


@every_task
def test_each_reading_scatters_by_its_figure(name):
    true, draws = _task(name)[3], _unrounded_draws(name)
    expected = {
        channel: SIGMA[field]
        for seat in SEATS[name]
        for field, channel in seat.items()
        if field in SIGMA
    }
    expected.update(OTHER_SCATTER.get(name, {}))
    for channel, sigma in expected.items():
        scatter = np.std(draws[:, channel] - true[channel])
        assert scatter == pytest.approx(sigma, rel=SCATTER_REL), f"channel {channel}"


@every_task
def test_each_reading_lands_on_its_step(name):
    draws = _draws(name)
    for seat in SEATS[name]:
        for field, channel in seat.items():
            if field in STEP:
                k = draws[:, channel] / STEP[field]
                # float32 observations, as a fraction of a step.
                tol = 2 * np.spacing(np.abs(draws[:, channel]).max().astype(np.float32))
                assert np.abs(k - np.round(k)).max() <= tol / STEP[field] + 1e-3


@every_task
def test_rounding_only_readings_have_no_scatter(name):
    true, draws = _task(name)[3], _draws(name)
    for seat in SEATS[name]:
        for field in ROUNDING_ONLY:
            if field in seat:
                column = draws[:, seat[field]]
                assert np.ptp(column) == 0.0, field
                assert np.abs(column[0] - true[seat[field]]) <= STEP[field] * 0.51


@every_task
def test_setpoints_stay_exact(name):
    """Each draw's setpoints equal the noise-free observation's at the same
    update index: the draws step the clock for fresh noise, and a setpoint may
    be scheduled in time (``plane_energy``'s clearances)."""
    env, params, state, _ = _task(name)
    true = _read(env, state, params.replace(sensor_noise_scale=0.0))
    draws = _draws(name)
    for channel in EXACT[name]:
        np.testing.assert_array_equal(
            draws[:, channel].astype(np.float32), true[:, channel].astype(np.float32)
        )


@pytest.mark.parametrize("name", ["plane", "plane_energy", "plane_sine"])
def test_the_2d_commanded_airspeed_says_no_more_of_the_altitude_than_the_altimeter(
    name,
):
    """Two plant states 0.1 m apart, drawn with the same noise: where they read
    the same altitude they show the same commanded airspeed. Worked out on the
    true altitude it would differ by 0.1 m x 0.0034 (m/s)/m on the M 0.78
    schedule at FL330 (0.0050 at 290 KCAS and 5 000 m), about 20 float32 steps
    at 230 m/s. The draws read alike about 2 in 3 times: 0.1 m of a 1 ft step."""
    env, params, state, _ = _task(name)
    low = _read(env, state, params)
    high = _read(env, state.replace(z=state.z + 0.1), params)
    z, target = SEATS[name][0]["z"], env.obs_index["target_speed"]
    alike = low[:, z] == high[:, z]
    assert alike.sum() > N_DRAWS // 2
    np.testing.assert_array_equal(low[alike, target], high[alike, target])


# ---------------------------------------------------------------------------
# Derived channels inherit the readings behind them
# ---------------------------------------------------------------------------


@every_task
def test_gamma_and_psi_are_the_velocities_read(name):
    """On the same observation, so no separate draw can sit between them."""
    draws = _draws(name)[:500]
    for seat in SEATS[name]:
        vx, vz = draws[:, seat["x_dot"]], draws[:, seat["z_dot"]]
        if "y_dot" in seat:
            vy = draws[:, seat["y_dot"]]
            np.testing.assert_allclose(
                _wrapped(draws[:, seat["psi"]] - np.arctan2(vy, vx)), 0.0, atol=1e-6
            )
            vx = np.hypot(vx, vy)
        np.testing.assert_allclose(
            draws[:, seat["gamma"]], np.arctan2(vz, vx), atol=1e-6
        )


@every_task
def test_angle_scatter_is_velocity_scatter_over_speed(name):
    """1.3e-4 rad at 230 m/s, scaling as 0.03 / V."""
    true, draws = _task(name)[3], _unrounded_draws(name)
    for seat in SEATS[name]:
        for angle in ("gamma", "psi"):
            if angle in seat:
                scatter = np.std(_wrapped(draws[:, seat[angle]] - true[seat[angle]]))
                assert scatter == pytest.approx(0.03 / _speed(name, seat), rel=0.1)


def _measured(name, n=64):
    env, params, state, _ = _task(name)
    return (
        env,
        params,
        [measured_state(env, state.replace(time=t), params) for t in range(n)],
    )


@pytest.mark.parametrize("name", ["plane3d_circle", "plane3d_racetrack"])
def test_a_relative_position_is_the_position_read_less_the_centre(name):
    env, params, copies = _measured(name)
    for t, m in enumerate(copies):
        obs = _draws(name)[t]
        assert obs[11] == pytest.approx(float(m.x - m.target_x), abs=1e-2)
        assert obs[12] == pytest.approx(float(m.y - m.target_y), abs=1e-2)


def test_the_racetrack_guidance_inherits_the_position_read():
    env, params, copies = _measured("plane3d_racetrack", n=8)
    for t, m in enumerate(copies):
        obs = _draws("plane3d_racetrack")[t]
        np.testing.assert_allclose(
            obs[18:21], [float(v) for v in racetrack_guidance(m)], atol=1e-2
        )


def test_the_figure8_distance_inherits_the_position_read():
    """The observed distance is the one worked out from the position read. The
    figure's coordinates reach 38 km, where a float32 step is 3.9 mm, and the
    two computations round apart by up to a step or two: 1 cm, under a
    twentieth of the GNSS fix's 0.27 m, which a distance not read from it would
    miss by."""
    env, params, copies = _measured("plane3d_figure8", n=8)
    for t, m in enumerate(copies):
        distance = nearest_point_on_twisted_lemniscate(m, params)[3]
        assert _draws("plane3d_figure8")[t][19] == pytest.approx(
            float(distance), abs=0.01
        )


def test_the_slot_frame_turns_with_the_lead_velocities_read():
    """The lead's psi is its measured track: at 300 m a stored heading would
    sit 0.04 m away from these (``lead.psi`` in the refutation notes)."""
    env, params, copies = _measured("patrol")
    for t, m in enumerate(copies):
        obs = _draws("patrol")[t]
        f, lead = m.follower, m.lead
        psi = np.arctan2(float(lead.y_dot), float(lead.x_dot))
        dx, dy = float(f.x) - float(lead.x), float(f.y) - float(lead.y)
        back = -(dx * np.cos(psi) + dy * np.sin(psi))
        right = dx * np.sin(psi) - dy * np.cos(psi)
        assert obs[10] == pytest.approx(back - float(m.slot_back), abs=3e-3)
        assert obs[11] == pytest.approx(right - float(m.slot_right), abs=3e-3)
        up = float(f.z) - float(lead.z) - float(m.slot_up)
        assert obs[12] == pytest.approx(up, abs=2e-3)
        own = np.arctan2(float(f.y_dot), float(f.x_dot))
        assert _wrapped(obs[19] - (psi - own)) == pytest.approx(0.0, abs=1e-6)
        speed = np.linalg.norm(
            [float(lead.x_dot), float(lead.y_dot), float(lead.z_dot)]
        )
        assert obs[20] == pytest.approx(speed, abs=1e-4)


def test_the_lead_seat_and_the_wingman_read_one_slot_error():
    """One lead fix goes to every seat."""
    draws = _draws("formation")[:500]
    np.testing.assert_allclose(draws[:, 16:19], draws[:, 32:35], atol=1e-3)
    np.testing.assert_allclose(draws[:, 19:22], draws[:, 58:61], atol=1e-3)


# ---------------------------------------------------------------------------
# Scale 0
# ---------------------------------------------------------------------------


def _set_stored_angles(state, gamma, psi):
    """``state`` with the angles stored apart from what its velocities give."""

    def on(aircraft):
        fields = dict(gamma=gamma)
        if hasattr(aircraft, "psi"):
            fields["psi"] = psi
        return aircraft.replace(**fields)

    if hasattr(state, "follower"):
        return state.replace(follower=on(state.follower))
    if hasattr(state, "wingmen"):
        return state.replace(lead=on(state.lead))
    return on(state)


@every_task
def test_at_scale_zero_the_angles_are_the_stored_ones(name):
    env, params, state, _ = _task(name)
    seat = SEATS[name][0]
    moved = _set_stored_angles(state, 0.25, 1.5)
    quiet = np.asarray(env.get_obs(moved, params.replace(sensor_noise_scale=0.0)))
    assert quiet[seat["gamma"]] == pytest.approx(0.25, abs=1e-6)
    noisy = np.asarray(env.get_obs(moved, params))
    assert noisy[seat["gamma"]] != pytest.approx(0.25, abs=1e-2)
    if "psi" in seat:
        assert quiet[seat["psi"]] == pytest.approx(1.5, abs=1e-6)


# ---------------------------------------------------------------------------
# patrol_range_bearing
# ---------------------------------------------------------------------------

BO = "patrol_range_bearing"
RANGE, AZIMUTH, ELEVATION, TRACKED_RANGE = 10, 11, 12, 19
LEAD_VELOCITY = (21, 22, 23)


def test_range_is_one_reading_in_both_its_channels():
    draws = _draws(BO)
    np.testing.assert_array_equal(draws[:, RANGE], draws[:, TRACKED_RANGE])


@pytest.mark.parametrize("metres", [60.0, 250.0])
def test_range_and_bearing_are_worked_out_from_the_two_fixes(metres):
    """Level and straight behind, at range R: the range's error is the two
    fixes' along the line of sight, 0.27 m x sqrt(2); the azimuth's their error
    across it over R; the elevation's the two altitudes' over R, 0.2 m x
    sqrt(2) / R. Unrounded, so these are the scatters alone."""
    _, params, state = _at_range(metres)
    env = _unrounded(registry.get(BO).env_factory())
    true = np.asarray(env.get_obs(state, params.replace(sensor_noise_scale=0.0)))
    draws = _read(env, state, params)
    root2 = np.sqrt(2.0)
    expected = {
        RANGE: 0.27 * root2,
        AZIMUTH: 0.27 * root2 / metres,
        ELEVATION: 0.2 * root2 / metres,
    }
    for channel, sigma in expected.items():
        scatter = np.std(draws[:, channel] - true[channel])
        assert scatter == pytest.approx(sigma, rel=SCATTER_REL), f"channel {channel}"


def test_the_lead_s_broadcast_velocity_is_its_ground_velocity():
    _, _, state, true = _task(BO)
    lead = state.lead
    np.testing.assert_allclose(
        true[list(LEAD_VELOCITY)],
        [float(lead.x_dot), float(lead.y_dot), float(lead.z_dot)],
        rtol=1e-6,
    )


def test_the_lead_s_broadcast_velocity_lands_on_adsb_resolution():
    """ADS-B's airborne velocity, subsonic: each ground-speed component in 1 kt,
    the vertical rate in 64 ft/min [D1]."""
    draws = _draws(BO)
    for channel, step in zip(LEAD_VELOCITY, (KT, KT, 64 * FT / 60.0)):
        k = draws[:, channel] / step
        tol = 2 * np.spacing(np.abs(draws[:, channel]).max().astype(np.float32))
        assert np.abs(k - np.round(k)).max() <= tol / step + 1e-3, f"channel {channel}"


def test_the_leads_fix_lands_on_adsb_resolution():
    """ADS-B reports the lead's position in 5.1 m steps [N1]; the measured
    copy the range and bearing come from holds the report."""
    _, _, copies = _measured(BO)
    for m in copies:
        for x in (float(m.lead.x), float(m.lead.y)):
            k = x / 5.1
            assert abs(k - round(k)) < 1e-3


def _at_range(metres):
    """Level with the lead, ``metres`` straight behind, in a state whose lead
    altitude sweeps one 25 ft coding step."""
    env, params, state, _ = _task(BO)
    psi = state.lead.psi
    lead = state.lead.replace(z=7000.0)
    follower = state.follower.replace(
        x=lead.x - metres * jnp.cos(psi),
        y=lead.y - metres * jnp.sin(psi),
        z=7000.0,
    )
    return env, params, state.replace(lead=lead, follower=follower)


@pytest.mark.parametrize("metres", [250.0, 500.0])
def test_elevation_scatters_as_the_altitude_coding_over_range(metres):
    """25 ft / sqrt(12) = 2.2 m, so 0.0088 rad at 250 m and half that at 500.
    The follower's own altimeter adds 0.2 m, 0.4% in quadrature."""
    env, params, state = _at_range(metres)
    code = 25 * FT
    offsets = (jnp.arange(2000) + 0.5) / 2000 * code

    def read(offset):
        s = state.replace(lead=state.lead.replace(z=state.lead.z + offset))
        return (
            env.get_obs(s, params)[ELEVATION],
            env.get_obs(s, params.replace(sensor_noise_scale=0.0))[ELEVATION],
        )

    read_, true = jax.jit(jax.vmap(read))(offsets)
    rms = np.sqrt(np.mean((np.asarray(read_) - np.asarray(true)) ** 2))
    assert rms == pytest.approx(0.0088 * 250.0 / metres, rel=0.06)


def test_elevation_agrees_with_the_altitudes_read():
    """One altitude path: what elevation says of the lead is what ``lead.z``
    reads, the 25 ft Mode S report, in the measured reward as well."""
    env, params, copies = _measured(BO)
    for t, m in enumerate(copies):
        obs = _draws(BO)[t]
        dx, dy = float(m.lead.x - m.follower.x), float(m.lead.y - m.follower.y)
        dz = float(m.lead.z) - float(m.follower.z)
        assert obs[ELEVATION] == pytest.approx(
            np.arctan2(dz, np.hypot(dx, dy)), abs=1e-5
        )
        k = float(m.lead.z) / (25 * FT)
        assert abs(k - round(k)) < 1e-3


# ---------------------------------------------------------------------------
# Reward and trips
# ---------------------------------------------------------------------------


def test_the_measured_cost_is_the_cost_of_the_altitude_and_track_read():
    """The heading task's cost, worked from the observation the policy got
    (Amendment 2's bands): the altitude past +-65 ft and the airspeed past
    +-10 kt of the assigned speed, both as read, and the operator's economy
    (Amendment 4) on the power, height and airspeed read. One step after the
    clearance the turn is still allowed, so the heading costs nothing yet."""
    from target_gym.plane.dynamics import economy_cost, speed_band_excess

    env, params = tg.make("plane3d_heading")
    i = env.obs_index
    key = jax.random.PRNGKey(1)
    _, state = env.reset_env(key, params)
    # 5 m past the +-65 ft band, where the altimeter's noise moves the cost
    # (inside the band it costs nothing either way).
    state = state.replace(z=state.target_altitude - params.e_tol_altitude - 5.0)
    obs, new, reward, _, info = env.step_env(key, state, jnp.zeros(3), params)
    altitude = tracking_cost(
        obs[i["target_altitude"]] - obs[i["z"]],
        params.e_floor_altitude,
        params.e_tol_altitude,
        params.tracking_exponent,
    )
    speed = speed_band_excess(obs[i["z"]], obs[i["airspeed"]], params) ** 2
    economy = economy_cost(
        obs[i["power"]], obs[i["z"]], obs[i["airspeed"]], obs[i["target_speed"]], params
    )
    turn_left = jnp.abs(
        jnp.arctan2(
            jnp.sin(obs[i["heading"]] - obs[i["target_heading"]]),
            jnp.cos(obs[i["heading"]] - obs[i["target_heading"]]),
        )
    )
    assert float(turn_left) <= float(new.heading_change) + 0.01
    assert float(info["measured_reward"]) == pytest.approx(
        -float(altitude + speed + economy), rel=1e-4, abs=1e-6
    )
    assert float(reward) != pytest.approx(float(info["measured_reward"]), rel=1e-5)


def _out_of_the_envelope(state):
    """``state`` with an aircraft below the floor."""
    if hasattr(state, "follower"):
        return state.replace(follower=state.follower.replace(z=-100.0))
    if hasattr(state, "wingmen"):
        return state.replace(lead=state.lead.replace(z=-100.0))
    return state.replace(z=-100.0)


@every_task
def test_a_measured_copy_is_charged_the_trip_it_is_given(name):
    env, params, state, _ = _task(name)
    crashed = _out_of_the_envelope(state)
    charged = env.reward_terms(crashed, params)
    told_not = env.reward_terms(crashed, params, tripped=jnp.array(False))
    told_yes = env.reward_terms(state, params, tripped=jnp.array(True))
    assert float(charged["failure"]) > 0.0
    assert float(told_not["failure"]) == 0.0
    assert float(told_yes["failure"]) == pytest.approx(float(charged["failure"]))


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def test_every_formation_size_has_an_actuator_of_its_own_size():
    from target_gym import Formation

    env = Formation(num_wingmen=4)
    params = env.default_params.replace(actuator_dead_band=0.1)
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    assert state.actuator_held.shape == (15,)
    # Dead band 10% of a span of 2: f_D = 0.1 (``test_actuators.py``).
    new = env.step_env(key, state, jnp.full(15, 0.5), params)[1]
    np.testing.assert_allclose(new.actuator_held, 0.4, atol=1e-6)


def test_the_multi_agent_view_reads_at_the_params_it_is_given():
    marl = FormationMARL()
    params = marl.default_params.replace(sensor_noise_scale=0.0)
    _, state = marl.reset(jax.random.PRNGKey(0), params)
    obs = marl.get_obs(state, params)
    assert float(obs["lead"][2]) == pytest.approx(float(state.lead.z))


@pytest.mark.large
@pytest.mark.parametrize("seed", range(100, 104))
def test_the_range_bearing_expert_survives_its_readings(seed):
    """On its readings (the lead's ADS-B reports, 5.1 m and 25 ft steps, since
    2026-12-08) the estimator flies every training seed without a trip. Under
    TCAS's 15 m of range noise, 21 m/s of lead speed differenced raw, it
    tripped on all of them."""
    env, params = tg.make(BO)
    ctrl = registry.get(BO).make_pid_controller()
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset_env(key, params)

    def body(carry, t):
        obs, state, memory = carry
        action, memory = ctrl.step(ctrl.params, memory, obs, jnp)
        obs, state, _, _, info = env.step_env(
            jax.random.fold_in(key, t), state, action, params
        )
        return (obs, state, memory), info["tripped"]

    steps = jnp.arange(int(params.max_steps_in_episode))
    _, tripped = jax.lax.scan(body, (obs, state, ctrl.init_state), steps)
    assert not np.any(tripped)
