"""The 3D airliner's catalogues share the racetrack's errors (lens program,
pilot 2026-12-07: "the other three share the 3D airframe, so they should
reuse the racetrack's catalogue entries").

Contract: plane3d_heading, plane3d_circle and plane3d_figure8 carry the
racetrack's entries for every instrument their observation reads, each with
the racetrack's kind, op, magnitudes, source and splits; a sensor entry names
the channel where that task's observation reads its instrument, and an
instrument the task does not read is left out. Where a task reads one
instrument on several channels, each channel carries its own entry, drawn
with the racetrack's (``draw``): the figure-8 lags its three height readings
together (pilot, 2026-12-08). The racetrack's own entries
are what the shared builder makes for its observation, so they did not move.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import signal

import target_gym as tg
from target_gym import transfer
from target_gym.plane3d.env import airspeed_3d, nearest_point_on_twisted_lemniscate
from target_gym.transfer import catalogue
from target_gym.transfer.catalogues import _plane3d, plane3d_racetrack

FAMILY = ("plane3d_heading", "plane3d_circle", "plane3d_figure8")
RACETRACK = {e.name: e for e in plane3d_racetrack.ENTRIES}


def test_the_racetracks_entries_are_what_the_shared_builder_makes():
    built = _plane3d.entries(_plane3d.READS["plane3d_racetrack"])
    assert built == tuple(plane3d_racetrack.ENTRIES)


@pytest.mark.parametrize("task", FAMILY)
def test_each_entry_is_the_racetracks_but_for_its_channel(task):
    for e in catalogue(task):
        r = RACETRACK[e.draw or e.name]
        assert (e.kind, e.op, e.magnitude, e.source, e.splits) == (
            r.kind,
            r.op,
            r.magnitude,
            r.source,
            r.splits,
        )


@pytest.mark.parametrize(
    "task, left_out",
    [
        # No position in the heading task's observation.
        ("plane3d_heading", {"gps_noise_x", "gps_noise_y"}),
        # No airspeed in the circle's or the figure-8's observation or score.
        ("plane3d_circle", {"airspeed_bias", "airspeed_drift"}),
        ("plane3d_figure8", {"airspeed_bias", "airspeed_drift"}),
    ],
)
def test_an_instrument_the_task_does_not_read_is_left_out(task, left_out):
    drawn = {e.draw or e.name for e in catalogue(task)}
    assert drawn == set(RACETRACK) - left_out


def _quiet(task):
    env, params = tg.make(task)
    params = params.replace(sensor_noise_scale=0.0)  # no noise, no rounding
    _, state = env.reset_env(jax.random.PRNGKey(4), params)
    return env, params, state


@pytest.mark.parametrize("task", FAMILY)
def test_a_sensor_entry_names_the_channel_reading_its_instrument(task):
    env, params, state = _quiet(task)
    obs = env.get_obs(state, params)
    truth = {"static_port_delay": state.z}
    truth |= {"pitch_attitude_bias": state.theta, "bank_attitude_bias": state.phi}
    if task == "plane3d_circle":
        truth |= {"gps_noise_x": state.x - state.target_x}
        truth |= {"gps_noise_y": state.y - state.target_y}
    if task == "plane3d_figure8":
        # The offset to the curve's nearest point moves with the position read.
        # So do its vertical part and the distance to the curve, with the height.
        dx, dy, dz, distance, _ = nearest_point_on_twisted_lemniscate(state, params)
        truth |= {"gps_noise_x": dx, "gps_noise_y": dy}
        truth |= {"static_port_delay_dz": dz, "static_port_delay_distance": distance}
    sensors = [e for e in catalogue(task) if isinstance(e.target, int)]
    sensors = [e for e in sensors if e.kind == "generic" and e.op != "rate"]
    sensors = [e for e in sensors if e.op != "dead_band"]
    assert {e.name for e in sensors} == set(truth)
    for e in sensors:
        assert float(obs[e.target]) == pytest.approx(float(truth[e.name]), abs=1e-4)


def test_the_heading_tasks_airspeed_reading_is_where_its_hidden_plant_reads_it():
    env, params, state = _quiet("plane3d_heading")
    obs = env.get_obs(state, params)
    channel = _plane3d.READS["plane3d_heading"]["airspeed"]
    assert float(obs[channel]) == pytest.approx(float(airspeed_3d(state, params)))


# The figure-8 reads its height three times: the height itself (observation 2),
# the vertical part of its offset to the curve (14) and its distance to the
# curve (19), the tracked output. A static port's lag delays every reading
# taken from the altimeter, so the three lag together, by one draw (pilot,
# 2026-12-08: "Lag all three altimeter-derived channels ... with one shared
# draw"). From transfer v2 the lag is a first-order response (audit s2r-12,
# 2026-12-25: US 5,349,347 names a lag can), no longer whole steps of delay.
FIGURE8_HEIGHT_READINGS = (2, 14, 19)


def _open_loop(env, params, steps=12):
    """Observations under the same open-loop demands on any plant."""

    def run(p):
        obs, state = env.reset_env(jax.random.PRNGKey(0), p)

        def body(carry, t):
            state = carry
            action = 0.2 * jnp.sin(0.3 * t) * jnp.ones(3)
            key = jax.random.fold_in(jax.random.PRNGKey(1), t)
            obs, state, _, _, _ = env.step_env(key, state, action, p)
            return state, obs

        return jax.lax.scan(body, state, jnp.arange(steps))[1]

    return np.asarray(jax.jit(run)(params))


def test_the_figure8s_static_lag_delays_every_height_reading_by_one_draw():
    env, params = transfer.make_plant("plane3d_figure8", "dev", 5, level=3)
    tau = float(params.transfer["static_port_delay"])
    assert tau > 0
    lags = [e.name for e in catalogue("plane3d_figure8") if e.op == "response"]
    assert set(lags) >= {"static_port_delay"} | {
        f"static_port_delay_{x}" for x in ("dz", "distance")
    }
    prompt = params.replace(transfer={**params.transfer, **dict.fromkeys(lags, 0.0)})
    lagged, current = _open_loop(env, params), _open_loop(env, prompt)
    first = np.asarray(env.reset_env(jax.random.PRNGKey(0), prompt)[0])
    # y_k = c x_k + (1 - c) y_{k-1} from the reset's reading (scipy's filter).
    c = 1 - np.exp(-params.delta_t / tau)
    for ch in FIGURE8_HEIGHT_READINGS:
        want, _ = signal.lfilter(
            [c], [1, c - 1], current[:, ch], zi=[(1 - c) * first[ch]]
        )
        np.testing.assert_allclose(lagged[:, ch], want, rtol=1e-5, err_msg=str(ch))
    others = [ch for ch in range(lagged.shape[1]) if ch not in FIGURE8_HEIGHT_READINGS]
    np.testing.assert_array_equal(lagged[:, others], current[:, others])
