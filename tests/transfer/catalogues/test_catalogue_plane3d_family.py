"""The 3D airliner's catalogues share the racetrack's errors (lens program,
pilot 2026-12-07: "the other three share the 3D airframe, so they should
reuse the racetrack's catalogue entries").

Contract: plane3d_heading, plane3d_circle and plane3d_figure8 carry the
racetrack's entries for every instrument their observation reads, each with
the racetrack's kind, op, magnitudes, source and splits; a sensor entry names
the channel where that task's observation reads its instrument, and an
instrument the task does not read is left out. The racetrack's own entries
are what the shared builder makes for its observation, so they did not move.
"""

import jax
import pytest

import target_gym as tg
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
        r = RACETRACK[e.name]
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
    assert {e.name for e in catalogue(task)} == set(RACETRACK) - left_out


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
        dx, dy, _, _, _ = nearest_point_on_twisted_lemniscate(state, params)
        truth |= {"gps_noise_x": dx, "gps_noise_y": dy}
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
