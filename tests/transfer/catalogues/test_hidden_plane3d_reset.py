"""The 3D airliner's hidden plants start established on the indicated level.

Contract (the owner, 2026-12-08, "Approve, re-record four", on the racetrack's
transfer record):
a crew established in a hold, a heading or a pattern flies its level on the
altimeter, so on a plant whose altimeter reads ``e`` metres high the aircraft
starts ``e`` below its level, where the altimeter shows the level. It starts
in level flight, as on the design model. With no error it starts on the level
itself (each task's bit-identity test holds the rest of the design model).

Hand-derived: at a level ``L`` and an error of +15 m the aircraft starts at
``L - 15``; at -15 m, at ``L + 15``.
"""

import jax
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.plane3d_circle import IndicatedCircle
from target_gym.transfer.hidden.plane3d_figure8 import IndicatedFigure8
from target_gym.transfer.hidden.plane3d_heading import IndicatedHeading
from target_gym.transfer.hidden.plane3d_racetrack import IndicatedHold, IndicatedParams

PLANTS = {
    "plane3d_racetrack": IndicatedHold,
    "plane3d_heading": IndicatedHeading,
    "plane3d_circle": IndicatedCircle,
    "plane3d_figure8": IndicatedFigure8,
}
# float32 at a level of up to 26 000 ft (7 925 m): a step of 0.5 mm.
TOL = 2e-3


def _reset(task, error):
    _, params = tg.make(task, scenario="normal")
    plant = widen(params, IndicatedParams, altimeter_error=error)
    return PLANTS[task]().reset_env(jax.random.PRNGKey(3), plant)[1]


@pytest.mark.parametrize("task", sorted(PLANTS))
@pytest.mark.parametrize("error", [15.0, -15.0])
def test_starts_on_the_level_its_altimeter_shows(task, error):
    state = _reset(task, error)
    assert float(state.z) == pytest.approx(
        float(state.target_altitude) - error, abs=TOL
    )
    assert float(state.z_dot) == 0.0


@pytest.mark.parametrize("task", sorted(PLANTS))
def test_starts_on_the_level_with_no_error(task):
    state = _reset(task, 0.0)
    assert float(state.z) == float(state.target_altitude)
