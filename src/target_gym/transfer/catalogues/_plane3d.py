"""The 3D airliner's errors, shared by its four tasks (lens program, pilot
2026-12-07). They are the racetrack's catalogue entries, sourced there: the
same aircraft carries the same instruments and the same autopilot whatever
pattern it flies. A task's observation reads each instrument at its own
channel (``READS``), so a sensor entry is moved to that channel, and an
instrument a task does not read is left out. Every task's actions are the
same three demands (plane3d/PHYSICS.md), so the actuator entries carry over,
and the airframe's mass and drag spreads carry over to every pattern.
"""

import dataclasses

from target_gym.transfer.catalogues import plane3d_racetrack as _racetrack
from target_gym.transfer.perturbations import SENSOR_OPS

#: The instrument each of the racetrack's entries errs on. The altimeter's and
#: the airspeed system's errors are fields of the task's hidden plant; the
#: others name an observation channel or an action.
INSTRUMENT = {
    "altimeter_bias": "altimeter",
    "static_port_delay": "altimeter",
    "airspeed_bias": "airspeed",
    "airspeed_drift": "airspeed",
    "gps_noise_x": "gnss_x",
    "gps_noise_y": "gnss_y",
    "pitch_attitude_bias": "pitch",
    "bank_attitude_bias": "bank",
    "bank_demand_rate": "bank demand",
    "pitch_demand_dead_band": "pitch demand",
    "passenger_mass": "airframe",
    "airframe_drag": "airframe",
    "empty_mass_growth": "airframe",
}

_EVERY_PATTERN = {"pitch demand": 1, "bank demand": 2, "airframe": None}

#: Where each task's observation reads each instrument (``plane3d.env``'s
#: ``get_obs_*``): the height, the pitch and bank attitudes, the true airspeed
#: of the air data, and the GNSS position, which the figure-8 reads as the
#: offset to its curve's nearest point.
READS = {
    "plane3d_racetrack": {
        "altimeter": 2, "pitch": 4, "bank": 6, "gnss_x": 11, "gnss_y": 12,
        "airspeed": 23, **_EVERY_PATTERN,
    },
    "plane3d_heading": {
        "altimeter": 2, "pitch": 4, "bank": 6, "airspeed": 16, **_EVERY_PATTERN,
    },
    "plane3d_circle": {
        "altimeter": 2, "pitch": 4, "bank": 6, "gnss_x": 11, "gnss_y": 12,
        **_EVERY_PATTERN,
    },
    "plane3d_figure8": {
        "altimeter": 2, "pitch": 4, "bank": 6, "gnss_x": 12, "gnss_y": 13,
        **_EVERY_PATTERN,
    },
}  # fmt: skip


def entries(reads: dict) -> tuple:
    """The racetrack's entries for an observation that reads each instrument
    at ``reads[instrument]``: a sensor entry on its channel there, the others
    as they are, and none for an instrument ``reads`` lacks."""
    out = []
    for e in _racetrack.ENTRIES:
        instrument = INSTRUMENT[e.name]
        if instrument not in reads:
            continue
        sensor = e.kind == "generic" and e.op in SENSOR_OPS
        out.append(dataclasses.replace(e, target=reads[instrument]) if sensor else e)
    return tuple(out)
