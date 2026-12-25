"""patrol_range_bearing's hidden-plant catalogue. Time in seconds, the task's
``delta_t``.

The wingman reads the lead as ADS-B In does (the owner, 2026-12-08): range
(obs 10, and again as the tracked value, obs 19), azimuth (obs 11) and
elevation (obs 12), worked out from the lead's position reports and its own
fix, and the lead's broadcast velocity (obs 21-23). So the family's
relative-position error and datalink age reach those channels: the relative
GPS error as a range bias and, over the slot's nearest range, as a bearing
bias; the datalink's age on every report together. Its own
instruments and controls are the family's (``_wingman``): altimeter, attitude,
throttle and bank lag.

Left out, with the reason: the lead's attitude (the observation does not carry
it); the slot and the route (the job's definition).
"""

import math

from target_gym.transfer.catalogues import graded, thirds
from target_gym.transfer.catalogues._wingman import (
    AHRS,
    ASE,
    BANK,
    DEG,
    FT,
    LINK,
    RGPS,
    THROTTLE,
    pitch_play,
)
from target_gym.transfer.hidden.patrol import CarriedWakeRangeBearing
from target_gym.transfer.perturbations import Entry

#: The slot's nearest range: 34 m back and 17 m out, where a position error
#: turns into the largest bearing error.
NEAR = math.hypot(34.0, 17.0)
BEARING = (
    f"{RGPS}: 3 ft across the line of sight at the slot's nearest range, {NEAR:.0f} m"
)
#: The channels ADS-B's reports reach: range, azimuth, elevation, the range
#: again, the lead's velocity.
REPORTED = (10, 11, 12, 19, 21, 22, 23)

ENTRIES = (
    Entry(
        "range_bias_10", "generic", "bias", 10, thirds(3 * FT), RGPS, draw="range_bias"
    ),
    Entry(
        "range_bias_19",
        "generic",
        "bias",
        19,
        thirds(3 * FT),
        "the same range read again as the tracked value (one instrument)",
        draw="range_bias",
    ),
    Entry("azimuth_bias", "generic", "bias", 11, thirds(3 * FT / NEAR), BEARING),
    Entry("elevation_bias", "generic", "bias", 12, thirds(3 * FT / NEAR), BEARING),
    *[
        Entry(
            f"datalink_delay_{ch}",
            "generic",
            "delay",
            ch,
            thirds(1.1),
            LINK,
            draw="datalink",
        )
        for ch in REPORTED
    ],
    Entry("pitch_attitude_bias", "generic", "bias", 4, thirds(0.5 * DEG), AHRS),
    Entry("bank_attitude_bias", "generic", "bias", 6, thirds(0.5 * DEG), AHRS),
    Entry("altimeter_bias", "generic", "bias", 2, thirds(80 * FT), ASE),
    Entry("throttle_lag", "generic", "lag", 0, thirds(2.0), THROTTLE),
    Entry("bank_demand_lag", "generic", "lag", 2, thirds(1.0), BANK),
    Entry(
        "wake_carried",
        "deviation",
        "shift",
        "wake_carried",
        (0.0, 1 / 3, 2 / 3, 1.0),
        "PHYSICS.md, the wake: the model leaves out the gust carrying the pair; "
        "Taylor's frozen field as wake_surf flies it; unsourced, accepted by the "
        "owner (2026-12-08): level 3 carries it whole",
        signed=False,
    ),
    pitch_play(),
)


ENTRIES = graded(
    ENTRIES,
    ours=(
        "pitch_attitude_bias",
        "bank_attitude_bias",
        "throttle_lag",
        "bank_demand_lag",
        "wake_carried",
        "pitch_demand_dead_band",
    ),
)


def hidden_env():
    return CarriedWakeRangeBearing()
