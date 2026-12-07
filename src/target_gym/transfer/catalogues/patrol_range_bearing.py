"""patrol_range_bearing's hidden-plant catalogue. Time in seconds, the task's
``delta_t``.

The wingman sees the lead by camera: range (obs 10, and again as the tracked
value, obs 19), azimuth (obs 11) and elevation (obs 12), one image a step. Its
own instruments and controls are the family's (``_wingman``): altimeter,
attitude, throttle and bank lag. No datalink: the lead's state does not reach
it.

Left out, with the reason: the relative GPS and the datalink (this wingman has
neither); the slot and the route (the job's definition).
"""

from target_gym.transfer.catalogues import thirds
from target_gym.transfer.catalogues._wingman import (
    AHRS,
    ASE,
    BANK,
    DEG,
    FT,
    THROTTLE,
    pitch_play,
)
from target_gym.transfer.hidden.patrol import CarriedWakeRangeBearing
from target_gym.transfer.perturbations import Entry

CAMERA = "ours: the lead seen by a camera"
VISION = f"{CAMERA}; image processing up to one 1 s step old at level 3"

ENTRIES = (
    Entry(
        "range_bias_10",
        "generic",
        "bias",
        10,
        thirds(1.2),
        f"{CAMERA}: 2 % of the 60 m slot range at level 3, a size or stereo range",
        draw="range_bias",
    ),
    Entry(
        "range_bias_19",
        "generic",
        "bias",
        19,
        thirds(1.2),
        "the same range read again as the tracked value (one instrument)",
        draw="range_bias",
    ),
    Entry(
        "azimuth_bias",
        "generic",
        "bias",
        11,
        thirds(0.5 * DEG),
        f"{CAMERA}: a boresight half a degree off at level 3",
    ),
    Entry(
        "elevation_bias",
        "generic",
        "bias",
        12,
        thirds(0.5 * DEG),
        f"{CAMERA}: a boresight half a degree off at level 3",
    ),
    *[
        Entry(
            f"vision_delay_{ch}",
            "generic",
            "delay",
            ch,
            thirds(1.0),
            VISION,
            draw="vision",
        )
        for ch in (10, 11, 12, 19)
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
        "level 3 carries it whole, Taylor's frozen field as wake_surf flies it",
        signed=False,
    ),
    pitch_play(),
)


def hidden_env():
    return CarriedWakeRangeBearing()
