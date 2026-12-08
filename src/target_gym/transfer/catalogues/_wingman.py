"""The patrol family's generic errors: one wingman's instruments and controls.

wake_surf, patrol, patrol_range_bearing and formation observe each follower
through the patrol's 26-value block (patrol/env.py, ``get_obs_full``) and fly it
with throttle, pitch demand and bank demand. Their catalogues take this block at
the follower's offset. Figures shared with the 3D airliner tasks (altimeter,
attitude, throttle) use the racetrack catalogue's values, so the aircraft agree.
Time in seconds, the tasks' ``delta_t``. At a 1 s step a delay is 0 or 1 step:
the datalink's level 1 (0.37 s) rounds to none.
"""

from target_gym.transfer.catalogues import thirds
from target_gym.transfer.perturbations import Entry

FT, DEG = 0.3048, 3.141592653589793 / 180.0

ASE = "ICAO Doc 9574, 4.2, and FAA AC 91-85B: an RVSM group's mean altimetry system error at most 80 ft"
AHRS = "unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue)"
RGPS = (
    "NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative "
    "position carried up to 3 ft of GPS error"
)
LINK = (
    "14 CFR 91.227(e): position no later than 2.0 s after measurement, at most "
    "0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages "
    "[patrol/REALITY.md N1 III.B]: 1.1 s at level 3"
)
THROTTLE = "unsourced, accepted by the owner (2026-12-08): the engine answering up to 2 s slower than the design engine (as the racetrack catalogue)"
BANK = "unsourced, accepted by the owner (2026-12-08): the autopilot's bank channel answering up to 1 s slower (servo, age)"
PITCH_PLAY = (
    "unsourced, accepted by the owner (2026-12-08): 1 % of the pitch demand's span of play between the command and the "
    "elevator's servo loop (as the racetrack catalogue)"
)
#: The channels that carry the lead: relative position and velocity, relative
#: heading and the lead's speed.
LEAD_CHANNELS = (10, 11, 12, 13, 14, 15, 19, 20)


def wingman(base: int = 0, act: int = 0, tag: str = "") -> tuple:
    """One follower's block at observation ``base`` and action ``act``."""
    out = [
        Entry(
            f"{tag}rel_gps_bias_back",
            "generic",
            "bias",
            base + 10,
            thirds(3 * FT),
            RGPS,
        ),
        Entry(
            f"{tag}rel_gps_bias_right",
            "generic",
            "bias",
            base + 11,
            thirds(3 * FT),
            RGPS,
        ),
        Entry(
            f"{tag}rel_gps_bias_up", "generic", "bias", base + 12, thirds(3 * FT), RGPS
        ),
        Entry(
            f"{tag}relative_heading_bias",
            "generic",
            "bias",
            base + 19,
            thirds(0.5 * DEG),
            AHRS,
        ),
        Entry(
            f"{tag}pitch_attitude_bias",
            "generic",
            "bias",
            base + 4,
            thirds(0.5 * DEG),
            AHRS,
        ),
        Entry(
            f"{tag}bank_attitude_bias",
            "generic",
            "bias",
            base + 6,
            thirds(0.5 * DEG),
            AHRS,
        ),
        Entry(
            f"{tag}altimeter_bias", "generic", "bias", base + 2, thirds(80 * FT), ASE
        ),
        Entry(f"{tag}throttle_lag", "generic", "lag", act + 0, thirds(2.0), THROTTLE),
        Entry(f"{tag}bank_demand_lag", "generic", "lag", act + 2, thirds(1.0), BANK),
    ]
    # One datalink: every channel carrying the lead ages together (one draw).
    out += [
        Entry(
            f"{tag}datalink_delay_{ch}",
            "generic",
            "delay",
            base + ch,
            thirds(1.1),
            LINK,
            draw=f"{tag}datalink",
        )
        for ch in LEAD_CHANNELS
    ]
    return tuple(out)


def pitch_play(act: int = 1, tag: str = "") -> Entry:
    """The test-only class: play in a pitch demand."""
    return Entry(
        f"{tag}pitch_demand_dead_band",
        "generic",
        "dead_band",
        act,
        thirds(0.01),
        PITCH_PLAY,
        splits=("test",),
    )
