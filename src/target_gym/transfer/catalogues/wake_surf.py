"""wake_surf's hidden-plant catalogue. Time in seconds, the task's ``delta_t``.

The follower's instruments and controls are the patrol family's wingman block
(``_wingman``), the lead's state over ADS-B. Beyond it, the one channel the
expert finds the wake by, the aileron's reading, and the wind estimate's spread.

Left out, with the reason: the lead's own instruments (the lead is scripted and
reads nothing a policy sees beyond its state over the datalink); the wake's
strength, decay and core (no measured spread for an A320 pair found; NASA's
flights give charts, not a family's range); the cabin vibration (not modelled,
PHYSICS.md); the along-track tolerance, the RVSM band and the 30 m reported
band (the job's definition, which the score fixes).
"""

from target_gym.transfer.catalogues import RANGE, graded, thirds
from target_gym.transfer.catalogues._wingman import DEG, pitch_play, wingman
from target_gym.transfer.hidden.wake_surf import DriftingEstimate
from target_gym.transfer.perturbations import Entry

ENTRIES = (
    *wingman(),
    Entry(
        "aileron_reading_bias",
        "generic",
        "bias",
        23,
        thirds(2.0 * DEG),
        "14 CFR 121 Appendix M: aileron position recorded to +-2 deg, the only "
        "public accuracy found for the reading (a ceiling: the recorder chain's)",
    ),
    Entry(
        "wind_estimate_spread",
        "spread",
        "range",
        "wind_estimate_sigma",
        RANGE,
        "an aircraft's own wind is good to 0.5 m/s at best and 2 to 3 m/s "
        "typically, as a vector [REALITY.md M1, WMO-No. 8, 2018]: 0.5 to 2 m/s an "
        "axis about the design's 1",
        bounds=(0.5, 2.0),
    ),
    Entry(
        "wind_estimate_drift",
        "deviation",
        "shift",
        "wind_estimate_drift",
        thirds(2.0),
        "PHYSICS.md, known deviations: the error is held, where the sources show "
        "it moving with no rate given [N4 III.D]; "
        "unsourced, accepted by the owner (2026-12-08): at level 3 it gains the "
        "design's own 1 m/s over the 30-minute window, 2 m/s an hour, either way",
        signed=True,
    ),
    pitch_play(),
)


ENTRIES = graded(
    ENTRIES,
    ours=(
        "relative_heading_bias",
        "pitch_attitude_bias",
        "bank_attitude_bias",
        "throttle_lag",
        "bank_demand_lag",
        "wind_estimate_drift",
        "pitch_demand_dead_band",
    ),
)


def hidden_env():
    return DriftingEstimate()
