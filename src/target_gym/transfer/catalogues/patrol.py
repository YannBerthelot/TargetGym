"""patrol's hidden-plant catalogue. Time in seconds, the task's ``delta_t``.

The wingman's instruments and controls are the family's block (``_wingman``),
the lead's state over ADS-B. The test-only class is play in the pitch demand.

Left out, with the reason: the lead's own instruments (the lead is scripted and
reaches the wingman only over the datalink); the slot, the heading tolerance
and the route (the job's definition, which the score fixes).
"""

from target_gym.transfer.catalogues import graded
from target_gym.transfer.catalogues._wingman import pitch_play, wingman
from target_gym.transfer.hidden.patrol import CarriedWakePatrol
from target_gym.transfer.perturbations import Entry

ENTRIES = (
    *wingman(),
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
        "relative_heading_bias",
        "pitch_attitude_bias",
        "bank_attitude_bias",
        "throttle_lag",
        "bank_demand_lag",
        "wake_carried",
        "pitch_demand_dead_band",
    ),
)


def hidden_env():
    return CarriedWakePatrol()
