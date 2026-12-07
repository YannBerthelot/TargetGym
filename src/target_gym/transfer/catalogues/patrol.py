"""patrol's hidden-plant catalogue. Time in seconds, the task's ``delta_t``.

The wingman's instruments and controls are the family's block (``_wingman``),
the lead's state over ADS-B. Test plants also see the lead through a camera,
patrol_range_bearing's sensor (owner, 2026-12-05: that task is patrol's camera
class): a range and a boresight error on the relative position, all ours.

Left out, with the reason: the lead's own instruments (the lead is scripted and
reaches the wingman only over the datalink); the slot, the heading tolerance
and the route (the job's definition, which the score fixes); a camera's image
age (the datalink's delay already ages those channels, and a channel takes one
delay).
"""

from target_gym.transfer.catalogues import thirds
from target_gym.transfer.catalogues._wingman import DEG, pitch_play, wingman
from target_gym.transfer.hidden.patrol import CarriedWakePatrol
from target_gym.transfer.perturbations import Entry

CAMERA = (
    "ours: the lead seen by a camera, patrol_range_bearing's sensor (owner, 2026-12-05)"
)
#: The slot's range at its far end, about 60 m (34 to 70 m back, 17 to 45 m out).
SLOT_RANGE = 60.0

ENTRIES = (
    *wingman(),
    Entry(
        "camera_range_bias",
        "generic",
        "bias",
        10,
        thirds(0.02 * SLOT_RANGE),
        f"{CAMERA}: 2 % of a 60 m range at level 3, a size or stereo range",
        splits=("test",),
    ),
    Entry(
        "camera_boresight_right",
        "generic",
        "bias",
        11,
        thirds(0.5 * DEG * SLOT_RANGE),
        f"{CAMERA}: a boresight half a degree off at 60 m at level 3",
        splits=("test",),
    ),
    Entry(
        "camera_boresight_up",
        "generic",
        "bias",
        12,
        thirds(0.5 * DEG * SLOT_RANGE),
        f"{CAMERA}: a boresight half a degree off at 60 m at level 3",
        splits=("test",),
    ),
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
    return CarriedWakePatrol()
