"""overhead_crane's hidden-plant catalogue. Time in seconds, the task's
``delta_t`` unit (a step is 50 ms).

Left out, with the reason:
- the position laser's bias: the Banner LT3's datasheet gives its
  repeatability only as a chart against distance, with no accuracy figure to
  cite;
- the drive's reversal switch (S08's 0.038 m/s): its effect grows as its
  threshold shrinks, so it has no magnitude that is 0 at the design model and
  grows by level;
- the camera's angle noise, the drive's speed reading and the hoist encoder:
  their design figures are ours (owner, 2026-12-08), with no source to grade;
- a spread of the drive's speed loop or the swing's damping: S08 identifies
  one crane, one figure each;
- rope stretch, which matters while hoisting, and no scenario hoists.
"""

from target_gym.transfer.catalogues import RANGE, thirds
from target_gym.transfer.hidden.overhead_crane import RiggedCrane
from target_gym.transfer.perturbations import Entry

#: Observation 3: the camera's rope angle (rad).
CAMERA = 3

#: US 8,235,229 B2 (Google Patents: https://patents.google.com/patent/
#: US8235229B2/en), the example crane: "approximately 3.8 m" of cable,
#: "approximately 2.3 m" of rigging, a hook of "approximately 50 kg" lifting
#: 4.5 and 13.6 kg.
_P229 = (
    "US 8,235,229 B2, 'Methods and systems for double-pendulum crane control', "
    "example crane: rigging about 2.3 m on a 3.8 m cable, a 50 kg hook lifting "
    "4.5 and 13.6 kg (https://patents.google.com/patent/US8235229B2/en)"
)

ENTRIES = (
    Entry(
        "sway_loop_delay",
        "generic",
        "delay",
        CAMERA,
        thirds(0.2),
        "the sway control's delay between set point and measured value, from "
        "the PLC's, drives' and sensors' processing and communication, 'between "
        "50 ms and 200 ms for the SC integrated variant' (Siemens SIMOCRANE "
        "CeSAR standalone STS/GSU "
        "operating instructions 12/2014, 'Setting the time constant': https://"
        "cache.industry.siemens.com/dl/files/030/108600030/att_825709/v1/"
        "CeSAR_standalone__STS_GSU__2014-12_en_en-US.pdf); level 3 is its top, "
        "taken as the camera's angle reported late",
    ),
    Entry(
        "rigging",
        "deviation",
        "shift",
        "rigging",
        thirds(2.3),
        "PHYSICS.md D1 and REALITY.md [P229]: the payload's slings below the "
        "hook, a double pendulum; level 3 the patent's 2.3 m. " + _P229,
        splits=("test",),
        signed=False,
    ),
    Entry(
        "payload_ratio",
        "deviation",
        "range",
        "mass_ratio",
        RANGE,
        "PHYSICS.md D1: the payload's mass over the hook's, 0.09 to 0.27 on the "
        "patent's test crane (the second mode weighs more as it falls). " + _P229,
        splits=("test",),
        bounds=(0.27, 0.09),
    ),
)


def hidden_env():
    return RiggedCrane()
