"""four_tank's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (1 s steps). Written before any controller ran on these plants (charter
D1); each source was fetched twice (2026-12-07). The levels read through the
design's stand-in instrument, a guided wave radar (PHYSICS.md, Readings).

The documented deviation is D2, the pumps' gains moving with the operating
point (``hidden.four_tank``). The test plants also carry the outlets' spread,
which the dev plants never show.

Left out, with the reason: a pump's dead zone at low voltage and the pumps'
lags (no figure found); the levels' delay (the rig's sensor type and lag are
not found, PHYSICS.md D3); air in the tubes (D4, no figure).
"""

from target_gym.pc_gym.four_tank.env import FourTankParams
from target_gym.transfer.catalogues import RANGE, acting_on, thirds
from target_gym.transfer.perturbations import Entry

_RADAR = (
    "Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www."
    "emerson.com/documents/automation/73580.pdf)"
)
_REPLICA = (
    "a replica rig identified against its nominal values (Andersen et al., "
    "arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798)"
)
_P = FourTankParams()

ENTRIES = tuple(
    Entry(
        f"h{i + 1}_level_bias", "generic", "bias", i, thirds(0.003),
        f"the levels' radar: '± 0.12 in. (3 mm)' reference accuracy ({_RADAR})",
    )
    for i in range(4)
) + (
    Entry(
        "gamma1_setting", "spread", "shift", "gamma1", thirds(0.09),
        f"a hand-set split valve: 0.26 identified against 0.35 set on {_REPLICA}",
    ),
    Entry(
        "gamma2_setting", "spread", "shift", "gamma2", thirds(0.09),
        "a hand-set split valve, as gamma1 (the replica's second valve came within "
        "0.003); at level 3 gamma1 + gamma2 stays under 1, so the zero stays "
        "non-minimum phase",
    ),
) + tuple(
    Entry(
        f"a{i}_outlet", "spread", "range", f"a{i}", RANGE,
        f"the outlet areas of {_REPLICA}: 1.006 to 1.548 cm2 against 1.131, "
        "-11 % to +37 %",
        bounds=(0.889 * getattr(_P, f"a{i}"), 1.369 * getattr(_P, f"a{i}")),
        splits=("test",),
    )
    for i in range(1, 5)
) + (
    Entry(
        "pump_gains", "deviation", "range", "pump_gain_shift", RANGE,
        "D2: the rig's pump gains, 3.14 and 3.29 cm3/(V s) at P+ and 3.33 and "
        "3.35 at P- (Johansson 2000, Table 2, as reproduced in arXiv 2304.04763, "
        "https://arxiv.org/pdf/2304.04763); a plant's sit anywhere between",
        bounds=(0.0, 1.0),
    ),
)  # fmt: skip


ENTRIES = acting_on(ENTRIES, actuator=("pump_gains",))


def hidden_env():
    """The rig with its pump gains moved (``hidden.four_tank``)."""
    from target_gym.transfer.hidden.four_tank import PumpGainFourTank

    return PumpGainFourTank()
