"""battery's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (1 s steps). Written before any controller ran on these plants (charter
D1); each source was fetched twice (2026-12-07).

The documented deviation is capacity fade, which the design leaves out
(PHYSICS.md, section 8; ``hidden.battery``).

Left out, with the reason: the BMS's state-of-charge error (the design already
draws it, ``soc_error_std``, from the field's ±15 %, and its scenarios widen it);
the frequency meter (NESO allows a 1 mHz margin of error, 0.005 of the
signal's span, and the plant's response reads the true signal); the cells'
voltage reading (no figure checked).
"""

from target_gym.transfer.catalogues import RANGE
from target_gym.transfer.perturbations import Entry

#: MW, the Dynamic Regulation quantity (PHYSICS.md, section 5).
_CONTRACTED = 1.376

ENTRIES = (
    Entry(
        "power_meter_bias", "generic", "bias", 3,
        (0.0, 0.002 * _CONTRACTED, 0.005 * _CONTRACTED, 0.010 * _CONTRACTED),
        "IEC 62053-22:2003, Table 4: class 0.2S ±0.2 %, class 0.5S ±0.5 % and "
        "±1.0 % under 5 % of rated current, of the 1.376 MW contracted power",
    ),
    Entry(
        "cell_temperature_bias", "generic", "bias", 2, (0.0, 0.5, 0.75, 1.0),
        "Vishay NTCLE317E4103SBA (document 29216, p. 1, https://www.vishay.com/"
        "docs/29216/ntcle317e4103sba.pdf): ±0.5 C from 25 to 85 C at level 1, "
        "±1.0 C over its range at level 3, level 2 between",
        splits=("test",),
    ),
    Entry(
        "capacity_fade", "deviation", "range", "capacity_fade", RANGE,
        "the documented deviation: fielded units lose 2 to 3 points of capacity a "
        "year (Figgener et al., Nature Energy 9 (2024) 1438), a 50 MW-class "
        "system's median bank 4.4 in two years (Mun, Noh and Lee, Energies 18 "
        "(2025) 5640): 25 points over a long service. A unit holding this "
        "1.38 MWh contract both ways needs 71 % of nameplate; one faded further, "
        "toward the 65 % end of life of a Tier-1 contract (Jehle, pv magazine "
        "USA, 13 Nov 2026), would re-declare a smaller contract, another job",
        bounds=(0.0, 25.0),
    ),
)  # fmt: skip


def hidden_env():
    """The unit with its capacity faded (``hidden.battery``)."""
    from target_gym.transfer.hidden.battery import FadedBattery

    return FadedBattery()
