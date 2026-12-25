"""plane_energy's hidden-plant catalogue (lens program, 2026-12-07): plane's
(``transfer.catalogues.plane``), since it flies the same airframe with the same
instruments and actuators, here on its level and speed clearances between
FL110 and FL240.

The one figure that moves is the airspeed bias, 3 % of the true airspeed
[14 CFR 25.1323(c)]: of 194 m/s, the mean of 64 of plane_energy's resets (175
to 211 m/s), where plane's is of its 231 m/s cruise. The rest carry over as
plane's catalogue gives them, with its sources, its two unsourced magnitudes
(accepted by the owner, 2026-12-07) and what it leaves out and why. Its bands
read the instruments as plane's do (``transfer.hidden.plane``).
"""

from target_gym.transfer.catalogues.plane import UNSOURCED, entries

#: plane_energy's mean true airspeed at reset, m/s.
TAS = 194.0

ENTRIES = entries(TAS, flight="plane_energy's flights")

__all__ = ["ENTRIES", "TAS", "UNSOURCED", "hidden_env"]


def hidden_env():
    """plane_energy with its bands on the instruments (``transfer.hidden.plane``)."""
    from target_gym.transfer.hidden.plane import IndicatedBandsPlaneEnergy

    return IndicatedBandsPlaneEnergy()
