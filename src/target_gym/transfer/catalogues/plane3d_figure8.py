"""plane3d_figure8's hidden-plant catalogue: the 3D airliner's errors, the
racetrack's entries on this task's channels (``catalogues._plane3d``; owner,
2026-12-05 and 2026-12-06; pilot, 2026-12-07). Time in seconds.

plane3d_figure8 follows a curve that climbs and descends, read as the offset
from the GNSS position and the altimeter to its nearest point; it reads no
airspeed and scores none, so the airspeed system's errors are left out.

The altimeter's error, and where read the airspeed system's, are fields of
the hidden plant (``transfer.hidden.plane3d_figure8``): the limits read them
as the crew and ATC do (owner, 2026-12-06, "Bands on indicated values").
One magnitude carries no source, the pitch demand's dead band
(``plane3d_racetrack.UNSOURCED``).

The figure-8 reads its height three times: the height itself, the vertical
part of its offset to the curve and its distance to the curve. A static
port's lag delays every reading taken from the altimeter, so the static port's
delay reaches all three with one draw (pilot, 2026-12-08).
"""

import dataclasses

from target_gym.transfer.catalogues._plane3d import READS, entries

#: The figure-8's other readings taken from the altimeter, by channel: the
#: vertical part of its offset to the curve and its distance to the curve.
HEIGHT_READINGS = {"static_port_delay_dz": 14, "static_port_delay_distance": 19}


def _lagged_together(base: tuple) -> tuple:
    """``base`` with the static port's delay on every height reading, each
    drawing as the height's own delay does."""
    lag = next(e for e in base if e.name == "static_port_delay")
    more = (
        dataclasses.replace(lag, name=name, target=channel, draw=lag.name)
        for name, channel in HEIGHT_READINGS.items()
    )
    return base + tuple(more)


ENTRIES = _lagged_together(entries(READS["plane3d_figure8"]))


def hidden_env():
    from target_gym.transfer.hidden.plane3d_figure8 import IndicatedFigure8

    return IndicatedFigure8()
