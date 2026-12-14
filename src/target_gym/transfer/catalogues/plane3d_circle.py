"""plane3d_circle's hidden-plant catalogue: the 3D airliner's errors, the
racetrack's entries on this task's channels (``catalogues._plane3d``; owner,
2026-12-05 and 2026-12-06; pilot, 2026-12-07). Time in seconds.

plane3d_circle orbits at a level on the GNSS position; it reads no airspeed and
scores none, so the airspeed system's errors are left out.

The altimeter's error, and where read the airspeed system's, are fields of
the hidden plant (``transfer.hidden.plane3d_circle``): the limits read them
as the crew and ATC do (owner, 2026-12-06, "Bands on indicated values").
One magnitude carries no source, the pitch demand's dead band
(``plane3d_racetrack.UNSOURCED``).
"""

from target_gym.transfer.catalogues._plane3d import READS, entries

ENTRIES = entries(READS["plane3d_circle"])


def hidden_env():
    from target_gym.transfer.hidden.plane3d_circle import IndicatedCircle

    return IndicatedCircle()
