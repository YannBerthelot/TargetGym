"""wind_turbine's hidden-plant catalogue. Time in seconds, the task's
``delta_t`` unit (a step is 0.25 s).

Left out, with the reason: the pitch, speed, torque and power readings' errors
(encoders; a power transducer class was not found); pitch misalignment (the
field study measures blades against each other, an imbalance a one-wind rotor
cannot show, PHYSICS.md D2 and D4); a pitch rate under 8 deg/s (not found);
sensor delays (not found, D9); blade erosion (it would lower the available
power the score charges against, which the score fixes); ours.json's ranges
(energy price, design pitch travel and restart time are prices, ``v_ref``
never binds).
"""

from target_gym.energy.wind_turbine.env import WindTurbineParams
from target_gym.transfer.catalogues import RANGE, acting_on, graded
from target_gym.transfer.hidden.wind_turbine import NacelleTFWindTurbine
from target_gym.transfer.perturbations import Entry

_TOWER = WindTurbineParams().tower_frequency_hz
#: 25 and 75 mg, the ADXL355's typical and largest zero-g offsets.
_MG = 9.80665e-3

ENTRIES = (
    Entry(
        "accelerometer_offset",
        "generic",
        "bias",
        5,
        (0.0, 25 * _MG, 50 * _MG, 75 * _MG),
        "zero-g offset ±25 mg typical, ±75 mg at most, level 2 between "
        "(Analog Devices ADXL355 rev. A, Table 2, p. 4: https://www.zeuthen.desy"
        ".de/~sulanke/Projects/ICECUBE/mDOM/mainboard/datasheets/sensor_inclino_"
        "accelero_adxl354_355.pdf)",
    ),
    Entry(
        "pitch_actuator_lag",
        "generic",
        "lag",
        0,
        (0.0, 2 * 0.6 / 11.11, 2 * 0.6 / 5.83, 2 * 0.707 / 1.5708),
        "a second-order actuator's lag 2 zeta / omega_n: a 4.8 MW benchmark's "
        "11.11 rad/s, its hydraulic fault's 5.83 (zeta 0.6; Mousavi, arXiv "
        "2308.12550, Tables 4.2, 4.6), ROSCO's IEA 15 MW 1.5708 rad/s, zeta 0.707 "
        "(Examples/Tune_Cases/IEA15MW.yaml: https://raw.githubusercontent.com/"
        "NREL/ROSCO/main/Examples/Tune_Cases/IEA15MW.yaml); S1 models none. "
        "Level 3 is extrapolated: the IEA 15 MW's actuator on the NREL 5 MW, for "
        "want of a 5 MW figure",
        splits=("test",),
    ),
    Entry(
        "tower_frequency",
        "spread",
        "range",
        "tower_frequency_hz",
        RANGE,
        "measured first tower frequencies above design: design 85 to 97 % of "
        "measured on 47 turbines (Nernheim et al., ISFOG 2025, p. 3: https://www."
        "issmge.org/uploads/publications/132/133/ISFOG2025-403.pdf), 7 to 14 % "
        "above on 102 (Hucker et al., SECED 2019, p. 3: https://www.seced.org.uk"
        "/images/newsletters/22.2.pdf); offshore monopiles, taken for the family",
        bounds=(_TOWER / 0.97, _TOWER / 0.85),
    ),
    Entry(
        "tower_damping",
        "spread",
        "range",
        "tower_damping_ratio",
        RANGE,
        "fore-aft damping with the rotor idling, 1.2 to 2.0 % (Kjeld et al., "
        "DanTysk, PDF p. 19: https://engrxiv.org/preprint/download/2527/4817/"
        "3719); S1's 1 % is the structure's alone",
        bounds=(0.012, 0.020),
    ),
    Entry(
        "air_density",
        "spread",
        "range",
        "rho",
        RANGE,
        "hourly air density at a North Sea site, 1.15 to 1.33 kg/m3 (Ulazia et "
        "al., Energies 12:2635, 2019, section 3.2, Table 1: https://www.mdpi.com"
        "/1996-1073/12/13/2635/htm)",
        bounds=(1.15, 1.33),
    ),
    Entry(
        "nacelle_transfer_error",
        "deviation",
        "shift",
        "nacelle_tf_error",
        (0.0, 0.2 / 20.0, 0.5 / 21.0, 0.8 / 22.0),
        "PHYSICS.md Readings and REALITY.md [S6]: the transfer function's residual "
        "is within 0.2 m/s with a 5th-order fit, up to 0.8 m/s above 22 m/s with "
        "a 2nd-order one, level 2 between (St. Martin et al., pp. 10-11: https://"
        "wes.copernicus.org/preprints/wes-2016-45/wes-2016-45-manuscript-version3"
        ".pdf)",
    ),
)


ENTRIES = graded(ENTRIES, extrapolated=("pitch_actuator_lag",))


ENTRIES = acting_on(ENTRIES, instrument=("nacelle_transfer_error",))


def hidden_env():
    return NacelleTFWindTurbine()
