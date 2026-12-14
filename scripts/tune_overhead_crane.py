"""The overhead crane expert's gains, from its recipe as fixed steps.

    uv run python scripts/tune_overhead_crane.py

No gain is searched: each follows from the crane's parameters by one rule
(overhead_crane/experts.py, PHYSICS.md section 4), and this script prints each
with its rule and checks the one read off a figure:

- the planned speed, 90 % of the top speed (ours);
- the planned acceleration, 75 % of the drive's ramp (Siemens SIMOCRANE CeSAR,
  P6);
- the position gain, a quarter of the drive's speed-loop frequency (ours, the
  cascade rule);
- the swing damping ratio, 0.25: a swing left to it falls to about 5 % in two
  periods, as Sorensen et al. (IFAC 2008, Fig. 13) show the Logan crane's
  camera loop doing. Checked here on the damped mode, exp(-2 zeta w_n T_d).
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from target_gym.overhead_crane.experts import (  # noqa: E402
    SWING_ZETA,
    make_overhead_crane_expert,
)


def main() -> None:
    p = make_overhead_crane_expert().params
    zeta = SWING_ZETA
    left = math.exp(-zeta * 2.0 * 2.0 * math.pi / math.sqrt(1.0 - zeta**2))
    print(f"v_plan {p.v_plan:.4g} m/s: 90 % of the top speed (ours)")
    print(f"a_plan {p.a_plan:.4g} m/s^2: 75 % of the drive's ramp (Siemens P6)")
    print(f"Kp {p.Kp:.4g} 1/s: a quarter of the speed loop's frequency (ours)")
    print(f"swing damping {zeta}: {left:.1%} of a swing left after two periods")


if __name__ == "__main__":
    main()
