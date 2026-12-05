"""The kiln expert's margin under the day's free-lime limit, by the owner's zone
rule (2026-11-23, "Lowest with no exit"; v1 pick of 2026-12-05).

The score charges the clinker made over the limit (``off_spec``), so the
expert's setpoint is placed as the ladder places a zone priced as a violation
(``experts.ladder.first_without_exit``): on ``zone_grid`` from the cheap edge, the
first margin at which the expert makes off-spec clinker, or trips, on none of the
placement seeds in the scored window. The zone is 0 to 1.0 % of free lime under
the limit: Pretoria Portland Cement rejects clinker above about 2 % and calls
1.0 to 1.5 % ideal (US 6,790,034), so its ideal floor sits 1.0 % under its limit.
A margin of 0 is the cheap edge (least coal).

    python scripts/cement_kiln_margin.py [--write]

``--write`` stores the margin as ``lime_margin`` in the kiln's entry of
``data/pid_gains.json``. Prints the scan either way.
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np

#: The margin's zone under the limit, a free-lime fraction (module docstring).
ZONE = (0.0, 0.010)
#: The ladder's placement seeds (``reference_ladder.PLACEMENT_SEEDS``), apart
#: from the scoring seeds 200 to 209.
SEEDS = tuple(range(110, 120))


def expert_at(margin: float):
    """The shipped expert with ``lime_margin`` set to ``margin``."""
    from target_gym.api import Expert
    from target_gym.cement_kiln.experts import (
        cement_kiln_fuzzy_step,
        make_cement_kiln_pid_controller,
    )
    from target_gym.experts.pid import Controller

    c = make_cement_kiln_pid_controller()
    params = dataclasses.replace(c.params, lime_margin=float(margin))
    return Expert(Controller(params, c.init_state, cement_kiln_fuzzy_step))


def exits_at(margin: float, start: int | None = None) -> list[int]:
    """The placement seeds on which the expert at ``margin`` makes off-spec
    clinker or trips in the scored window, or from step ``start`` on."""
    from target_gym import evaluation, scorecard
    from target_gym.registry import REGISTRY

    spec = REGISTRY["cement_kiln"]
    params = spec.make_test_params()
    out = scorecard.rollouts(spec, params, expert_at(margin), list(SEEDS), terms=True)
    window = evaluation.scored_window(spec, out["reward"].shape[1])
    window = window if start is None else slice(start, window.stop)
    off = np.asarray(out["term:off_spec"])[:, window] > 0.0
    trips = np.asarray(out["tripped"])[:, window]
    left = [s for s, o, t in zip(SEEDS, off.any(axis=1), trips.any(axis=1)) if o or t]
    print(f"margin {margin:.4%}: off-spec or trip on {left}", flush=True)
    return left


def main() -> None:
    from target_gym.experts.ladder import first_without_exit, zone_grid
    from target_gym.provenance import GAINS_PATH

    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--start", type=int, help="count exits from this step (a probe)")
    a = ap.parse_args()
    grid = zone_grid(*ZONE, "low")
    margin, scan, unheld = first_without_exit(grid, lambda m: exits_at(m, a.start))
    print(json.dumps({"margin": margin, "unheld": list(unheld),
                      "scan": {f"{k:.6g}": list(v) for k, v in scan.items()}}))  # fmt: skip
    if a.write:
        gains = json.loads(GAINS_PATH.read_text())
        gains["cement_kiln"]["lime_margin"] = margin
        GAINS_PATH.write_text(json.dumps(gains, indent=2) + "\n")
        print(f"wrote lime_margin = {margin} to {GAINS_PATH}")


if __name__ == "__main__":
    main()
