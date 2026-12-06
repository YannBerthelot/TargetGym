"""Why a fuel cut at the window's end pays (gate's end probe, 2026-12-06): for
the frozen expert and the expert with its fuel at the minimum over the last 2 to
10 steps, on the scoring seeds, each in-window term (EUR), the stored heat's
value before and after the window, and the edge charge as the score takes it.

    python kiln_end.py OUT

Run from a checkout with PYTHONPATH=src:scripts.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))

CUTS = (0, 2, 4, 6, 10)


def main(out: pathlib.Path) -> None:
    from kiln_gate import SCORING, TASK, _CutAtEnd

    import target_gym as tg
    from target_gym import evaluation, scorecard
    from target_gym.registry import get

    spec, ref = get(TASK), tg.make_reference(TASK)
    params = ref.params("normal")
    rows = {}
    for steps in CUTS:
        policy = ref if steps == 0 else _CutAtEnd(ref, steps)
        r = scorecard.rollouts(spec, params, policy, SCORING, terms=True)
        w = evaluation.scored_window(spec, r["reward"].shape[1])
        store = np.asarray(r["stored_value"], float)
        row = {k: np.asarray(r[f"term:{k}"], float)[:, w].sum(axis=1).tolist()
               for k in ("fuel", "carbon", "off_spec")}  # fmt: skip
        row["store_before"] = store[:, w.start - 1].tolist()
        row["store_end"] = store[:, w.stop - 1].tolist()
        row["edge"] = np.maximum(
            store[:, w.start - 1] - store[:, w.stop - 1], 0.0
        ).tolist()
        row["cost"] = scorecard.episode_costs(spec, r).tolist()
        row["steps"] = w.stop - w.start
        rows[steps] = row
        print(
            steps,
            json.dumps({k: np.round(v, 2).tolist() for k, v in row.items()}),
            flush=True,
        )
    (out / "end_terms.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    where = pathlib.Path(sys.argv[1])
    where.mkdir(parents=True, exist_ok=True)
    main(where)
