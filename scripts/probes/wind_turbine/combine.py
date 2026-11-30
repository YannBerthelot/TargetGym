"""Probe only: tg.score's headline from the per-episode files of two lines.

    python combine.py OUT POLICY_LINE [REFERENCE_LINE=expert] [--seeds a-b]

Reads OUT/<line>/<line>_<scenario>_<seed>.json, pairs the lines seed for seed
on the seeds both have, and runs ``scoring.headline`` as ``scorecard.score``
does (weights by hours a year, the task's tie tolerance). Prints the headline,
each scenario's saving and the cost by term.
"""

import glob
import json
import pathlib
import sys

import numpy as np

from target_gym import charter, scenarios
from target_gym.registry import REGISTRY
from target_gym.scoring import headline

out, line = pathlib.Path(sys.argv[1]), sys.argv[2]
ref_line = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "expert"
spec = REGISTRY["wind_turbine"]
weights = scenarios.weights(spec)


def load(l, s):
    rows = {}
    for f in glob.glob(str(out / l / f"{l}_{s}_*.json")):
        r = json.loads(pathlib.Path(f).read_text())
        rows[r["seed"]] = r
    return rows


costs, terms = {}, {}
for s in weights:
    pol, ref = load(line, s), load(ref_line, s)
    seeds = sorted(set(pol) & set(ref))
    if not seeds:
        raise SystemExit(f"{s}: no paired seeds")
    costs[s] = {
        "policy": [pol[k]["cost"] for k in seeds],
        "reference": [ref[k]["cost"] for k in seeds],
        "policy_trips": [pol[k]["trips"] for k in seeds],
        "reference_trips": [ref[k]["trips"] for k in seeds],
    }
    terms[s] = {
        who: {t: float(np.mean([rows[k]["terms"][t] for k in seeds]))
              for t in ("lost", "pitch", "tower", "failure")}
        for who, rows in (("policy", pol), ("reference", ref))
    }
    terms[s]["seeds"] = seeds
head = headline(costs, weights, charter.tie_tolerance("wind_turbine"))
print(json.dumps({k: v for k, v in head.items() if k != "per_scenario"}, default=float, indent=1))
total = sum(weights.values())
for s, w in weights.items():
    c = costs[s]
    print(
        f"{s:14s} w={w:.3f} n={len(c['policy'])} J_ref={np.mean(c['reference']):.3e} "
        f"J_pol={np.mean(c['policy']):.3e} saving={head['per_scenario'][s]} "
        f"trips {sum(c['reference_trips'])}/{sum(c['policy_trips'])}"
    )
    print("   ref", {k: f"{v:.2e}" for k, v in terms[s]["reference"].items()})
    print("   pol", {k: f"{v:.2e}" for k, v in terms[s]["policy"].items()})
for who in ("reference", "policy"):
    agg = {t: sum(weights[s] / total * terms[s][who][t] for s in weights) for t in ("lost", "pitch", "tower", "failure")}
    print("weighted", who, {k: f"{v:.3e}" for k, v in agg.items()}, f"J={sum(agg.values()):.4e}")
