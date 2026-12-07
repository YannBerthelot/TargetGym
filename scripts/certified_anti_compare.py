"""RQMC against RQMC with antithetic step pairs, per scenario, at equal work:
the evidence for ``certified.AUTO``.

    python scripts/certified_anti_compare.py distillation --episodes 256 --out DIR

Writes ``DIR/<task>__anti.json``: per scenario each method's value and error,
and ``factor <method>``, how many times fewer rollouts it needs for RQMC's
error (a pair is two rollouts, so pairs run half as many episodes). hvac also
runs its KL-ordered weather (``+kl``), alone and with pairs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("task")
    a.add_argument("--episodes", type=int, default=256)
    a.add_argument("--seeds", type=int, default=2)
    a.add_argument("--out", default=".")
    a = a.parse_args()

    import numpy as np

    import target_gym as tg
    from target_gym import certified

    ref, out = tg.make_reference(a.task), {"task": a.task, "scenarios": {}}
    runs = {}
    from target_gym.certified import SLOW_NOISE

    methods = [("rqmc", a.episodes), ("rqmc+anti", a.episodes // 2)]
    if a.task in SLOW_NOISE:
        methods += [("rqmc+kl", a.episodes), ("rqmc+kl+anti", a.episodes // 2)]
    for method, n in methods:
        t0 = time.perf_counter()
        ev = certified.Evaluator(a.task, ref, None, episodes=n, method=method)
        built = time.perf_counter() - t0
        t0 = time.perf_counter()
        runs[method] = [ev(None, seed=s)["scenarios"] for s in range(a.seeds)]
        runs[method + ":seconds"] = (built, (time.perf_counter() - t0) / a.seeds)
    for s in runs["rqmc"][0]:
        row = {}
        for method, _ in methods:
            vs = [r[s] for r in runs[method]]
            row[method] = {
                "mean": float(np.mean([v.mean for v in vs])),
                "se": float(np.sqrt(np.mean([v.se**2 for v in vs]))),
                "build_s": runs[method + ":seconds"][0],
                "call_s": runs[method + ":seconds"][1],
            }
        for method, _ in methods[1:]:
            row[f"factor {method}"] = (
                row["rqmc"]["se"] / max(row[method]["se"], 1e-300)
            ) ** 2
        out["scenarios"][s] = row
        factors = {k: round(v, 2) for k, v in row.items() if k.startswith("factor")}
        print(a.task, s, factors, flush=True)
    path = pathlib.Path(a.out) / f"{a.task}__anti.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
