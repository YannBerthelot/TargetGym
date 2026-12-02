"""MC against RQMC for ``target_gym.certified`` on one scored task's reference,
per scenario, at equal episodes: the evidence for ``certified.AUTO``.

    python scripts/certified_compare.py cstr --episodes 1024 --out DIR

Writes ``DIR/<task>.json``: per scenario, each method's value, standard error,
episodes and wall time, and the factor ``(se_mc / se_rqmc)^2``, how many times
more MC episodes match RQMC's error.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("task")
    a.add_argument("--episodes", type=int, default=1024)
    a.add_argument("--replicates", type=int, default=8)
    a.add_argument("--out", default=".")
    a = a.parse_args()

    import target_gym as tg
    from target_gym import certified

    ref = tg.make_reference(a.task)
    out = {"task": a.task, "episodes": a.episodes, "scenarios": {}}
    for s, w in certified._weights(a.task).items():
        row = {"weight": w}
        for method in ("mc", "rqmc"):
            t0 = time.perf_counter()
            v = certified.value(
                a.task, ref, s, method=method, episodes=a.episodes,
                replicates=a.replicates, seed=1 if method == "mc" else 2,
            )  # fmt: skip
            row[method] = {
                "mean": v.mean, "se": v.se, "episodes": v.episodes,
                "seconds": time.perf_counter() - t0,
            }  # fmt: skip
        row["factor"] = (row["mc"]["se"] / max(row["rqmc"]["se"], 1e-300)) ** 2
        out["scenarios"][s] = row
        print(a.task, s, {k: row[k] for k in ("factor",)}, row["mc"], row["rqmc"])
    path = pathlib.Path(a.out) / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
