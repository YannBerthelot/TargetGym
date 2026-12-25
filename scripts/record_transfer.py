"""The transfer record of a scored task: certified values of its lines on the
design model and on every hidden plant (docs/proposals/sim-to-real-0.8.0.md).

    python scripts/record_transfer.py run cstr --split dev --level 1 --out DIR
    python scripts/record_transfer.py merge cstr --parts DIR

``run`` writes one part, ``DIR/<task>__<split>_<level>.json``: each line's
value on the design model and, per plant, its value and its gap to the design
model on the same points (``certified.paired``). The lines are the reference,
the expert where its v1 record shows it is another controller, and, on the
design model and the level 1 ``dev`` plants only, where the gates read them,
every null policy (``null_policies.compiled``) and doing nothing.

``merge`` gathers the parts into ``src/target_gym/data/transfer/<task>.json``
with, per split and level and line, the value at the median plant and over the
worst decile, the same for the gap, the trip rate and the saving over the
reference, and the gates (reported, never tuned): on the level 1 ``dev``
plants the reference trips on at most 1 episode in 30, and no null policy
beats it at the median plant.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "target_gym" / "data"
GATE_TRIPS = 1 / 30


def _v1(task):
    """Task ``task``'s v1 record, None before its v1 freeze."""
    path = DATA / "v1_records" / f"{task}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def lines(task: str, nulls: bool) -> dict:
    import target_gym as tg
    from target_gym import null_policies

    out = {"reference": tg.make_reference(task)}
    rec = _v1(task)
    if rec is None:  # before a v1 freeze: the expert unless it is the reference
        other = out["reference"].rung != "expert"
    else:
        other = rec["lines"]["expert"]["J"] != rec["lines"]["expert"]["J_reference"]
    if other:
        out["expert"] = tg.make_expert(task)
    if nulls:
        sys.path.insert(0, str(ROOT / "scripts"))
        from record_v1 import nothing

        out |= {f"null: {k}": p for k, p in null_policies.compiled(task).items()}
        out["nothing"] = nothing(task)
    return out


def _row(v) -> dict:
    """A suite's ``Value`` as data, each scenario's beside it."""
    row = {"mean": v.mean, "se": v.se, "trip_rate": v.trip_rate}
    row["episodes"] = v.episodes
    if v.sample_se is not None:  # seed_set: se 0 on its seeds, this as an estimate
        row["sample_se"] = v.sample_se
    if v.scenarios:
        row["scenarios"] = {s: _row(x) for s, x in v.scenarios.items()}
    return row


def run(a) -> None:
    from target_gym import certified, transfer

    kw = dict(
        method=a.method, episodes=a.episodes, replicates=a.replicates, seed=a.seed
    )
    gated = a.split == "dev" and a.level == 1
    plants = transfer.list_plants(a.task, a.split, a.level)
    out = {"task": a.task, "split": a.split, "level": a.level, **kw, "lines": {}}
    chosen = lines(a.task, nulls=gated)
    if a.lines:
        keep = [k.strip() for k in a.lines.split(",")]
        chosen = {k: v for k, v in chosen.items() if k in keep}
    for name, policy in chosen.items():
        design, values, gaps = {}, [{} for _ in plants], [{} for _ in plants]
        for s in certified.weights(a.task):
            pol = policy[s] if isinstance(policy, dict) else policy
            method = certified._method(a.task, a.method, s)
            if "+" in method:  # pairs or KL order: the compiled evaluator, paired
                ev = certified.Evaluator(
                    a.task, pol, None, scenarios=[s], method=method,
                    plants=[transfer.plant(pid) for pid in plants],
                    episodes=a.episodes, replicates=a.replicates,
                )(None, seed=a.seed)  # fmt: skip
                design[s] = ev["scenarios"][s]
                for i, row in enumerate(ev["plants"]):
                    values[i][s] = row["value"].scenarios[s]
                    gaps[i][s] = row["gap"].scenarios[s]
                continue
            d = certified.sample(a.task, pol, s, **kw)
            design[s] = certified.estimate(d)
            for i, pid in enumerate(plants):
                h = certified.sample(a.task, pol, s, plant=transfer.plant(pid), **kw)
                values[i][s] = certified.estimate(h)
                gaps[i][s] = certified.paired(h, d)
        out["lines"][name] = {
            "design": _row(certified.suite(a.task, design)),
            "plants": [
                {
                    "index": pid.index,
                    "value": _row(certified.suite(a.task, values[i])),
                    "gap": _row(certified.suite(a.task, gaps[i])),
                }
                for i, pid in enumerate(plants)
            ],
        }
        print(a.task, a.split, a.level, name, out["lines"][name]["design"]["mean"])
    tag = f"__{a.tag}" if a.tag else ""
    path = pathlib.Path(a.out) / f"{a.task}__{a.split}_{a.level}{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def summary(line: dict, reference: dict) -> dict:
    from target_gym import certified
    from target_gym.transfer.protocol import saving, worst

    values = [p["value"]["mean"] for p in line["plants"]]
    gaps = [p["gap"]["mean"] for p in line["plants"]]

    def total(rows):
        n = len(rows)
        mean = sum(r["value"]["mean"] for r in rows) / n
        se = np.sqrt(sum(r["value"]["se"] ** 2 for r in rows)) / n
        return certified.Value(float(mean), float(se), 0, "sum")

    s, lo, hi = saving(total(line["plants"]), total(reference["plants"]))
    return {
        "median": float(np.median(values)),
        "worst": worst(values),
        "gap_median": float(np.median(gaps)),
        "gap_worst": worst(gaps),
        "trip_rate": float(np.mean([p["value"]["trip_rate"] for p in line["plants"]])),
        "saving": s,
        "saving_ci": [lo, hi],
    }


def merge(a) -> None:
    parts = sorted(pathlib.Path(a.parts).glob(f"{a.task}__*.json"))
    if not parts:
        raise SystemExit(f"no parts for {a.task} in {a.parts}")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    out = {"task": a.task, "commit": commit}
    if _v1(a.task) is not None:
        out["v1_parts"] = _v1(a.task)["parts"]
    out["design"], out["splits"], gathered = {}, {}, {}
    for path in parts:  # a split and level may come in several parts (--lines)
        part = json.loads(path.read_text())
        out |= {k: part[k] for k in ("method", "episodes", "replicates", "seed")}
        key = (part["split"], str(part["level"]))
        gathered.setdefault(key, {}).update(part["lines"])
    for (split, level), named in sorted(gathered.items()):
        ref = named["reference"]
        rows = {}
        for name, line in named.items():
            rows[name] = {**summary(line, ref), "plants": line["plants"]}
            if name == "reference":  # its saving over itself is 0 by definition
                rows[name]["saving"] = rows[name]["saving_ci"] = None
        out["splits"].setdefault(split, {})[level] = rows
        for name, line in named.items():
            out["design"].setdefault(name, line["design"])
    gate = out["splits"].get("dev", {}).get("1")
    if gate:
        ref = gate["reference"]
        worst_trips = max(p["value"]["trip_rate"] for p in ref["plants"])
        beaten = [
            k
            for k, v in gate.items()
            if k != "reference" and k != "expert" and v["median"] < ref["median"]
        ]
        out["gates"] = {
            "reference_trip_rate_worst_plant": worst_trips,
            "trips_pass": worst_trips <= GATE_TRIPS,
            "nulls_beating_reference_at_median": beaten,
            "nulls_pass": not beaten,
        }
    path = DATA / "transfer" / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path, out.get("gates"))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--split", default="dev")
    r.add_argument("--level", type=int, default=1)
    r.add_argument("--method", default="auto")
    r.add_argument("--episodes", type=int, default=256)
    r.add_argument("--replicates", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument(
        "--lines", default="", help="comma-separated line names; all if empty"
    )
    r.add_argument("--tag", default="", help="suffix of the part's file name")
    m = sub.add_parser("merge")
    m.add_argument("task")
    m.add_argument("--parts", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else merge(a)


if __name__ == "__main__":
    main()
