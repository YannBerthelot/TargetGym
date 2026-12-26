"""The transfer record of a scored task: certified values of its lines on the
design model and on every hidden plant (docs/proposals/sim-to-real-0.8.0.md).

    python scripts/record_transfer.py run cstr --split dev --level 1 --out DIR
    python scripts/record_transfer.py merge cstr --parts DIR
    python scripts/record_transfer.py stamp cstr
    python scripts/record_transfer.py pages [--check]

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
beats it at the median plant. A part stores the method each scenario resolved
to (``methods``), and ``merge`` refuses parts run on other settings. The merged
record stores its transfer parts (``transfer.report``), which tell when it is
stale.

``stamp`` adds the transfer parts to a record merged before they were stored,
as the tree had them at the record's commit: nothing is run again.

``pages`` writes each record's results into its catalogue page,
``docs/transfer/<task>.md``, between the record markers
(``transfer.report.section``); ``--check`` fails where a page differs.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "target_gym" / "data"
GATE_TRIPS = 1 / 30
#: What every part of one record must share: the same points and seeds.
SETTINGS = ("method", "episodes", "replicates", "seed", "methods")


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
    row["episodes"], row["method"] = v.episodes, v.method
    if v.sample_se is not None:  # seed_set: se 0 on its seeds, this as an estimate
        row["sample_se"] = v.sample_se
    if v.scenarios:
        row["scenarios"] = {s: _row(x) for s, x in v.scenarios.items()}
    return row


def run(a) -> None:
    from target_gym import certified, transfer
    from target_gym.transfer.protocol import runs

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
        r = runs(a.task, policy, plants, **kw)
        out.setdefault("methods", r["methods"])
        out["lines"][name] = {
            "design": _row(certified.suite(a.task, r["design"])),
            "plants": [
                {
                    "index": pid.index,
                    "value": _row(certified.suite(a.task, r["values"][i])),
                    "gap": _row(certified.suite(a.task, r["gaps"][i])),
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
    from target_gym.transfer import report

    out = {"task": a.task, "commit": commit}
    if _v1(a.task) is not None:
        out["v1_parts"] = _v1(a.task)["parts"]
    out["transfer_parts"] = report.parts(a.task)
    out["design"], out["splits"], gathered = {}, {}, {}
    settings = {}
    for path in parts:  # a split and level may come in several parts (--lines)
        part = json.loads(path.read_text())
        own = {k: part.get(k) for k in SETTINGS}
        settings.setdefault(json.dumps(own, sort_keys=True), []).append(path.name)
        out |= {k: v for k, v in own.items() if v is not None}
        key = (part["split"], str(part["level"]))
        gathered.setdefault(key, {}).update(part["lines"])
    if len(settings) > 1:
        raise SystemExit(
            f"{a.task}: the parts ran on different settings, so their values are "
            f"not on the same points: {list(settings.items())}"
        )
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


def _git(*args, **kw):
    return subprocess.run(["git", *args], capture_output=True, cwd=ROOT, **kw)


def parts_at(tasks, commit: str) -> dict:
    """Each of ``tasks``' transfer parts as the tree had them at ``commit``:
    the catalogue's entries as that tree builds them (one interpreter on its
    source for all of them), its hidden modules and frozen reference as they
    were."""
    from target_gym.transfer import report

    def show(path):
        out = _git("show", f"{commit}:src/{path}", text=True)
        return out.stdout if out.returncode == 0 else None

    code = (
        "import dataclasses, json, sys\n"
        "from target_gym.transfer import catalogue\n"
        "print(json.dumps({t: [{f.name: getattr(e, f.name) "
        "for f in dataclasses.fields(e)} for e in catalogue(t)] "
        "for t in sys.argv[1:]}))"
    )
    with tempfile.TemporaryDirectory() as tmp:
        archive = _git("archive", commit, "src/target_gym", check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        env["PYTHONPATH"] = str(pathlib.Path(tmp) / "src")
        out = subprocess.run(
            [sys.executable, "-c", code, *tasks], capture_output=True, text=True,
            cwd=tmp, env=env, check=True,
        )  # fmt: skip
    fields = json.loads(out.stdout.strip().splitlines()[-1])
    return {
        task: {
            "catalogue": report.catalogue_digest(fields[task]),
            "hidden": report.hidden_digest(report.hidden_sources(task, show)),
            "reference": report.reference_digest(
                show(f"target_gym/data/reference/{task}.json")
            ),
        }
        for task in tasks
    }


def stamp(a) -> None:
    """Store the transfer parts of records merged before records kept them,
    as of each record's commit, beside its ``v1_parts``."""
    from target_gym.transfer import report

    by_commit = {}
    for task in a.tasks:
        record = json.loads((DATA / "transfer" / f"{task}.json").read_text())
        if "transfer_parts" in record:
            raise SystemExit(f"{task}: the record has its transfer parts already")
        by_commit.setdefault(record["commit"], []).append(task)
    for commit, tasks in by_commit.items():
        for task, stamped in parts_at(tasks, commit).items():
            path = DATA / "transfer" / f"{task}.json"
            record = json.loads(path.read_text())
            after = "v1_parts" if "v1_parts" in record else "commit"
            out = {}
            for k, v in record.items():
                out[k] = v
                if k == after:
                    out["transfer_parts"] = stamped
            path.write_text(json.dumps(out, indent=1) + "\n")
            print(task, commit[:8], "stale now:", report.stale(task, out))


def pages(a) -> None:
    """Write each record's section into its catalogue page; ``a.check``
    reports the pages that differ instead, and fails if any does."""
    from target_gym.transfer import report

    stale = []
    for task in report.tasks():
        page = ROOT / "docs" / "transfer" / f"{task}.md"
        text = page.read_text()
        want = report.with_section(text, task)
        if want != text:
            stale.append(page.relative_to(ROOT).as_posix())
            if not a.check:
                page.write_text(want)
    print("\n".join(stale) or "every page matches its record")
    if a.check and stale:
        raise SystemExit("run: python scripts/record_transfer.py pages")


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
    sub.add_parser("stamp").add_argument("tasks", nargs="+")
    sub.add_parser("pages").add_argument("--check", action="store_true")
    a = p.parse_args()
    {"run": run, "merge": merge, "stamp": stamp, "pages": pages}[a.cmd](a)


if __name__ == "__main__":
    main()
