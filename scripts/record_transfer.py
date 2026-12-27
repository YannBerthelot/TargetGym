"""The transfer record of a scored task: certified values of its lines on the
design model and on every hidden plant (docs/proposals/sim-to-real-0.8.0.md).

    python scripts/record_transfer.py run cstr --split dev --level 1 --out DIR
    python scripts/record_transfer.py merge cstr --parts DIR
    python scripts/record_transfer.py stamp cstr
    python scripts/record_transfer.py pages [--check]
    python scripts/record_transfer.py episode glass_furnace --line mpc --split dev \
        --level 1 --plant 0 --scenario normal --seed 200 --out DIR
    python scripts/record_transfer.py study glass_furnace --line mpc --episodes DIR

``run`` writes one part, ``DIR/<task>__<split>_<level>.json``: each line's
value on the design model and, per plant, its value and its gap to the design
model on the same points (``certified.paired``). The lines are the reference,
the expert where its v1 record shows it is another controller, and, on the
design model and the level 1 ``dev`` plants only, where the gates read them,
every null policy (``null_policies.compiled``) and doing nothing.

A value's row keeps each scenario's blocks (``transfer.report.row``), so a
line pairs with the reference block for block on each plant.

``merge`` gathers the parts into ``src/target_gym/data/transfer/<task>.json``
with, per split and level and line, the value at the median plant and on the
worst of the eight, the same for the gap, the mean trip rate and the worst
by plant and scenario (``trips``), and for each line but the reference its
saving over the reference: per plant, and over the plants as
``transfer.stats.over_plants`` gives it (the family's t interval, the
interval conditional on these plants, the median plant's and the worst
plant's). Then the gates (reported, never tuned): on the level 1 ``dev``
plants the reference trips on at most 1 episode in 30 on its worst plant in
its worst scenario, and no null policy beats it at the median plant. A part
stores the method each scenario resolved to (``methods``), and ``merge``
refuses parts run on other settings. The merged record stores its transfer
parts (``transfer.report``), which tell when it is stale.

``stamp`` adds the transfer parts to a record merged before they were stored,
as the tree had them at the record's commit: nothing is run again.

``episode`` runs one episode of a line on one plant, scenario and seed, on
the host as ``certified.value`` runs a host policy there, and writes
``DIR/<task>__<line>__<split>_<level>__p<plant>__<scenario>__<seed>.json``:
one labd job per episode, for a line whose episode takes hours (the
observation-only MPC, ``record_v1.HOST_LINES``), kept in ``--checkpoints``
while in flight. ``study`` pairs each plant's episodes of a line with the
reference's on the same seeds into
``src/target_gym/data/transfer/studies/<line>/<task>.json``: per split, level
and scenario, each plant's saving and the figures over the plants
(``transfer.stats.over_plants``), and the same over the task's suite
(``suite``, the figure a claim takes), labelled exploratory (audit item
s2r-15).

``claims``, ``beacon`` and ``confirm`` run the confirmation of the test
split's figures (``transfer.confirmation``, docs/transfer-track.md):
``claims`` fixes the claims from the current records and studies into
``src/target_gym/data/transfer/confirmation/claims.json``; once that file is
committed and pushed, ``beacon`` takes the drand round a day after the
commit, reads the round from two relays and stores the new test seed;
``confirm``, once ``TEST_SEED`` (``confirmation/test_seed.json``) is that
seed and test is re-recorded on unchanged parts, judges the claims under
Holm's procedure into ``confirmation/results.json``.

``pages`` writes each record's results into its catalogue page,
``docs/transfer/<task>.md``, between the record markers
(``transfer.report.section``); ``--check`` fails where a page differs.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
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


def dumps(obj) -> str:
    """``obj`` as JSON, one key a line, each list of numbers on one line."""
    text = json.dumps(obj, indent=1)

    def flat(m):
        return "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]"

    return re.sub(r"\[\s*([-+0-9.eE,\s]+?)\s*\]", flat, text) + "\n"


def run(a) -> None:
    from target_gym import certified, transfer
    from target_gym.transfer.protocol import runs
    from target_gym.transfer.report import row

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
    total, count = len(chosen) * len(certified.weights(a.task)), [0]

    def done(_scenario):
        count[0] += 1
        _progress(count[0], total)

    _progress(0, total)
    for name, policy in chosen.items():
        r = runs(a.task, policy, plants, **kw, done=done)
        out.setdefault("methods", r["methods"])
        out["lines"][name] = {
            "design": row(certified.suite(a.task, r["design"]), blocks=True),
            "plants": [
                {
                    "index": pid.index,
                    "value": row(certified.suite(a.task, r["values"][i]), blocks=True),
                    "gap": row(certified.suite(a.task, r["gaps"][i])),
                }
                for i, pid in enumerate(plants)
            ],
        }
        print(a.task, a.split, a.level, name, out["lines"][name]["design"]["mean"])
    tag = f"__{a.tag}" if a.tag else ""
    path = pathlib.Path(a.out) / f"{a.task}__{a.split}_{a.level}{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(out))


def _suite(task: str, r: dict, method: str):
    """A plant's row as the suite's ``certified.Value``, its blocks summed
    from the scenarios' (``certified.suite``)."""
    from target_gym import certified
    from target_gym.transfer import report

    return certified.suite(
        task, {s: report.value(x, method) for s, x in r["scenarios"].items()}
    )


def summary(line: dict, reference: dict | None, task: str, method: str) -> dict:
    """A line's figures over the plants; with ``reference`` (another line on
    the same plants, in the same order) its saving over it, per plant beside
    each plant's row and over the plants."""
    from target_gym.transfer import report, stats
    from target_gym.transfer.protocol import WORST_CONFIDENCE, worst

    values = [p["value"]["mean"] for p in line["plants"]]
    gaps = [p["gap"]["mean"] for p in line["plants"]]
    out = {
        "median": float(np.median(values)),
        "worst": worst(values),
        "gap_median": float(np.median(gaps)),
        "gap_worst": worst(gaps),
        "trip_rate": float(np.mean([p["value"]["trip_rate"] for p in line["plants"]])),
        "trips": report.worst_trips(line),
        "plants": line["plants"],
    }
    if reference is None:
        return out
    pairs = zip(line["plants"], reference["plants"], strict=True)
    savings = []
    for mine, ref in pairs:
        if mine["index"] != ref["index"]:
            raise SystemExit(f"{task}: plants out of order beside the reference")
        savings.append(stats.saving_of(
            _suite(task, mine["value"], method), _suite(task, ref["value"], method)
        ))  # fmt: skip
    out["plants"] = [
        {**p, "saving": {"saving": s.saving, "se": s.se, "df": s.df}}
        for p, s in zip(line["plants"], savings)
    ]
    figures = stats.over_plants(savings, WORST_CONFIDENCE)
    figures["saving_worst"]["plant"] = line["plants"][figures["saving_worst"]["plant"]][
        "index"
    ]
    for key in ("saving", "saving_conditional", "saving_median"):
        figures[key] = figures[key]._asdict()
    return out | figures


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
    method = out.get("method")
    for (split, level), named in sorted(gathered.items()):
        ref = named["reference"]
        rows = {
            name: summary(line, None if name == "reference" else ref, a.task, method)
            for name, line in named.items()
        }
        out["splits"].setdefault(split, {})[level] = rows
        # each split and level's design run: under RQMC on draws joint over
        # that split's plants; ``design`` keeps the first (dev, level 1)
        designs = out.setdefault("designs", {}).setdefault(split, {})
        designs[level] = {name: line["design"] for name, line in named.items()}
        for name, line in named.items():
            out["design"].setdefault(name, line["design"])
    gate = out["splits"].get("dev", {}).get("1")
    if gate:
        ref = gate["reference"]
        beaten = [
            k
            for k, v in gate.items()
            if k != "reference" and k != "expert" and v["median"] < ref["median"]
        ]
        out["gates"] = {
            "reference_trips": ref["trips"],
            "trips_pass": ref["trips"]["worst"] is None
            or ref["trips"]["worst"] <= GATE_TRIPS,
            "nulls_beating_reference_at_median": beaten,
            "nulls_pass": not beaten,
        }
    path = DATA / "transfer" / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(out))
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
            path.write_text(dumps(out))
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


def _progress(done: int, total: int) -> None:
    """labd's progress file, replaced whole, where the job has one."""
    path = os.environ.get("LAB_PROGRESS")
    if path:
        pathlib.Path(path).write_text(json.dumps({"done": done, "total": total}))


def _line_policy(task: str, line: str, scenario: str):
    """Line ``line`` of ``task`` in ``scenario``: the reference, or a host line
    of ``scripts/record_v1.py`` (the observation-only MPC on the scenario's
    design configuration: the plant stays hidden from its plan)."""
    import target_gym as tg

    if line == "reference":
        return tg.make_reference(task)
    sys.path.insert(0, str(ROOT / "scripts"))
    from record_v1 import HOST_LINES

    if line not in HOST_LINES:
        raise SystemExit(f"{line}: the reference or one of {sorted(HOST_LINES)}")
    return HOST_LINES[line](task)[scenario]


def _episode_name(task, line, split, level, plant, scenario, seed) -> str:
    return f"{task}__{line}__{split}_{level}__p{plant}__{scenario}__{seed}.json"


def episode(a) -> None:
    """One host episode of ``a.line`` on plant ``a.plant`` of ``a.split`` at
    ``a.level``, in ``a.scenario`` on ``a.seed``: the params and path
    ``certified.value`` takes for a host policy on a plant."""
    from target_gym import registry, scorecard, scoring_runs, transfer
    from target_gym.transfer import report

    pid = transfer.list_plants(a.task, a.split, a.level)[a.plant]
    env, _ = transfer.make_plant(*pid)
    policy = _line_policy(a.task, a.line, a.scenario)
    spec = registry.get(a.task)
    _progress(0, 1)
    steps = 1  # a run reports done or not; an episode, its steps
    if a.task in scoring_runs.PROTOCOLS:  # scored on runs: one run, no checkpoint
        params = transfer.apply(pid, spec.make_test_params())
        out = scorecard.host_run(a.task, a.scenario, policy, [a.seed], params, env)
        cost, trip = out["costs"][0], out["trips"][0]
    else:
        import target_gym as tg
        from target_gym.checkpoint import EpisodeCheckpoint

        params = transfer.apply(pid, tg.make_reference(a.task).params(a.scenario))
        name = _episode_name(a.task, a.line, a.split, a.level, a.plant, a.scenario,
                             a.seed)  # fmt: skip

        class Reporting(EpisodeCheckpoint):
            """Each save also reports the episode's steps to labd, so a long
            episode shows how far it is (labd's progress rule)."""

            def save(self, loop):
                super().save(loop)
                _progress(int(loop["t"]), int(loop["T"]))

        ckpt = a.checkpoints and Reporting(
            pathlib.Path(a.checkpoints) / f"{name}.ckpt", stamp=report.parts(a.task)
        )
        out = scorecard.host_episode(spec, params, policy, a.seed, env=env,
                                     checkpoint=ckpt or None)  # fmt: skip
        cost, trip = out["cost"], out["trip"]
        steps = int(params.max_steps_in_episode)
    row = {
        "task": a.task, "line": a.line, "split": a.split, "level": a.level,
        "plant": a.plant, "scenario": a.scenario, "seed": a.seed,
        "cost": float(cost), "trip": int(trip > 0), "parts": report.parts(a.task),
    }  # fmt: skip
    path = pathlib.Path(a.out) / _episode_name(
        a.task, a.line, a.split, a.level, a.plant, a.scenario, a.seed
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row))
    _progress(steps, steps)
    print(path, row["cost"])


def _seed_value(rows: list[dict]):
    """A plant's episodes on its seeds as a ``certified.Value``: the mean,
    its error over the seeds, one block a seed."""
    from target_gym import certified

    c = np.array([r["cost"] for r in rows], float)
    se = float(c.std(ddof=1) / np.sqrt(c.size)) if c.size > 1 else float("nan")
    rate = float(np.mean([r["trip"] for r in rows]))
    return certified.Value(float(c.mean()), se, c.size, "mc", trip_rate=rate,
                           df=c.size - 1, blocks=tuple(c.tolist()))  # fmt: skip


def study(a) -> None:
    """Pair ``a.line``'s episodes with the reference's on the same plants,
    scenarios and seeds, and write the study, labelled exploratory."""
    from target_gym import certified
    from target_gym.transfer import report, stats
    from target_gym.transfer.protocol import WORST_CONFIDENCE

    rows = [json.loads(p.read_text())
            for p in sorted(pathlib.Path(a.episodes).glob(f"{a.task}__*.json"))]  # fmt: skip
    groups: dict = {}
    for r in rows:
        if r["line"] not in (a.line, "reference"):
            continue
        key = (r["split"], str(r["level"]), r["scenario"])
        cell = groups.setdefault(key, {}).setdefault(r["plant"], {})
        cell.setdefault(r["line"], {})[r["seed"]] = r
    # the parts the episodes ran on, which the confirmation checks for
    # staleness, not the tree's when the study is written
    ran = {json.dumps(r["parts"], sort_keys=True) for r in rows if "parts" in r}
    if len(ran) > 1:
        raise SystemExit(f"{a.task}: the episodes ran on different transfer parts")
    parts = json.loads(ran.pop()) if ran else report.parts(a.task)
    out = {"task": a.task, "line": a.line, "exploratory": True,
           "commit": _git("rev-parse", "HEAD", text=True).stdout.strip(),
           "transfer_parts": parts, "splits": {}}  # fmt: skip
    by_plant: dict = {}  # (split, level) -> plant -> scenario -> (policy, reference)

    def cell_of(entries):
        figures = stats.over_plants([e[3] for e in entries], WORST_CONFIDENCE)
        figures["saving_worst"]["plant"] = entries[figures["saving_worst"]["plant"]][0]
        for key in ("saving", "saving_conditional", "saving_median"):
            figures[key] = figures[key]._asdict()

        def brief(v):
            return {"mean": v.mean, "se": v.se, "df": v.df, "trip_rate": v.trip_rate}

        return {
            "plants": [
                {
                    "index": i,
                    a.line: brief(p),
                    "reference": brief(r),
                    "saving": {"saving": s.saving, "se": s.se, "df": s.df},
                }
                for i, p, r, s in entries
            ],  # fmt: skip
            **figures,
        }

    for (split, level, scenario), plants in sorted(groups.items()):
        seeds, entries = None, []
        for i, lines in sorted(plants.items()):
            mine, ref = lines.get(a.line, {}), lines.get("reference", {})
            if not mine or set(mine) != set(ref):
                raise SystemExit(
                    f"{a.task} {split} {level} {scenario}: plant {i} has {a.line} on "
                    f"seeds {sorted(mine)} and the reference on {sorted(ref)}"
                )
            if seeds is not None and sorted(mine) != seeds:
                raise SystemExit(
                    f"{a.task} {split} {level} {scenario}: plant {i} ran on seeds "
                    f"{sorted(mine)}, another plant on {seeds}: the plants pair "
                    "block by block, so every plant runs the same seeds"
                )
            seeds = sorted(mine)
            p = _seed_value([mine[k] for k in seeds])
            r = _seed_value([ref[k] for k in seeds])
            entries.append((i, p, r, stats.saving_of(p, r)))
            cell = by_plant.setdefault((split, level), {}).setdefault(i, {})
            cell[scenario] = (p, r)
        cell = {"seeds": seeds, **cell_of(entries)}
        out["splits"].setdefault(split, {}).setdefault(level, {})[scenario] = cell
    # The claim's figure: each plant's saving over the task's suite, where
    # every scenario ran (transfer-track.md, the confirmation's step 4).
    suite = set(certified.weights(a.task))
    for (split, level), plants in sorted(by_plant.items()):
        if any(set(runs) != suite for runs in plants.values()):
            continue
        entries = []
        for i, runs in sorted(plants.items()):
            p = certified.suite(a.task, {s: v[0] for s, v in runs.items()})
            r = certified.suite(a.task, {s: v[1] for s, v in runs.items()})
            entries.append((i, p, r, stats.saving_of(p, r)))
        out["splits"][split][level]["suite"] = cell_of(entries)
    path = DATA / "transfer" / "studies" / a.line / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(out))
    print(path)


def _claims_path() -> pathlib.Path:
    from target_gym.transfer import report

    return report.DATA / "transfer" / "confirmation" / "claims.json"


def _current_figures() -> dict:
    """The test split's figures from every record and study, refused if any
    record is stale: claims and their judgement come from current records."""
    from target_gym.transfer import confirmation, report

    records = {t: report.load(t) for t in report.tasks()}
    stale = {t: report.stale(t, r) for t, r in records.items() if report.stale(t, r)}
    if stale:
        raise SystemExit(f"stale records, re-record them first: {stale}")
    studies = {
        (p.parent.name, p.stem): json.loads(p.read_text())
        for p in sorted((report.DATA / "transfer" / "studies").glob("*/*.json"))
    }
    old = {
        k: report.stale(k[1], st, manifest=False)
        for k, st in studies.items()
        if report.stale(k[1], st, manifest=False)
    }
    if old:
        raise SystemExit(f"stale studies, run them again first: {old}")
    return confirmation.test_figures(records, studies), records


def claims(a) -> None:
    """Fix the claims from the current test figures. The drand round that
    draws the new test seed is set by ``beacon``: the first round a day after
    the commit that adds the claims file."""
    import time

    from target_gym.transfer import confirmation
    from target_gym.transfer.plants import TEST_SEED

    figures, records = _current_figures()
    now = time.time()
    out = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "alpha": confirmation.ALPHA,
        "procedure": "Holm, one-sided Student t on each claim's df",
        "test_seed": TEST_SEED,
        # the round is set by ``beacon`` from the claims' pushed commit
        "beacon": {
            "chain": confirmation.QUICKNET,
            "round": None,
            "relays": list(confirmation.RELAYS),
        },
        "parts": {t: r["transfer_parts"] for t, r in records.items()},
        "claims": confirmation.claims(figures),
        # every test figure on the current seed, claimed or not: the
        # exploratory record once the beacon's seed replaces TEST_SEED
        "exploratory": [{"key": list(k), **f} for k, f in sorted(figures.items())],
    }
    path = _claims_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(out))
    print(
        f"{len(out['claims'])} claims: {path}; commit and push the file, and its "
        "commit fixes the beacon round, the first a day after it"
    )


#: The fields ``beacon`` itself writes into the claims file.
_BEACON_FIELDS = ("round", "seed", "served")


def _claims_round(path: pathlib.Path, fixed: dict) -> int:
    """The beacon round of the claims at ``path``: the first round published
    more than a day after the commit that added the file, which must be on a
    remote, the claims unchanged since but for the beacon's own fields
    (re-audit round 3, item 2). A commit's time is its author's to set, so
    the public push, which the hosting service dates, is the check on it."""
    from target_gym.transfer import confirmation

    def git(*args):
        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             cwd=path.parent)  # fmt: skip
        return out.stdout.strip() if out.returncode == 0 else ""

    log = git("log", "--diff-filter=A", "--format=%H %ct", "--", path.name)
    if not log:
        raise SystemExit(f"{path} is not committed: commit and push the claims first")
    sha, when = log.splitlines()[-1].split()
    if not git("branch", "-r", "--contains", sha):
        raise SystemExit(
            f"the claims' commit {sha[:10]} is on no remote: push it first"
        )

    def bare(claims):
        b = {
            k: v for k, v in claims.get("beacon", {}).items() if k not in _BEACON_FIELDS
        }
        return {**claims, "beacon": b}

    then = json.loads(git("show", f"{sha}:./{path.name}") or "{}")
    if bare(then) != bare(fixed):
        raise SystemExit(
            f"the claims changed since their commit {sha[:10]}: the round is fixed "
            "by that commit, so the claims cannot change after it"
        )
    return confirmation.beacon_round(int(when))


def beacon(a) -> None:
    """The new test seed from the claims' drand round, read from two relays."""
    import urllib.request

    from target_gym.transfer import confirmation

    path = _claims_path()
    fixed = json.loads(path.read_text())
    b = fixed["beacon"]
    b["round"] = _claims_round(path, fixed)
    served = []
    for relay in b["relays"]:
        url = f"{relay}/{b['chain']}/public/{b['round']}"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
                served.append(json.loads(r.read()))
        except OSError as e:
            raise SystemExit(f"{url}: {e} (is round {b['round']} out yet?)") from e
    b["seed"] = confirmation.seed(served, b["round"])
    b["served"] = served
    path.write_text(dumps(fixed))
    print(
        f"new test seed {b['seed']}: write it into "
        "src/target_gym/data/transfer/confirmation/test_seed.json, then re-record test"
    )


def confirm(a) -> None:
    """Judge the claims on the records made on the new test seed."""
    from target_gym.transfer import confirmation
    from target_gym.transfer.plants import TEST_SEED

    fixed = json.loads(_claims_path().read_text())
    want = fixed["beacon"].get("seed")
    if want is None or TEST_SEED != want:
        raise SystemExit(f"TEST_SEED is {TEST_SEED}, the beacon's seed is {want}")
    figures, _ = _current_figures()
    # the claims stand on the parts they were made on: any change since, but
    # the test seed the beacon replaced, starts the confirmation again
    from target_gym.transfer import report

    for task, then in fixed["parts"].items():
        now = report.parts(task)
        moved = sorted(k for k in now if k != "test_seed" and then.get(k) != now[k])
        if moved:
            raise SystemExit(f"{task}'s {moved} changed since the claims: start again")
    results = confirmation.judge(fixed["claims"], figures, fixed["alpha"])
    out = _claims_path().with_name("results.json")
    out.write_text(dumps({"test_seed": TEST_SEED, "results": results}))
    held = sum(r["holds"] for r in results)
    print(f"{held} of {len(results)} claims hold under Holm at {fixed['alpha']}: {out}")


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
    e = sub.add_parser("episode")
    e.add_argument("task")
    e.add_argument("--line", required=True)
    e.add_argument("--split", default="dev")
    e.add_argument("--level", type=int, default=1)
    e.add_argument("--plant", type=int, required=True)
    e.add_argument("--scenario", required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--checkpoints", default=None)
    st = sub.add_parser("study")
    st.add_argument("task")
    st.add_argument("--line", required=True)
    st.add_argument("--episodes", required=True)
    for name in ("claims", "beacon", "confirm"):
        sub.add_parser(name)
    a = p.parse_args()
    commands = {"run": run, "merge": merge, "stamp": stamp, "pages": pages}
    commands |= {"claims": claims, "beacon": beacon, "confirm": confirm}
    commands |= {"episode": episode, "study": study}
    commands[a.cmd](a)


if __name__ == "__main__":
    main()
