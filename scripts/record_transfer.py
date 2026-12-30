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
        from target_gym import registry

        # ``nothing`` holds the env's initial action, which not every env has
        if hasattr(registry.get(task).make_env(), "initial_action"):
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
    from target_gym.transfer import report

    out = {"task": a.task, "split": a.split, "level": a.level, **kw,
           "parts": report.parts(a.task), "lines": {}}  # fmt: skip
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


def _ran_on(a, paths) -> dict:
    """The transfer parts the runs of ``paths`` used: those each part stamps,
    else (parts made before ``run`` stamped them) those of ``a.commit``, the
    commit the runs' code was archived from; unstamped parts without a commit
    and parts run on different trees are refused (re-audit round 4, item 2;
    round 5, item 5)."""

    stamped = [json.loads(p.read_text()).get("parts") for p in paths]
    ran = {json.dumps(x, sort_keys=True) for x in stamped if x is not None}
    if ran and None in stamped:
        raise SystemExit(f"{a.task}: some parts carry no parts stamp; run them again")
    if len(ran) > 1:
        raise SystemExit(f"{a.task}: the parts ran on different transfer parts")
    if ran:
        return json.loads(ran.pop())
    if getattr(a, "commit", None):
        return parts_at([a.task], a.commit)[a.task]
    raise SystemExit(
        f"{a.task}: no part carries its parts stamp: name the commit their code "
        "was archived from with --commit (re-audit round 5, item 5)"
    )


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
    out["transfer_parts"] = _ran_on(a, parts)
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
    the catalogue's entries and environment versions as that tree builds
    them (one interpreter on its source for all of them), its hidden modules,
    operators, frozen reference, test seed, expert and MPC as they were."""
    from target_gym.transfer import report

    def show(path):
        out = _git("show", f"{commit}:src/{path}", text=True)
        return out.stdout if out.returncode == 0 else None

    code = (
        "import dataclasses, json, sys\n"
        "from target_gym.transfer import catalogue\n"
        "from target_gym import registry\n"
        "print(json.dumps({'fields': {t: [{f.name: getattr(e, f.name) "
        "for f in dataclasses.fields(e)} for e in catalogue(t)] "
        "for t in sys.argv[1:]}, 'versions': {t: registry.get(t).version "
        "for t in sys.argv[1:]}}))"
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
    got = json.loads(out.stdout.strip().splitlines()[-1])
    fields, versions = got["fields"], got["versions"]

    def script(path):
        out = _git("show", f"{commit}:{path}", text=True)
        return out.stdout if out.returncode == 0 else None

    seed = show("target_gym/data/transfer/confirmation/test_seed.json")
    return {
        task: {
            "catalogue": report.catalogue_digest(fields[task]),
            "hidden": report.hidden_digest(report.hidden_sources(task, show)),
            "operators": report.operators_digest(
                {path: show(path) for path in report.OPERATORS}
            ),
            "reference": report.reference_digest(
                show(f"target_gym/data/reference/{task}.json")
            ),
            "env": f"{task}-v{versions[task]}",
            "test_seed": json.loads(seed)["seed"]
            if seed
            else report._UNSTORED["test_seed"],
            "expert": report.expert_digest(task, show),
            "mpc": report.mpc_digest(task, show, script),
        }
        for task in tasks
    }


def stamp(a) -> None:
    """Store the transfer parts of records merged before records kept them,
    as of each record's commit, beside its ``v1_parts``; with ``a.fill``, a
    list of part names, add only those of them a record lacks (parts added
    to ``report.parts`` since the record was merged) and keep the rest."""
    from target_gym.transfer import report

    fill = getattr(a, "fill", None) or []
    by_commit = {}
    for task in a.tasks:
        record = json.loads((DATA / "transfer" / f"{task}.json").read_text())
        if "transfer_parts" in record and not fill:
            raise SystemExit(f"{task}: the record has its transfer parts already")
        by_commit.setdefault(record["commit"], []).append(task)
    for commit, tasks in by_commit.items():
        for task, stamped in parts_at(tasks, commit).items():
            path = DATA / "transfer" / f"{task}.json"
            record = json.loads(path.read_text())
            if fill and "transfer_parts" in record:
                added = {k: stamped[k] for k in fill}
                record["transfer_parts"] = added | record["transfer_parts"]
                path.write_text(dumps(record))
                print(task, commit[:8], "stale now:", report.stale(task, record))
                continue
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
    from target_gym.transfer import stats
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
    mine = [r for r in rows if r["line"] in (a.line, "reference")]
    stamped = [r for r in mine if "parts" in r]
    if stamped and len(stamped) < len(mine):
        raise SystemExit(f"{a.task}: some episodes carry no parts; run them again")
    ran = {json.dumps(r["parts"], sort_keys=True) for r in stamped}
    if len(ran) > 1:
        raise SystemExit(f"{a.task}: the episodes ran on different transfer parts")
    carried = bool(ran)
    if not carried and not getattr(a, "commit", None):
        raise SystemExit(
            f"{a.task}: no episode carries its parts: name the commit their code "
            "was archived from with --commit (re-audit round 5, item 5)"
        )
    parts = json.loads(ran.pop()) if ran else {}
    if getattr(a, "commit", None):
        # episodes run before a part existed carry no stamp of it: fill the
        # missing parts from the commit their code was archived from, which
        # must agree with the stamps they carry
        then = parts_at([a.task], a.commit)[a.task]
        moved = sorted(k for k in parts if then.get(k) != parts[k]) if carried else []
        if moved:
            raise SystemExit(
                f"{a.task}: the episodes' {moved} disagree with {a.commit}"
            )
        parts = then | parts if carried else then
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


def _attempt_name(k: int) -> str:
    """Attempt ``k``'s claims file: ``claims.json``, then ``claims-2.json``..."""
    return "claims.json" if k == 1 else f"claims-{k}.json"


def _attempt(name: str) -> int | None:
    import re

    m = re.fullmatch(r"claims(?:-(\d+))?\.json", name)
    return (int(m.group(1)) if m.group(1) else 1) if m else None


def _claims_path() -> pathlib.Path:
    """The current attempt's claims file: the highest-numbered one there is."""
    from target_gym.transfer import report

    folder = report.DATA / "transfer" / "confirmation"
    ks = [k for p in folder.glob("claims*.json") if (k := _attempt(p.name))]
    return folder / _attempt_name(max(ks, default=1))


#: The settings a record runs on, which the claims fix (re-audit round 4,
#: item 3).
SETTINGS_FIXED = ("method", "episodes", "replicates", "seed")


def _studies() -> dict:
    """Every study, keyed ``(line, task)``."""
    from target_gym.transfer import report

    return {
        (p.parent.name, p.stem): json.loads(p.read_text())
        for p in sorted((report.DATA / "transfer" / "studies").glob("*/*.json"))
    }


def _settings(records: dict) -> dict:
    return {
        t: {k: r.get(k) for k in SETTINGS_FIXED} for t, r in sorted(records.items())
    }


def _study_seeds(studies: dict) -> dict:
    """Each study's test cells' seed lists, ``{"line/task": {level: {scenario:
    seeds}}}``: the claims fix them, so no seed subset can be picked later."""
    out = {}
    for (line, task), st in sorted(studies.items()):
        for level, cells in st["splits"].get("test", {}).items():
            for scenario, cell in cells.items():
                if "seeds" in cell:
                    key = f"{line}/{task}"
                    out.setdefault(key, {}).setdefault(level, {})[scenario] = cell[
                        "seeds"
                    ]
    return out


def _current_figures() -> dict:
    """The test split's figures from every record and study, refused if any
    record is stale: claims and their judgement come from current records."""
    from target_gym.transfer import confirmation, report

    records = {t: report.load(t) for t in report.tasks()}
    stale = {t: report.stale(t, r) for t, r in records.items() if report.stale(t, r)}
    if stale:
        raise SystemExit(f"stale records, re-record them first: {stale}")
    studies = _studies()
    old = {
        k: report.stale(k[1], st, manifest=False)
        for k, st in studies.items()
        if report.stale(k[1], st, manifest=False)
    }
    if old:
        raise SystemExit(f"stale studies, run them again first: {old}")
    return confirmation.test_figures(records, studies), records


def _claims_body(records: dict, studies: dict, figures: dict | None = None) -> dict:
    """What the claims hold but their date and beacon, from ``records`` and
    ``studies`` alone: ``confirm`` rebuilds it from the claims commit's own
    records and checks it is the committed one (re-audit round 5, item 7)."""
    from target_gym.transfer import confirmation

    if figures is None:
        figures = confirmation.test_figures(records, studies)
    return {
        # the code that judges the claims: a fix to it reads stale
        "code": confirmation_code(),
        "alpha": confirmation.ALPHA,
        "procedure": "Holm, one-sided Student t on each claim's df",
        "parts": {t: r["transfer_parts"] for t, r in sorted(records.items())},
        # what the new test split must run on: each record's settings and each
        # study cell's seeds (re-audit round 4, item 3)
        "settings": _settings(records),
        "study_seeds": _study_seeds(studies),
        # the calibration check's intervals, from the current test plants
        "reference_intervals": confirmation.reference_intervals(records),
        "claims": confirmation.claims(figures),
        # every test figure on the current seed, claimed or not: the
        # exploratory record once the beacon's seed replaces TEST_SEED
        "exploratory": [{"key": list(k), **f} for k, f in sorted(figures.items())],
    }


#: The modules whose code judges the claims, under ``report.SRC``.
CONFIRMATION_CODE = (
    "target_gym/transfer/confirmation.py",
    "target_gym/transfer/stats.py",
)


def confirmation_code(read=None) -> str:
    """The digest of the code that judges the claims, comments and formatting
    aside: the claims store the digest, and ``confirm`` refuses to judge them
    with other code (owner, "Build as listed", 2026-12-28). ``read(path)``
    gives a module's source; the tree's by default."""
    from target_gym.transfer import report

    read = read or report._read
    return report.hidden_digest({p: read(p) for p in CONFIRMATION_CODE})


def _clock() -> float:
    import time

    return time.time()


def _git_out(path: pathlib.Path, *args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True,
                         cwd=path.parent)  # fmt: skip
    return out.stdout if out.returncode == 0 else ""


def _first_commit(path: pathlib.Path) -> tuple[str, int] | None:
    """The first commit holding ``path``, and its commit time."""
    lines = _git_out(path, "log", "--format=%H %ct", "--", path.name).split()
    return (lines[-2], int(lines[-1])) if lines else None


def claims(a) -> None:
    """Fix the claims from the current test figures, with the drand round that
    draws the new test seed: the first round more than a day after now, so
    nobody sees the new seed before the claims are fixed. Once an attempt is
    committed, claims go into a new attempt's file."""
    import time

    from target_gym.transfer import confirmation
    from target_gym.transfer.plants import TEST_SEED

    figures, records = _current_figures()
    now = _clock()
    path = _claims_path()
    if path.exists() and _first_commit(path):
        path = path.with_name(_attempt_name(_attempt(path.name) + 1))
    rnd = confirmation.beacon_round(now)
    out = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "test_seed": TEST_SEED,
        "beacon": {
            "chain": confirmation.QUICKNET,
            "round": rnd,
            "relays": list(confirmation.RELAYS),
        },
        **_claims_body(records, _studies(), figures),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(out))
    out_at = confirmation.GENESIS + (rnd - 1) * confirmation.PERIOD
    print(
        f"{len(out['claims'])} claims: {path}. Commit the file before round {rnd} "
        f"is out ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(out_at))}), "
        "then run beacon once it is"
    )


#: The fields ``beacon`` itself writes into the claims file.
_BEACON_FIELDS = ("seed", "served", "push")

#: What a round is: a relay may serve other fields beside these.
ROUND_FIELDS = ("round", "signature", "randomness")


def _bare(claims: dict) -> dict:
    """The claims without the fields ``beacon`` writes."""
    b = {k: v for k, v in claims.get("beacon", {}).items() if k not in _BEACON_FIELDS}
    return {**claims, "beacon": b}


def _repo_path(path: pathlib.Path) -> str:
    """``path`` relative to its repository's top."""
    return _git_out(path, "rev-parse", "--show-prefix").strip() + path.name


def _fixed_commit(path: pathlib.Path, fixed: dict) -> str:
    """The commit that fixed the claims at ``path``: the first holding them.
    Refused when the claims are not committed, changed since that commit, or
    committed after their round was out, when the seed could have been seen."""
    from target_gym.transfer import confirmation

    first = _first_commit(path)
    if first is None:
        raise SystemExit(f"{path} is not committed: commit the claims first")
    sha, when = first
    then = json.loads(_git_out(path, "show", f"{sha}:./{path.name}") or "{}")
    if _bare(then) != _bare(fixed):
        raise SystemExit(
            f"the claims changed since their commit {sha[:10]}: run claims again "
            "for a new attempt"
        )
    rnd = fixed["beacon"].get("round")
    if rnd is None:
        raise SystemExit("the claims fix no round: run claims again")
    if when >= confirmation.GENESIS + (rnd - 1) * confirmation.PERIOD:
        raise SystemExit(
            f"round {rnd} was out before the claims were committed ({sha[:10]}): "
            "run claims again for a new attempt"
        )
    return sha


def _check_chain(b: dict) -> None:
    """The claims' chain and relays are the ones the code names, each relay
    once (re-audit round 4, item 5)."""
    from target_gym.transfer import confirmation

    if b.get("chain") != confirmation.QUICKNET:
        raise SystemExit(f"the claims name chain {b.get('chain')}, not quicknet")
    if sorted(b.get("relays", [])) != sorted(confirmation.RELAYS):
        raise SystemExit(
            f"the claims name relays {b.get('relays')}, not {confirmation.RELAYS}"
        )


def _served(b: dict) -> list[dict]:
    """Round ``b["round"]`` from the first of ``b``'s relays that answers, its
    ``ROUND_FIELDS`` only."""
    import urllib.request

    tried = []
    for relay in b["relays"]:
        url = f"{relay}/{b['chain']}/public/{b['round']}"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
                got = json.loads(r.read())
        except OSError as e:
            tried.append(f"{url}: {e}")
            continue
        return [{k: got.get(k) for k in ROUND_FIELDS}]
    raise SystemExit(f"no relay serves round {b['round']} yet: {tried}")


def _log_path(path: pathlib.Path) -> pathlib.Path:
    """The attempts' log beside the claims files."""
    return path.with_name("attempts.json")


def _read_log(path: pathlib.Path) -> list[dict]:
    log = _log_path(path)
    return json.loads(log.read_text()) if log.exists() else []


def _log(path: pathlib.Path, result: str | None = None, **fields) -> None:
    """Note ``fields`` in attempt ``path.name``'s entry, and add ``result``
    to the entry's results."""
    log = _read_log(path)
    entry = next((e for e in log if e["claims"] == path.name), None)
    if entry is None:
        entry = {"claims": path.name, "results": []}
        log.append(entry)
    entry.update(fields)
    if result is not None:
        entry["results"].append(result)
    _log_path(path).write_text(dumps(log))


def beacon(a) -> None:
    """The new test seed from the claims' drand round, once the claims are
    committed and the round is out."""
    from target_gym.transfer import confirmation

    path = _claims_path()
    fixed = json.loads(path.read_text())
    b = fixed["beacon"]
    _fixed_commit(path, fixed)
    _check_chain(b)
    served = _served(b)
    b["seed"] = confirmation.seed(served, b["round"])
    b["served"] = served
    path.write_text(dumps(fixed))
    _log(path, round=b["round"], seed=b["seed"])
    print(
        f"new test seed {b['seed']}: write it into "
        "src/target_gym/data/transfer/confirmation/test_seed.json, then re-record test"
    )


def _at_commit(path: pathlib.Path, sha: str) -> tuple[dict, dict]:
    """The records and studies beside the claims at ``path``, as commit
    ``sha`` holds them: ``{task: record}`` and ``{(line, task): study}``."""

    def git(*args):
        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             cwd=path.parent)  # fmt: skip
        if out.returncode:
            raise SystemExit(
                f"git {' '.join(args)}: {out.stderr.strip()} (fetch commit {sha[:10]})"
            )
        return out.stdout

    # the claims sit at <transfer>/confirmation/claims.json, the records at
    # <transfer>/<task>.json and the studies at <transfer>/studies/<line>/<task>.json
    top = _repo_path(path).rsplit("/", 2)[0]
    names = git("ls-tree", "-r", "--name-only", "--full-name", sha, "--", "..")
    records, studies = {}, {}
    for name in names.split():
        parts = name[len(top) + 1 :].split("/")
        if not name.startswith(top + "/") or not name.endswith(".json"):
            continue
        if len(parts) == 1:
            records[parts[0][:-5]] = json.loads(git("show", f"{sha}:{name}"))
        elif len(parts) == 3 and parts[0] == "studies":
            studies[(parts[1], parts[2][:-5])] = json.loads(
                git("show", f"{sha}:{name}")
            )
    return records, studies


def confirm(a) -> None:
    """Judge the current attempt's claims and note the result in the
    attempts' log, a refusal included."""
    path = _claims_path()
    try:
        held, of = _confirm(path, getattr(a, "refetch", False))
    except SystemExit as stop:
        _log(path, result=f"refused: {stop}")
        raise
    _log(path, result=f"{held} of {of} claims hold")


def _confirm(path: pathlib.Path, refetch: bool) -> tuple[int, int]:
    """Judge the claims at ``path`` on the records made on the new test seed,
    offline: on the stored round, the claims' commit and the current tree.
    The checks catch honest slips (owner, 2026-12-28): a stale tree, other
    code judging, the old seed, claims edited since their commit, other
    settings or seeds. ``refetch`` checks the stored round against a relay."""
    from target_gym.transfer import confirmation, report
    from target_gym.transfer.plants import TEST_SEED

    fixed = json.loads(path.read_text())
    b = fixed["beacon"]
    want = b.get("seed")
    if want is None or TEST_SEED != want:
        raise SystemExit(f"TEST_SEED is {TEST_SEED}, the beacon's seed is {want}")
    figures, records = _current_figures()
    # the claims stand on the parts they were made on, the test seed aside
    for task, then in fixed["parts"].items():
        now = report.parts(task)
        moved = sorted(k for k in now if k != "test_seed" and then.get(k) != now[k])
        if moved:
            raise SystemExit(
                f"{task}'s {moved} changed since the claims: re-record, then run "
                "claims for a new attempt"
            )
    if fixed.get("code") != confirmation_code():
        raise SystemExit(
            "the confirmation code changed since the claims: judge them on the "
            "claims' commit, or run claims for a new attempt"
        )
    _check_chain(b)
    sha = _fixed_commit(path, fixed)
    # the claims, rebuilt from their commit's own records
    then = json.loads(dumps(_claims_body(*_at_commit(path, sha))))
    moved = sorted(k for k, v in then.items() if fixed.get(k) != v)
    if moved:
        raise SystemExit(
            f"the claims' {moved} are not what the records of their commit give"
        )
    served = [{k: r.get(k) for k in ROUND_FIELDS} for r in b.get("served", [])]
    if refetch and _served(b) != served[:1]:
        raise SystemExit(f"the stored round is not what the relays serve: {_served(b)}")
    try:
        given = confirmation.seed(served, b["round"])
    except ValueError as bad:
        raise SystemExit(f"the stored round: {bad}") from bad
    if given != want:
        raise SystemExit(f"seed {want} is not the one the round gives")
    # the new test split runs on the settings the claims fixed
    if _settings({t: records[t] for t in fixed["settings"]}) != fixed["settings"]:
        raise SystemExit("the records ran on other settings than the claims fixed")
    seeds = _study_seeds(_studies())
    if any(seeds.get(k) != v for k, v in fixed.get("study_seeds", {}).items()):
        raise SystemExit("a study ran on other seeds than the claims fixed")
    results = confirmation.judge(fixed["claims"], figures, fixed["alpha"])
    check = confirmation.calibration(fixed.get("reference_intervals", {}), records)
    earlier = [e for e in _read_log(path) if e["claims"] != path.name]
    for e in earlier:
        print(f"earlier attempt {e['claims']}: round {e.get('round')}, "
              f"seed {e.get('seed')}, {e['results'][-1:] or 'not judged'}")  # fmt: skip
    out = path.with_name(path.name.replace("claims", "results"))
    out.write_text(dumps({"test_seed": TEST_SEED, "earlier_attempts": earlier,
                          "results": results, "calibration": check}))  # fmt: skip
    held = sum(r["holds"] for r in results)
    print(f"{held} of {len(results)} claims hold under Holm at {fixed['alpha']}: {out}")
    return held, len(results)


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
    m.add_argument("--commit", help="the commit the runs' code was archived from, "
                   "for parts made before run stamped them")  # fmt: skip
    st = sub.add_parser("stamp")
    st.add_argument("tasks", nargs="+")
    st.add_argument("--fill", nargs="+", metavar="PART",
                    help="add only these parts, where a record lacks them")  # fmt: skip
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
    st.add_argument("--commit", help="the commit the episodes' code was archived "
                    "from, to fill the parts their stamps lack")  # fmt: skip
    for name in ("claims", "beacon"):
        sub.add_parser(name)
    sub.add_parser("confirm").add_argument(
        "--refetch", action="store_true",
        help="also check the stored round against a relay")  # fmt: skip
    a = p.parse_args()
    commands = {"run": run, "merge": merge, "stamp": stamp, "pages": pages}
    commands |= {"claims": claims, "beacon": beacon, "confirm": confirm}
    commands |= {"episode": episode, "study": study}
    commands[a.cmd](a)


if __name__ == "__main__":
    main()
