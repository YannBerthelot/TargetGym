"""Frozen tasks: ``TargetGym/<task>-v<n>`` (task protocol v1, item 9).

A task that has the protocol's nine items is frozen by
``scripts/freeze_v1.py <task>``. Its manifest, ``data/v1/<task>.json`` for
version 1 and ``data/v1/<task>-v<n>.json`` for each later version, holds a
fingerprint of each part its score depends on:

- ``plant``: the environment's own modules, the shared physics and the scored
  parameters' values (``provenance.environment_fingerprint``);
- ``scoring``: each scenario's weight and parameters, the scoring seeds, every
  field of the task's evaluation (its scored window, edge charge and credit)
  and of a run's protocol (its length, folds and end charge), but the charter
  lines' seeds, and the tie tolerance;
- ``reference``: the frozen reference's law and the code that builds it, or the
  shipped expert's gains and code for a task with no frozen reference.

``tests/test_v1_freeze.py`` fails when any part of a task's current version
moves. A frozen version never changes: a change is frozen as the task's next
version (``scripts/freeze_v1.py <task> --next-version``), which retires the
current one. The older manifest stays as the record of what its ID ran, and
making the retired ID raises :class:`TaskRetired`, naming the newest ID and the
release that still runs the old one: each task keeps one plant in the code
(owner, by picker, 2026-12-25). A refactor that
``scripts/prove_identity.py`` proves leaves the task's computation unchanged
updates the parts in place instead, and lists the proof under ``restamps``
(docs/task-protocol.md, "Re-stamping a refactor in place"). The manifest records
the development stamp (``reactor-v10``) the task froze at.

``import target_gym`` registers every frozen task with Gymnasium, so
``gymnasium.make("TargetGym/<task>-v<n>")`` finds its current version, on the
episode its score runs: the heaviest scenario by default, any other by
``scenario=``. The record (``data/v1_records``) is the current version's.

Kept out of every fingerprint: it records what a task is, and is no part of it.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
import pathlib

__all__ = ["FrozenTaskChanged", "NotReady", "changes", "freeze", "frozen", "gym_id"]
__all__ += ["make", "path", "superseded", "TaskRetired"]
__all__ += ["manifest", "ready", "record", "register", "scenario_names", "LINES"]
__all__ += ["room_by_scenario", "room_line", "with_room"]
__all__ += ["line_fingerprints", "stale_lines", "LINE_CODE"]

NAMESPACE = "TargetGym"
MANIFESTS = pathlib.Path(__file__).resolve().parent / "data" / "v1"
#: Each task's baselines (``scripts/record_v1.py``), the record a freeze reads.
RECORDS = MANIFESTS.parent / "v1_records"
#: The lines of a task outside the scored set that has a frozen reference
#: (``scripts/record_v1.py``'s unscored mode): no freeze reads them.
UNSCORED = MANIFESTS.parent / "unscored_lines"
#: The baselines of item 4: doing nothing, the expert, the observation-only
#: MPC, and PPO and SAC at one cheap budget.
LINES = ("nothing", "expert", "mpc", "ppo", "sac")
#: The lines item 5's room may come from: the MPC or a learned agent.
ROOM_LINES = ("mpc", "ppo", "sac")
#: The lines that run code of their own beyond the task's parts, and the
#: fingerprint of that code (``provenance``), stamped on the line when it is
#: recorded (``"fingerprint"``; owner, 2026-12-27, "Stamp the record lines").
LINE_CODE = {"expert": "expert_fingerprint", "mpc": "mpc_line_fingerprint"}
#: The frozen reference's keys that decide its actions; the rest describe the
#: run that froze it.
_REFERENCE_KEYS = ("task", "kind", "rung", "law", "params", "stamp", "expert")


class FrozenTaskChanged(RuntimeError):
    """A frozen task whose tree no longer matches its manifest."""


class TaskRetired(RuntimeError):
    """The ID of a frozen task's version that a later version replaced."""


def gym_id(task: str, version: int | None = None, root=MANIFESTS) -> str:
    """The Gymnasium ID of ``task`` at ``version``: by default the version it is
    frozen at, or 1 for a task not yet frozen."""
    if version is None:
        versions = _versions(root).get(task)
        version = max(versions) if versions else 1
    return f"{NAMESPACE}/{task}-v{version}"


def path(task: str, version: int | None = None, root=MANIFESTS) -> pathlib.Path:
    """Where the manifest of ``task`` at ``version`` (by default its current
    version) is: ``<task>.json`` for version 1, ``<task>-v<n>.json`` after."""
    if version is None:
        version = max(_versions(root).get(task, {1: None}))
    name = task if version == 1 else f"{task}-v{version}"
    return pathlib.Path(root) / f"{name}.json"


def _versions(root) -> dict[str, dict[int, dict]]:
    """Every manifest under ``root``, by task, then by version."""
    root = pathlib.Path(root)
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(root.glob("*.json")) if root.is_dir() else []:
        task, _, n = p.stem.rpartition("-v")
        if not (task and n.isdigit()):
            task, n = p.stem, "1"
        out.setdefault(task, {})[int(n)] = json.loads(p.read_text())
    return out


def _digest(value) -> str:
    text = json.dumps(value, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def scenario_names(task: str) -> dict[str, float]:
    """``task``'s scored scenarios with their weights, heaviest first: a task
    scored on runs folds each dropped twin into the scenario named for it.

    The declared shares are divided by their correctly rounded total
    (``math.fsum``), which Python 3.12's ``sum`` gives and 3.11's does not, so
    a frozen definition is the same on every Python. ``scenarios.weights``
    keeps the plain sum: scenarios.py is in three plane tasks' version stamps,
    and on 3.11 it differs from these weights by a rounding error at most."""
    from target_gym import registry, scenarios, scoring_runs

    if task in scoring_runs.PROTOCOLS:
        weights = scoring_runs.weights(task)
    else:
        declared = scenarios.suite(registry.get(task))
        total = math.fsum(s.weight for s in declared)
        weights = {s.name: s.weight / total for s in declared}
    return dict(sorted(weights.items(), key=lambda kv: -kv[1]))


def _scoring(task: str) -> dict:
    """The scoring definition of ``task``, as data."""
    from target_gym import charter, evaluation, registry, scenarios, scoring_runs
    from target_gym.provenance import _values

    spec = registry.get(task)
    weights = scenario_names(task)
    suite = {s.name: s for s in scenarios.suite(spec)}
    ev = evaluation.of(spec)
    protocol = scoring_runs.PROTOCOLS.get(task)
    out = {
        "scenarios": {
            name: {
                "weight": weights[name],
                "params": _values(scenarios.params_for(spec, suite[name])),
                "stream": {
                    "dwell_h": suite[name].dwell_h,
                    "events_per_h": suite[name].events_per_h,
                    "pinned_events_per_h": suite[name].pinned_events_per_h,
                    "overrides": dict(suite[name].stream_overrides),
                },
            }
            for name in weights
        },
        "seeds": list(charter.ANCHOR_SEEDS),
        "evaluation": _fields(ev, _LINE_FIELDS),
        "run": None,
        "tie": charter.tie_tolerance(task),
    }
    if protocol is not None:
        run = _fields(protocol, (*_LINE_FIELDS, "source"))
        out["run"] = {**run, "steps": scoring_runs.scored_steps(task)}
    return out


#: The fields of an evaluation or a run's protocol that set the charter's line
#: seeds, which ``tg.score`` does not read: it runs the scoring seeds.
_LINE_FIELDS = ("seeds", "extra_seeds", "more", "first")


def _fields(declared, skipped) -> dict:
    """Every field of dataclass ``declared`` but ``skipped``, so a field it
    gains later is part of the scoring without a change here."""
    return {
        f.name: getattr(declared, f.name)
        for f in dataclasses.fields(declared)
        if f.name not in skipped
    }


def _reference(task: str) -> dict:
    """What the comparator is: the frozen reference's law and the code that
    builds it, or the shipped expert's fingerprint."""
    from target_gym import provenance, reference, registry

    spec = registry.get(task)
    frozen = reference.load(task)
    if frozen is None or frozen["kind"] == "expert":
        return {"kind": "expert", "expert": provenance.expert_fingerprint(spec)}
    package = pathlib.Path(reference.__file__).parent
    code = [package / f for f in ("__init__.py", "row.py", "frozen.py")]
    code.append(package / "rows" / f"{task}.py")
    experts = package.parent / "experts"
    code += [experts / "pid.py", experts / "ladder.py"]
    return {
        "kind": frozen["kind"],
        "law": _digest({k: frozen.get(k) for k in _REFERENCE_KEYS}),
        "code": provenance._digest_paths(code),
    }


def manifest(task: str) -> dict:
    """``task``'s parts as the tree has them now, each a fingerprint, with the
    scoring definition in full beside them."""
    from target_gym import registry
    from target_gym.provenance import environment_fingerprint

    spec = registry.get(task)
    scoring = _scoring(task)
    return {
        "id": gym_id(task),
        "task": task,
        "stamp": spec.versioned_name,
        "parts": {
            "plant": environment_fingerprint(spec),
            "scoring": _digest(scoring),
            "reference": _digest(_reference(task)),
        },
        "scoring": scoring,
    }


def record(task: str, root: pathlib.Path = RECORDS) -> dict | None:
    """``task``'s v1 record, None if it has none."""
    path = pathlib.Path(root) / f"{task}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def line_fingerprints(task: str) -> dict[str, str]:
    """The tree's fingerprint of each :data:`LINE_CODE` line's code for ``task``,
    by line."""
    from target_gym import provenance, registry

    spec = registry.get(task)
    return {line: getattr(provenance, name)(spec) for line, name in LINE_CODE.items()}


#: The proofs' name for each line's stamp (``scripts/prove_identity.py``).
_LINE_STAMP = {"expert": "expert", "mpc": "mpc_line"}


def line_states(rec: dict, fingerprints: dict, task: str | None = None) -> dict:
    """``{line: state}`` (``stamps``) for each line of ``rec`` that
    ``fingerprints`` (:func:`line_fingerprints`) names: ``current`` when its
    stamp is the tree's, else ``stale``, or with ``task`` the state ``stamps``
    gives its move (pinned to the commit the line ran at)."""
    from target_gym import stamps

    out = {}
    for line, got in rec.get("lines", {}).items():
        if line not in fingerprints:
            continue
        was, now = got.get("fingerprint"), fingerprints[line]
        if task is None:
            out[line] = stamps.CURRENT if was == now else stamps.STALE
        else:
            name = _LINE_STAMP.get(line, line)
            out[line] = stamps.state(task, name, was, now, ran_at=got.get("commit"))
    return out


def stale_lines(rec: dict, fingerprints: dict, task: str | None = None) -> list[str]:
    """The lines of ``rec`` whose code moved since they were recorded: each line
    of ``fingerprints`` (:func:`line_fingerprints`) whose stamp is another, or
    which carries none. A stale line is recorded again, or re-stamped by an
    identity proof (``scripts/prove_identity.py``). With ``task``, a move that
    ``stamps`` accepts (proven, or listed, on the integration branch) is not
    stale; a reader of the line's numbers asks :func:`line_states`, where a
    listed move reads as changed on purpose."""
    from target_gym import stamps

    states = line_states(rec, fingerprints, task)
    return sorted(line for line, got in states.items() if got == stamps.STALE)


def room_line(rec: dict) -> str | None:
    """The line of ``rec`` that sets the task's room: the best saving of its
    ``ROOM_LINES`` (the MPC's and the learned agents'), or None with none."""
    got = rec.get("lines", {})
    recorded = [line for line in ROOM_LINES if line in got]
    return max(recorded, key=lambda line: got[line]["saving"]) if recorded else None


def room_by_scenario(rec: dict) -> dict:
    """``{scenario: room}``: the room line's saving on each scenario, or ``{}``
    with no room line (:func:`room_line`)."""
    best = room_line(rec)
    if best is None:
        return {}
    return {r["scenario"]: r["saving"] for r in rec["lines"][best]["scenarios"]}


def with_room(rec: dict) -> dict:
    """``rec`` with every line's per-scenario ``room`` set to
    :func:`room_by_scenario`, so each line of one record reads the same room."""
    from target_gym import charter

    room = room_by_scenario(rec)
    for got in rec.get("lines", {}).values():
        for row in got.get("scenarios", ()):
            row["room"] = room.get(row["scenario"], charter.NOT_MEASURED)
    return rec


def ready(rec: dict | None, parts: dict) -> list[str]:
    """What keeps a task with v1 record ``rec`` from freezing on a tree whose
    parts are ``parts`` (:func:`manifest`'s), as far as its record can say:
    item 4, every baseline recorded on these parts, and item 5, a room line
    whose interval is above zero. Empty when nothing does."""
    if rec is None:
        return ["no v1 record: run scripts/record_v1.py"]
    out = [
        f"{p} changed since the record"
        for p in parts
        if rec["parts"].get(p) != parts[p]
    ]
    lines = rec.get("lines", {})
    out += [f"{line} not recorded" for line in LINES if line not in lines]
    beats = [
        line
        for line in ROOM_LINES
        if line in lines and lines[line]["saving_ci"][0] > 0.0
    ]
    if not beats:
        out.append("no room: neither the MPC nor a learned agent beats the expert")
    return out


def frozen(root: pathlib.Path = MANIFESTS) -> dict[str, dict]:
    """Every frozen task's manifest at its current version, by task."""
    return {task: v[max(v)] for task, v in _versions(root).items()}


def superseded(root: pathlib.Path = MANIFESTS) -> dict[str, dict[int, dict]]:
    """The manifests of retired versions, by task, then by version: the record
    of what each retired ID ran."""
    return {
        task: {n: m for n, m in v.items() if n < max(v)}
        for task, v in _versions(root).items()
        if len(v) > 1
    }


def changes(task: str, root: pathlib.Path = MANIFESTS) -> list[str]:
    """The parts of frozen ``task`` that the tree no longer matches."""
    stored = frozen(root)[task]["parts"]
    now = manifest(task)["parts"]
    return [part for part in stored if now.get(part) != stored[part]]


def unaccepted(
    task: str, stored: dict, now: dict | None = None, *, numbers: bool = False
) -> list[str]:
    """The parts in ``stored`` (a manifest's or a record's ``parts``) that the
    tree's manifest of ``task`` (or ``now``) moved, less the moves that
    ``stamps`` accepts: proven, or listed, on the integration branch. On main
    and in a release this is every moved part, as :func:`changes` gives. For a
    reader of numbers (``numbers``) only a proven move is taken: a listed one
    changed what the numbers were recorded on."""
    from target_gym import stamps

    take = stamps.proven if numbers else stamps.accepted
    now = manifest(task)["parts"] if now is None else now
    return [
        part
        for part in stored
        if not take(task, f"v1.{part}", stored[part], now.get(part))
    ]


class NotReady(RuntimeError):
    """A scored task whose record does not show items 4 and 5 (:func:`ready`)."""


def freeze(
    task: str,
    root: pathlib.Path = MANIFESTS,
    commit: str | None = None,
    records: pathlib.Path = RECORDS,
    retire_after: str | None = None,
):
    """Write the manifest of ``task``'s next version: version 1 for a task not
    yet frozen. A frozen task is frozen again only with ``retire_after``, the
    release (``"0.9"``) that keeps running the version this one retires, and
    only when its tree moved. A task whose frozen reference no longer describes
    its plant or its expert is refused (``reference.StaleReference``): freeze
    the reference first. So is a scored task its record does not show ready
    (:func:`ready`, ``NotReady``)."""
    from target_gym import charter, reference

    root = pathlib.Path(root)
    current = max(_versions(root).get(task, {0: None}))
    nxt = f"{task}-v{current + 1}"
    if current and retire_after is None:
        raise FileExistsError(
            f"{task} is frozen as {gym_id(task, current)}; a change to it is "
            f"frozen as {nxt} with the release that keeps running "
            f"{task}-v{current} (scripts/freeze_v1.py {task} --next-version; "
            f"docs/task-protocol.md, item 9)"
        )
    if not current and retire_after is not None:
        raise ValueError(f"{task} is not frozen: it has no version to retire")
    if current and not changes(task, root):
        raise FileExistsError(
            f"{task} still matches {gym_id(task, current)}: nothing to freeze as {nxt}"
        )
    if reference.load(task) is not None:
        reference.build(task)
    entry = manifest(task)
    entry["id"] = gym_id(task, current + 1)
    if current:
        entry["retires"] = {"id": gym_id(task, current), "after": retire_after}
    if charter.status(task) == charter.SCORED:
        missing = ready(record(task, records), entry["parts"])
        if missing:
            raise NotReady(f"{task} is not ready to freeze: {'; '.join(missing)}")
    entry["frozen"] = _dt.date.today().isoformat()
    entry["commit"] = commit
    root.mkdir(parents=True, exist_ok=True)
    out = path(task, current + 1, root)
    out.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    return entry


def _check(task: str, root) -> None:
    """Refuse frozen ``task`` when a part moved, unless the move is accepted
    (``stamps``: proven, or listed, on the integration branch)."""
    if task not in frozen(root):
        raise KeyError(f"{task} is not frozen; these are: {sorted(frozen(root))}")
    moved = unaccepted(task, frozen(root)[task]["parts"])
    if moved:
        current = max(_versions(root)[task])
        raise FrozenTaskChanged(
            f"{gym_id(task, current)} no longer matches its manifest: "
            f"{', '.join(moved)} changed. A frozen version never changes; "
            f"freeze the change as {task}-v{current + 1} "
            f"(scripts/freeze_v1.py {task} --next-version)."
        )


def make(task: str, scenario: str | None = None, render_mode=None, root=MANIFESTS):
    """Frozen ``task`` as a Gymnasium environment, on the episode its score
    runs in ``scenario`` (the heaviest by default): the reference's
    configuration of it on a scored task, a task scored on runs on its run."""
    from target_gym import api, charter, reference, registry, scenarios, scoring_runs
    from target_gym.wrapper import GymnasiumEnv

    _check(task, root)
    names = scenario_names(task)
    scenario = next(iter(names)) if scenario is None else scenario
    if scenario not in names:
        raise KeyError(f"{task} is scored on {list(names)}, not {scenario!r}")
    if task in scoring_runs.PROTOCOLS:
        env, params = scoring_runs.stream(task, scenario)
        return GymnasiumEnv(env, params, render_mode=render_mode)
    spec = registry.get(task)
    frozen_reference = reference.load(task)
    if charter.status(task) == charter.SCORED and frozen_reference is not None:
        # Reference.params: the scenario with the changes its line runs on.
        changed = reference.changes(frozen_reference)
        params = api.make(task, scenario=scenario, **changed)[1]
    else:
        suite = {s.name: s for s in scenarios.suite(spec)}
        params = scenarios.params_for(spec, suite[scenario])
    return GymnasiumEnv(spec.make_env(), params, render_mode=render_mode)


def _retired(retired: str, current: str, after: str | None, **_):
    """The entry point of a retired ID: it raises :class:`TaskRetired`."""
    runs = (
        f"target-gym {after}.x still runs it (pip install 'target-gym=={after}.*')"
        if after
        else "an earlier target-gym release still runs it"
    )
    raise TaskRetired(f"{retired} is retired: {current} replaced it, and {runs}.")


def register(root: pathlib.Path = MANIFESTS) -> list[str]:
    """Register every frozen task with Gymnasium, at its current version and at
    each retired one; returns the IDs. An ID already registered is left as it
    is."""
    versions = _versions(root)
    if not versions:
        return []
    import gymnasium

    ids = []
    for task, by_version in versions.items():
        latest = max(by_version)
        for n in sorted(by_version):
            ids.append(gym_id(task, n))
            if ids[-1] in gymnasium.registry:
                continue
            if n == latest:
                entry, kwargs = make, {"task": task, "root": str(root)}
            else:
                after = by_version.get(n + 1, {}).get("retires", {}).get("after")
                current = gym_id(task, latest)
                entry = _retired
                kwargs = {"retired": ids[-1], "current": current, "after": after}
            gymnasium.register(id=ids[-1], entry_point=entry, kwargs=kwargs)
    return ids
