"""The scored suite, the charter's flagship (docs/proposals/task-charter.md,
Words and J5).

Contract, from the owner's decisions of 2026-11-24 and not from the code:

- the scored suite is the tasks of ``ORDER`` below, stated in one place
  (``charter.FLAGSHIP``, also ``tg.FLAGSHIP``): the first suite of
  2026-11-24 less compressor_surge and ph_neutralization, parked on 2026-11-28,
  which left it when the v1 records replaced the charter's (owner, picker
  2026-11-29, "v1 records replace them"), with wind_turbine, which joined under
  the v1 task protocol (owner, picker 2026-11-30), and with distillation, which
  joined once its observation-only MPC beat the frozen cascade with an interval
  above zero (owner, picker 2026-11-29). A task that joins later appends its
  name to ``ORDER`` with the owner's pick, so the list is stated here and not
  read off the code, and a task that drops out fails the test;
- every other task ships registered, not scored: it runs through ``tg.make``,
  its page says it is under review and its charter lines are not measured, it
  is out of the results and moves no radar spoke, and its records are not held
  current, so the records job goes green with only the scored tasks recorded;
- a scored task frozen as v1 is checked against its v1 record: its charter
  record, baseline rows and protocol row are kept and no longer held current,
  and the recorders leave them alone (2026-11-29);
- the results page has a charter-lines row for each scored task with a record:
  one with no charter record matching the tree has its row from its v1 record,
  when that record matches the tree, and the row says which record it came from
  (the pilot, 2026-12-07, once cement_kiln froze with only its v1 record);
- the results page opens on the scored suite's v1 results, one row per scored
  task linking its card: the room and each line's saving with its interval as
  the task's v1 record holds them, and the episodes each line tripped in
  (audit docs-ux-3, approved 2026-12-25);
- ``tg.list_envs()`` still gives every registered name;
- the old-format rows of the tasks outside the suite stay in the repository,
  and no page prints a number from them;
- the README shows the scored tasks in a table and the others by family;
- the capability radar is out of the docs for this release, with a line saying
  it returns when it is rebuilt on the saving over the reference; its code
  stays.

A task's status is one of four: scored (in the flagship), Extra (the
registry's reason, unchanged), fixture (``charter.FIXTURES``), or under review.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import pytest

import target_gym as tg
from target_gym import charter, registry, suite, v1

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

#: The scored tasks, in the order the README's table gives them: the owner's
#: choice of 2026-11-24, less the two tasks parked on 2026-11-28 (owner,
#: 2026-11-29), wind_turbine, which joined under the v1 task protocol (owner,
#: 2026-11-30), and distillation once its room cleared zero (owner, 2026-11-29).
#: A task that joins appends its name on a line of its own, with its pick.
ORDER = (
    "reactor",
    "hvac",
    "cstr",
    "wind_turbine",
    "distillation",
    "glass_furnace",
    "overhead_crane",
    "plane3d_racetrack",
    "plane",  # owner, 2026-12-07: its room cleared zero at half the bands
    "cement_kiln",
    # Scored in kg of polymer once its observation-only MPC beat the frozen
    # reference with an interval above zero (owner, 2026-12-06, "One more
    # search, else kg"; +83.0 % [+76.6, +89.1] on 4 seeds a scenario).
    "unstable_cstr",
)
SCORED = set(ORDER)
OTHERS = set(registry.REGISTRY) - SCORED
#: The scored tasks whose records are held current: those not frozen as v1.
HELD = SCORED - set(v1.frozen())


def _script(name: str):
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", ROOT / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _names(text: str) -> list[str]:
    """Every registered task name ``text`` writes in backticks, in order."""
    return [n for n in re.findall(r"`(\w+)`", text) if n in registry.REGISTRY]


# --- the list and the status ------------------------------------------------


def test_the_flagship_is_the_tasks_of_the_owners_decisions():
    assert charter.FLAGSHIP == ORDER
    assert tg.FLAGSHIP == charter.FLAGSHIP


def test_a_scored_task_is_registered_and_neither_extra_nor_a_fixture():
    for name in charter.FLAGSHIP:
        assert registry.get(name).extra is None, name
        assert name not in charter.FIXTURES, name


@pytest.mark.parametrize(
    "name, status",
    [
        ("reactor", "scored"),
        ("ph_neutralization", "under review"),
        ("compressor_surge", "under review"),
        # glass_furnace and cement_kiln joined under the v1 task protocol (owner,
        # pickers 2026-12-05 and 2026-12-06).
        ("glass_furnace", "scored"),
        ("cement_kiln", "scored"),
        ("plane3d_heading", "under review"),
        ("plane_energy", "extra"),
        ("four_tank", "extra"),
        ("battery", "extra"),
        ("first_order", "fixture"),
    ],
)
def test_a_task_has_the_status_its_place_gives_it(name, status):
    assert charter.status(name) == status


def test_every_task_has_one_status_and_only_the_flagship_is_scored():
    statuses = {name: charter.status(name) for name in registry.REGISTRY}
    assert set(statuses.values()) <= {"scored", "under review", "extra", "fixture"}
    assert {n for n, s in statuses.items() if s == "scored"} == SCORED


def test_an_unregistered_name_has_no_status():
    with pytest.raises(KeyError):
        charter.status("no_such_task")


# --- outside the suite a task still runs ------------------------------------


def test_list_envs_still_gives_every_registered_task():
    assert tg.list_envs() == registry.env_names()
    assert SCORED < set(tg.list_envs())


@pytest.mark.parametrize("name", ["plane", "four_tank", "first_order", "hvac"])
def test_a_task_of_any_status_is_made_the_same_way(name):
    env, params = tg.make(name)
    assert env is registry.get(name).make_env()
    assert int(params.max_steps_in_episode) > 0


# --- the pages --------------------------------------------------------------

STATUS_ROW = {
    "scored": "Scored",
    "under review": "Under review, not scored",
    "extra": "Extra, never scored",
    "fixture": "Test fixture, never scored",
}


def _page(name: str) -> str:
    return (DOCS / "environments" / f"{name}.md").read_text()


@pytest.mark.parametrize("name", sorted(registry.REGISTRY))
def test_a_task_page_states_its_status(name):
    row = re.search(r"^\| Status \| (.+) \|$", _page(name), re.MULTILINE)
    assert row, f"{name}: no Status row"
    assert row.group(1) == STATUS_ROW[charter.status(name)]


@pytest.mark.parametrize("name", sorted(registry.REGISTRY))
def test_a_page_says_under_review_and_not_measured_exactly_when_its_task_is(name):
    text = _page(name)
    noted = '!!! note "Under review"' in text
    assert noted == (charter.status(name) == "under review")
    if noted:
        note = text.split('!!! note "Under review"')[1].split("\n\n")[0]
        assert "not scored" in note and "not measured" in note


@pytest.mark.parametrize("name", sorted(OTHERS))
def test_a_page_outside_the_suite_prints_no_recorded_number(name):
    """Its records are not held current, so none of their numbers is shown:
    neither the recorded returns nor a charter line."""
    text = _page(name)
    baselines = text.split("\n## Baselines\n")[1].split("\n## ")[0]
    assert baselines.strip().startswith("Not measured")
    assert "| PID |" not in text and "Recorded over" not in text
    assert "\n## Reference and ceiling\n" not in text


#: A v1 record's lines, as its card and its page name them.
V1_LINES = [
    "Doing nothing (actuators held)",
    "Expert (the frozen reference)",
    "MPC on the observation",
    "PPO, 30 runs",
    "SAC, 30 runs",
]


@pytest.mark.parametrize("name", sorted(SCORED))
def test_a_scored_page_shows_its_recorded_lines(name):
    """Charter J3: the best null policy, the reference, the MPC and the
    ceiling, each with its cost or "not measured". A task frozen as v1 shows
    its v1 record's five lines instead, in its Baselines, with a link to its
    card (owner, 2026-12-09)."""
    text = _page(name)
    if "\n## Reference and ceiling\n" not in text:
        section = text.split("\n## Baselines\n")[1].split("\n## ")[0]
        assert [row["Baseline"] for row in _table(section)] == V1_LINES
        assert f"(../cards/{name}.md)" in section
        return
    section = text.split("\n## Reference and ceiling\n")[1].split("\n## ")[0]
    lines = re.findall(r"^\| (\w[\w ]*?) \|", section, re.MULTILINE)
    assert lines[1:] == ["Best null policy", "Reference", "MPC", "Ceiling"]


def test_a_scored_page_says_not_measured_for_an_mpc_line_its_record_lacks(monkeypatch):
    """The owner, 2026-11-24: a scored task's MPC line may read "not measured"
    in this release. The page then says so with the record's reason, and still
    gives the other three lines and the room: the reference costs 2 per step
    and the ceiling 1, so the room is 2."""
    weights = {"normal": 1.0}

    def line(cost):
        return charter.line({"normal": {"costs": [cost, cost], "trips": 0}}, weights)

    record = {
        "weights": weights,
        "nulls": {"lines": {"hold": line(8.0)}},
        "reference": {"line": line(2.0)},
        "mpc": {"line": charter.NOT_MEASURED, "why": "the task ships no oracle"},
        "ceiling": {"line": line(1.0)},
    }
    # The page generator imports the reference generator beside it.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    section = _script("generate_env_pages").charter_section(record)
    rows = {row["Line"]: row["Cost per step"] for row in _table(section)}
    assert rows == {
        "Best null policy": "8",
        "Reference": "2",
        "MPC": "not measured",
        "Ceiling": "1",
    }
    assert "the task ships no oracle" in section
    assert "is 2." in section


@pytest.mark.parametrize("not_held", [["feed_buildup"], []])
def test_a_scored_page_says_which_scenarios_its_reference_does_not_hold(
    monkeypatch, not_held
):
    """The shared null margin (2026-11-27): the page lists the scenarios where a
    null beats the reference by under 1 % in the sweep, from the record's J2, and
    says nothing of the kind where there are none."""
    weights = {"normal": 1.0}
    line = charter.line({"normal": {"costs": [2.0, 2.0], "trips": 0}}, weights)
    record = {
        "task": "cstr",
        "weights": weights,
        "reference": {"line": line},
        "j2": {"sweep_not_held": not_held},
    }
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    section = _script("generate_env_pages").charter_section(record)
    assert ("not held" in section) == bool(not_held)
    for scenario in not_held:
        assert f"`{scenario}` is not held" in section
        assert "under 1 %" in section


def _table(text: str) -> list[dict]:
    """Every row of every Markdown table in ``text``, keyed by its header."""
    rows, header = [], None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif not set(cells[0]) <= set("-: "):
            rows.append(dict(zip(header, cells)))
    return rows


def test_the_environment_reference_gives_each_task_its_status():
    text = (DOCS / "environments.md").read_text()
    shown = {
        row["Environment"].strip("`"): row["Status"]
        for row in _table(text)
        if "Status" in row
    }
    assert shown == {n: STATUS_ROW[charter.status(n)] for n in registry.REGISTRY}
    intro = text.split("\n## ")[0]
    assert set(_names(intro.split("scored")[1].split(".")[0])) == SCORED


def test_the_readme_shows_the_scored_tasks_in_a_table_and_the_others_by_family():
    section = (ROOT / "README.md").read_text().split("\n## Environments\n")[1]
    section = section.split("\n## ")[0]
    scored, others = section.split("\n### Registered, not scored\n")
    scored = scored.split("\n### The scored suite\n")[1]
    assert [_names(row["Task"])[0] for row in _table(scored)] == list(charter.FLAGSHIP)
    families = _table(others)
    assert {row["Family"].strip("*") for row in families} <= set(
        registry.GROUPS.values()
    )
    listed = [n for row in families for n in _names(row["Tasks"])]
    assert sorted(listed) == sorted(OTHERS)


def test_the_docs_home_names_the_scored_tasks():
    blocks = (DOCS / "index.md").read_text().split("\n\n")
    (block,) = [b for b in blocks if "are scored" in b]
    assert set(_names(block)) == SCORED


# --- the results page and the radar -----------------------------------------


@pytest.fixture(scope="module")
def results():
    return _script("generate_baseline_table")


@pytest.fixture
def as_if_current(monkeypatch):
    """Every record read as current. The pages publish only rows that match
    the tree (owner, 2026-11-25), so between a plant change and its re-record
    they may publish none; the scored-only rule is checked apart from that."""
    from target_gym import records

    monkeypatch.setattr(records, "current_parts", lambda row, fps: dict(row))
    monkeypatch.setattr(charter, "stale_parts", lambda record, current: [])


def test_the_results_page_has_a_row_for_scored_tasks_only(results, as_if_current):
    page = results.outputs()[results.PAGE]
    body, unscored = page.split("\n## Not scored\n")
    linked = set(re.findall(r"^\| \[`(\w+)`\]\(environments/", body, re.MULTILINE))
    plain = {row["task"] for row in _table(body) if "task" in row}
    assert linked and linked <= SCORED
    assert plain == SCORED
    assert set(_names(unscored)) == OTHERS


_PERCENT = re.compile(r"([-+][\d,]+\.\d) %")


def _suite_section(page: str) -> tuple[dict, dict]:
    """The results page's suite tables, savings and trips, by task: each row's
    cells after the task."""
    section = page.split("\n## The scored suite\n")[1].split("\n## ")[0]
    savings, trips = section.split("\nThe episodes in which")
    row = re.compile(r"^\| \[`(\w+)`\]\(cards/(\w+)\.md\) \| (.*) \|$", re.M)

    def cells(text):
        out = {}
        for task, card, rest in row.findall(text):
            assert card == task and (DOCS / "cards" / f"{card}.md").is_file()
            out[task] = [c.strip() for c in rest.split(" | ")]
        return out

    return cells(savings), cells(trips)


def test_the_results_page_opens_on_each_scored_tasks_v1_savings(results):
    from target_gym import scorecard

    savings, trips = _suite_section(results.outputs()[results.PAGE])
    assert set(savings) == set(trips) == SCORED
    for task, (room, *lines) in savings.items():
        rec = v1.record(task)
        printed = [float(x.replace(",", "")) for x in _PERCENT.findall(room)]
        assert printed == pytest.approx([100 * scorecard.lines(task)["room"]], abs=0.05)
        for key, cell in zip(("nothing", "mpc", "ppo", "sac"), lines, strict=True):
            line = rec["lines"][key]
            want = [100 * line["saving"], *(100 * x for x in line["saving_ci"])]
            got = [float(x.replace(",", "")) for x in _PERCENT.findall(cell)]
            assert got == pytest.approx(want, abs=0.05), (task, key, cell)
    # Hand-counted: plane's PPO tripped in 179 of 30 runs x 10 seeds x 9
    # scenarios (known-limits.md); cstr's PPO in 128 of 30 x 10 x 5 (its card);
    # plane-v2's and cstr-v2's counts (owner, 2026-12-31, "Approve both").
    # the reactor's PPO in 1,198 of 30 x 10 x 4.
    assert trips["plane"][2] == "179 of 2,700"
    assert trips["cstr"][2] == "128 of 1,500"
    assert trips["reactor"][2] == "1,198 of 1,200"


def _v1_line(J: float, trips: tuple[int, int], seeds=None) -> dict:
    """A v1 line of cost ``J`` a step whose two scenarios trip ``trips`` times,
    with its saving over a reference of 0.25 a step, as a v1 record holds it."""
    saving = 1 - J / 0.25
    rows = [
        {"scenario": s, "J_policy": J, "policy_trips": n, "saving": saving}
        for s, n in zip(("normal", "upset"), trips)
    ]
    line = {"J": J, "saving": saving, "saving_ci": [saving, saving], "scenarios": rows}
    return {**line, **({"seeds": seeds} if seeds else {})}


@pytest.fixture
def only_v1_records(tmp_path, monkeypatch):
    """No task has a charter record, and v1 records are read from a folder the
    test fills: ``write(task, parts)`` writes ``task``'s."""
    load, record = charter.load, v1.record
    empty, folder = tmp_path / "charter", tmp_path / "v1_records"
    folder.mkdir()
    monkeypatch.setattr(charter, "load", lambda task, root=empty: load(task, root))
    monkeypatch.setattr(v1, "record", lambda task, root=folder: record(task, root))

    def write(task: str, parts: dict) -> None:
        lines = {
            "nothing": _v1_line(12.5, (2, 1)),
            "expert": _v1_line(0.25, (0, 0)),
            "mpc": _v1_line(0.125, (0, 0), seeds=[200, 201, 202, 203]),
        }
        # The stand-in ran the tree's code: its code lines carry the tree's stamps.
        for line, stamp in v1.line_fingerprints(task).items():
            lines[line]["fingerprint"] = stamp
        rec = {"task": task, "parts": parts, "seeds": list(range(200, 210))}
        (folder / f"{task}.json").write_text(json.dumps({**rec, "lines": lines}))

    return write


def _charter_rows(page: str) -> dict[str, dict]:
    if "\n## Charter lines\n" not in page:
        return {}
    section = page.split("\n## Charter lines\n")[1].split("\n## ")[0]
    return {row["task"]: row for row in _table(section)}


def test_a_scored_task_with_only_a_v1_record_has_its_charter_row_from_it(
    results, only_v1_records
):
    # Doing nothing costs 12.5 a step and trips 2 + 1 times, the frozen expert
    # 0.25 and the MPC 0.125 on its four seeds, neither tripping. The record
    # holds no ceiling and no J2.
    only_v1_records("hvac", v1.manifest("hvac")["parts"])
    rows = _charter_rows(results.outputs()[results.PAGE])
    assert set(rows) == {"hvac"}
    row = rows["hvac"]
    assert row["record"].startswith("v1")
    assert "200 to 209" in row["record"] and "MPC 200 to 203" in row["record"]
    assert (row["best null"], row["reference"], row["MPC"]) == (
        "12.5 (3)",
        "0.25 (0)",
        "0.125 (0)",
    )
    assert row["ceiling"] == row["accepted (J2)"] == "—"


def test_a_v1_record_the_tree_has_moved_from_publishes_no_row(results, only_v1_records):
    # The pages publish only rows that match the tree (owner, 2026-11-25).
    parts = {**v1.manifest("hvac")["parts"], "plant": "another plant"}
    only_v1_records("hvac", parts)
    assert _charter_rows(results.outputs()[results.PAGE]) == {}


def test_the_readme_chart_draws_scored_tasks_only(results, as_if_current):
    svg = results.outputs()[results.IMAGES[False]]
    drawn = {n for n in registry.REGISTRY if f">{n}<" in svg}
    assert drawn and drawn <= SCORED


def test_a_task_outside_the_suite_moves_no_spoke():
    high = {"score": 0.9, "transient_ratio": 3.0, "oracle_transient_ratio": 3.0}
    tags = suite.CAPABILITIES["ph_neutralization"]
    assert tags
    profile = suite.profile({"ph_neutralization": high})
    for which in ("hold", "reach"):
        assert all(math.isnan(profile[which][axis]) for axis in tags)


def test_a_scored_task_moves_its_spokes():
    high = {"score": 0.9, "transient_ratio": 3.0, "oracle_transient_ratio": 3.0}
    tags = suite.CAPABILITIES["hvac"]
    assert tags
    profile = suite.profile({"hvac": high})
    for axis in tags:
        assert profile["hold"][axis] == pytest.approx(suite.radius(0.9))


def test_the_suite_runs_the_scored_tasks_by_default():
    default = inspect.signature(suite.run_suite).parameters["tasks"].default
    assert tuple(default) == charter.FLAGSHIP


def test_the_capability_radar_is_out_of_the_built_docs(results):
    """The owner, 2026-11-24: left out of this release. The page leaves the
    site and the chart is not built; the protocol page says when it returns."""
    config = (ROOT / "mkdocs.yml").read_text()
    excluded = config.split("exclude_docs:")[1].split("\nnav:")[0]
    assert "capability-profile.md" in excluded
    assert "capability-profile.md" not in config.split("\nnav:")[1]
    assert not [p for p in results.outputs() if "capability" in p]
    published = [ROOT / "README.md", *DOCS.glob("*.md"), *DOCS.glob("*/*.md")]
    linking = [
        p.name
        for p in published
        if p.name != "capability-profile.md" and "capability-profile" in p.read_text()
    ]
    assert not linking, linking
    protocol = " ".join((DOCS / "rl-protocol.md").read_text().split())
    assert "capability profile" in protocol
    assert "returns when it is rebuilt on the saving over the reference" in protocol


# --- the records ------------------------------------------------------------

#: The files whose tests are marked ``records`` and run over tasks
#: (``test_records_check.RECORD_CHECKS``).
RECORD_FILES = (
    "tests/certified/test_certified.py",
    "tests/test_reference.py",
    "tests/test_scorecard.py",
    "tests/test_v1_freeze.py",
)
#: A baseline row compares the PID with the MPC, so it exists only where both
#: ship. A scored task may ship no MPC in this release (owner, 2026-11-24).
WITH_MPC = {name for name in HELD if registry.get(name).has_mpc}


@pytest.mark.medium
def test_the_records_job_covers_the_scored_tasks_and_only_them():
    """What CI's ``records`` job collects: no case for a task outside the
    suite, and one per scored task not frozen as v1 wherever a record is held
    current."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "records"]
        + ["-n", "0", "-p", "no:randomly", *RECORD_FILES],
        capture_output=True,
        text=True,
        cwd=ROOT,
        # The records job runs unsharded, so its collection must too: a
        # ``TG_SHARD`` inherited from a sharded CI run would keep a third.
        env={
            **{k: v for k, v in os.environ.items() if k != "TG_SHARD"},
            "PYTHONPATH": str(ROOT / "src"),
        },
    )
    cases: dict[str, set[str]] = {}
    for test, ident in re.findall(r"::(\w+)\[([\w-]+)\]", out.stdout):
        # The task is the id's part that names a registered task ("cstr" in
        # "cstr-nothing"). A test parametrized over no task collects as one
        # skipped case, NOTSET, which names none.
        task = next((p for p in ident.split("-") if p in registry.REGISTRY), None)
        if task is not None:
            cases.setdefault(test, set()).add(task)
    assert out.returncode in (0, 5), out.stdout[-2000:] + out.stderr[-2000:]
    for test, tasks in cases.items():
        assert tasks <= SCORED, test


def test_the_stale_list_names_held_scored_tasks_only(capsys):
    """The ``re-record`` label records what ``stale_records.py list`` names:
    with ``--all``, every held row, stale or not; a frozen task's are not held."""
    import json

    assert _script("stale_records").main(["list", "--all"]) in (0, None)
    jobs = json.loads(capsys.readouterr().out)
    assert {job["env"] for job in jobs} == HELD


def test_the_charter_stale_report_covers_the_held_records_by_default(monkeypatch):
    monkeypatch.setattr(charter, "stale_parts", lambda record, current: ["any"])
    monkeypatch.setattr(charter, "current", lambda task: {})
    assert set(charter.stale_report()) == HELD


def test_a_recorder_run_without_names_records_the_scored_tasks():
    """The protocol scores every held scored task's PID; the baseline returns
    compare the PID with the MPC, so they cover the held scored tasks with both."""
    assert set(_script("evaluate_baselines").default_envs()) == HELD
    assert set(_script("record_baselines").default_envs()) == WITH_MPC
