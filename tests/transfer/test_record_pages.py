"""The transfer records and the pages that print them.

Contract (audit items s2r-1, s2r-10, s2r-23 and s2r-24, 2026-12-25):

- every catalogue page whose task has a record prints the record's figures,
  generated from it (``transfer.report.section``), so a page cannot drift
  from its record;
- the numbers ``docs/transfer-track.md`` quotes from the records are the
  records';
- a catalogue page's entries table gives each entry's bound at levels 1 to
  3, marked ± when the entry takes either sign, and a range as the share of
  the way it moves;
- a record names the transfer parts it was run on (``transfer_parts``), and
  the tree still has them, apart from the records listed as stale below with
  why; a frozen task's record names its v1 manifest's parts.
"""

import json
import math
import pathlib
import re

import pytest

from target_gym.transfer import catalogue, report
from target_gym.transfer.report import share

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "transfer"
#: Records the tree no longer matches, each with the parts that moved; they
#: wait for a re-record on bob.
_STALE_BEFORE_V2: dict[str, list[str]] = {
    # 7d59cda1 and 5c1132ec: the hot-meal kiln's line-out march now runs as one
    # compiled executable. Meant to give the same plant; a re-record shows it.
    "cement_kiln": ["hidden"],
}
#: Transfer v2 (audit s2r-2, s2r-3, s2r-11 to s2r-13, s2r-18, s2r-20,
#: 2026-12-25): the shared operators changed (actuators on the clipped
#: command, the two-valve dead band, the sensor response, integer fields), so
#: every record ran on the old ones, and these catalogues changed besides.
_V2_CATALOGUES = (
    "compressor_surge", "cstr", "glass_furnace", "overhead_crane", "plane",
    "plane3d_circle", "plane3d_figure8", "plane3d_heading", "plane3d_racetrack",
    "plane_energy", "plane_sine", "reactor", "unstable_cstr",
)  # fmt: skip
#: Tasks re-recorded on the v2 operators (wave 1, as of 2083a46d): every part
#: current (owner, "(f) yes", 2026-12-27). Later waves add their names.
_V2_RECORDED = (
    "battery", "boiler_drum", "four_tank", "glass_furnace", "overhead_crane",
    "reactor", "wind_turbine",
)  # fmt: skip
#: Tasks whose frozen reference moved after their record ran (owner,
#: "Approve the edit", 2026-12-31): the five v2 process references re-frozen
#: in a1190af5, cement_kiln-v7's in d1d64529, plane's and plane3d_racetrack's
#: in f49ac4c3, and hvac-v7's ladder reference in 8579dcba. The records stay
#: as run and wait for their v2 re-records.
#: PR 497 re-froze the seven aircraft-family expert references on their new
#: plants and experts (owner, "Approve the edit", 2027-01-02); records re-made
#: at the gate to main.
_REFERENCE_REFROZEN = (
    "cement_kiln", "compressor_surge", "cstr", "distillation", "hvac",
    "ph_neutralization", "plane", "plane3d_racetrack", "unstable_cstr",
    "patrol", "patrol_range_bearing", "plane_energy", "plane_sine",
    "plane3d_circle", "plane3d_figure8", "plane3d_heading",
)  # fmt: skip
KNOWN_STALE: dict[str, list[str]] = {
    task: sorted(
        _STALE_BEFORE_V2.get(task, [])
        # Records before v2 store no environment version (``env``).
        + ["env", "operators"]
        # Records before round 4 store no expert or MPC line part (owner,
        # "Approve both", re-audit round 4, edit (d)); filled as of each
        # record's commit, both read stale until the v2 re-records.
        + ["expert", "mpc"]
        + (["catalogue"] if task in _V2_CATALOGUES else [])
        # unstable_cstr's frozen reference now names v8 (same fingerprint);
        # its record ran against the v7 file. The others: _REFERENCE_REFROZEN.
        + (["reference"] if task in _REFERENCE_REFROZEN else [])
    )
    for task in report.tasks()
    if task not in _V2_RECORDED
}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


@pytest.mark.parametrize("page", sorted(PAGES.glob("*.md")), ids=lambda p: p.stem)
def test_each_entries_table_gives_the_catalogues_magnitudes(page):
    text = page.read_text()
    header = _cells(re.search(r"^\| Entry \|.*$", text, re.M).group(0))
    entries = {e.name: e for e in catalogue(page.stem)}
    for line in re.findall(r"^\| `\w+` \|.*$", text, re.M):
        row = dict(zip(header, _cells(line)))
        e = entries[row["Entry"].strip("`")]
        for level in (1, 2, 3):
            cell = row[f"Level {level}"]
            if e.op == "range":
                assert (
                    cell == ("1/3 of the way", "2/3 of the way", "the range")[level - 1]
                ), (e.name, level)
                continue
            assert cell.startswith("±") == e.signed, (e.name, level, cell)
            # the bound rounded to the significant digits the cell shows
            number = cell.lstrip("±").replace(" ", "").replace(",", "")
            digits = len(re.split("[eE]", number)[0].replace(".", "").lstrip("0"))
            rounded = float(f"{e.magnitude[level]:.{digits - 1}e}")
            assert math.isclose(float(number), rounded, rel_tol=1e-9), (
                e.name,
                level,
                cell,
            )


@pytest.mark.records
@pytest.mark.parametrize("task", report.tasks())
def test_each_catalogue_page_prints_its_record(task):
    page = (PAGES / f"{task}.md").read_text()
    assert report.section(task) in page, (
        f"docs/transfer/{task}.md does not print data/transfer/{task}.json: "
        "run python scripts/record_transfer.py pages"
    )


#: The generated section's sentence naming the lines run on fewer plants.
DEV_ONLY = "Run on the level 1 dev plants only:"


@pytest.mark.records
@pytest.mark.parametrize("task", report.tasks())
def test_the_lines_a_page_names_are_its_records(task):
    # The section names each line the record holds, and as run on the level 1
    # dev plants only exactly those no other split and level holds: battery
    # and three plane3d records have no `nothing` line, so naming it there
    # names a line the record lacks.
    splits = report.load(task)["splits"]
    dev1 = set(splits["dev"]["1"])
    others = [lines for s in splits for lv, lines in splits[s].items()
              if (s, lv) != ("dev", "1")]  # fmt: skip
    elsewhere = set().union(*others)
    [line] = [x for x in report.section(task).splitlines() if x.startswith("Lines in")]
    assert set(re.findall(r"`([^`]+)`", line)) <= dev1
    head, _, only = line.partition(DEV_ONLY)
    assert set(re.findall(r"`([^`]+)`", head)) == dev1
    assert set(re.findall(r"`([^`]+)`", only)) == dev1 - elsewhere


@pytest.mark.records
def test_the_track_page_quotes_its_records():
    text = (ROOT / "docs" / "transfer-track.md").read_text()
    text = re.sub(r"\s+", " ", text)
    # The reactor's held-out class: its test plants at level 3.
    reactor = report.load("reactor")
    base = reactor["design"]["reference"]["mean"]
    test3 = reactor["splits"]["test"]["3"]["reference"]
    quoted = re.search(
        r"median gap is (\S+ %) at level 3, and (\S+ %) on the worst", text
    )
    assert quoted.groups() == (
        share(test3["gap_median"] / base),
        share(test3["gap_worst"] / base),
    )
    # wind_turbine's record on MC (owner, "(g) replace", 2026-12-27): the
    # method, episode count and spreads the bullet quotes are the record's.
    wind = report.load("wind_turbine")
    base = wind["design"]["reference"]["mean"]
    plants = [
        p
        for levels in wind["splits"].values()
        for line in levels.values()
        for p in line["reference"]["plants"]
    ]
    gaps = [100 * p["gap"]["se"] / base for p in plants]
    values = [100 * p["value"]["se"] / base for p in plants]
    quoted = re.search(
        r"picks plain Monte Carlo for each of wind_turbine's (\d+) scenarios, .*? "
        r"with (\d+) episodes a scenario\. A gap's standard error is ([\d.]+) to "
        r"([\d.]+) % of the design value, under 1 % on (\d+) of the (\d+) "
        r"plants, while a value's is ([\d.]+) to ([\d.]+) %",
        text,
    )
    assert set(wind["methods"].values()) == {"mc"}
    assert quoted.groups() == (
        str(len(wind["methods"])),
        str(wind["episodes"]),
        f"{min(gaps):.2f}",
        f"{max(gaps):.2f}",
        str(sum(g < 1 for g in gaps)),
        str(len(gaps)),
        f"{min(values):.1f}",
        f"{max(values):.1f}",
    )


@pytest.mark.records
@pytest.mark.parametrize("task", report.tasks())
def test_each_record_matches_the_tree_it_describes(task):
    assert report.stale(task) == KNOWN_STALE.get(task, [])


@pytest.mark.records
@pytest.mark.parametrize("task", report.tasks())
def test_a_frozen_tasks_record_names_its_manifests_parts(task):
    manifest = ROOT / "src" / "target_gym" / "data" / "v1" / f"{task}.json"
    record = report.load(task)
    if not manifest.is_file():
        assert "v1_parts" not in record
        return
    assert record["v1_parts"] == json.loads(manifest.read_text())["parts"]


@pytest.mark.records
def test_unstable_cstrs_page_names_the_rows_where_the_worst_figure_saturates():
    # The ceiling is the constant 0 demand's cost: the reactor goes cold and
    # every second is off grade. A worst plant within 0.1 % of that cost has
    # nothing left to lose, so its gap cannot rank (audit s2r-14).
    record = report.load("unstable_cstr")
    ceiling = record["design"]["null: constant 0.0"]["mean"]
    worst = {
        (split, level): record["splits"][split][level]["reference"]["worst"] / ceiling
        for split in ("dev", "test")
        for level in ("1", "2", "3")
    }
    saturated = sorted(cell for cell, share in worst.items() if share > 0.999)
    text = re.sub(r"\s+", " ", (PAGES / "unstable_cstr.md").read_text())
    assert saturated == [("dev", "3"), ("test", "2"), ("test", "3")]
    shares = {f"{100 * worst[cell]:.1f}" for cell in saturated}
    assert shares == {"99.9"}
    assert (
        "At dev level 3 and test levels 2 and 3 the worst plant is off grade "
        "99.9 % of the time"
    ) in text


@pytest.mark.records
def test_unstable_cstrs_off_grade_figures_are_its_records():
    # Off grade is a share of the design production: the constant 0 demand
    # lets the reactor go cold, so it loses that production every step.
    record = report.load("unstable_cstr")
    production = record["design"]["null: constant 0.0"]["mean"]
    text = (PAGES / "unstable_cstr.md").read_text()
    for split in ("dev", "test"):
        for level in ("1", "2", "3"):
            median = record["splits"][split][level]["reference"]["median"]
            row = f"| {split} | {level} | {100 * median / production:.1f} % |"
            assert row in text, row
    level3 = {
        split: sorted(
            p["value"]["mean"] / production
            for p in record["splits"][split]["3"]["reference"]["plants"]
            if p["value"]["mean"] > 0.9 * production
        )
        for split in ("dev", "test")
    }
    quoted = re.search(
        r"leave (\w+) of the eight plants off grade more than 90 % of the time on "
        r"each split \((\d+) to (\d+) % of the time on dev, (\d+) to (\d+) % on "
        r"test\)",
        re.sub(r"\s+", " ", text),
    )
    assert quoted.groups() == (
        "five" if len(level3["dev"]) == len(level3["test"]) == 5 else "?",
        *(
            f"{100 * x:.0f}"
            for split in ("dev", "test")
            for x in (level3[split][0], level3[split][-1])
        ),
    )


# Re-audit round 4, item 2. Contract: a record's parts fix the lines a claim
# is about: ``expert`` digests the task's expert code (its package's experts
# modules and ``target_gym.experts``) and stored gains, ``mpc`` the
# observation-only MPC's code; an edit to the plant's physics (``env.py``) or
# to another task's expert moves neither.
def _read_with(path, text):
    def read(p):
        if p == path:
            return text
        file = report.SRC / p
        return file.read_text() if file.is_file() else None

    return read


def test_the_expert_part_moves_with_the_experts_code_and_gains_only():
    base = report.expert_digest("four_tank", report._read)
    own = "target_gym/pc_gym/four_tank/experts.py"
    edited = report._read(own) + "\nRETUNED = 1\n"
    assert report.expert_digest("four_tank", _read_with(own, edited)) != base
    physics = "target_gym/pc_gym/four_tank/env.py"
    moved = report._read(physics) + "\nX = 1\n"
    assert report.expert_digest("four_tank", _read_with(physics, moved)) == base
    other = "target_gym/boiler_drum/experts.py"
    assert report.expert_digest("four_tank", _read_with(other, "Y = 1\n")) == base
    gains = json.loads(report._read("target_gym/data/pid_gains.json"))
    gains["four_tank"] = {"retuned": True}
    assert (
        report.expert_digest(
            "four_tank", _read_with("target_gym/data/pid_gains.json", json.dumps(gains))
        )
        != base
    )


def test_the_mpc_part_moves_with_the_mpc_code():
    base = report.mpc_digest("glass_furnace", report._read, report._read_script)
    mpc = "target_gym/experts/mpc.py"
    edited = report._read(mpc) + "\nHORIZON = 9\n"
    assert report.mpc_digest("glass_furnace", _read_with(mpc, edited),
                             report._read_script) != base  # fmt: skip


def test_a_tasks_parts_include_its_expert_and_mpc():
    assert {"expert", "mpc"} <= set(report.parts("four_tank"))


# Contract: the ``nothing`` line holds the env's initial action, so a page
# whose env has none (battery) says why the line is absent, and a page whose
# env has one says nothing of it.
def test_a_page_says_why_it_has_no_nothing_line():
    assert "has no `nothing` line" in report.section("battery")
    assert "has no `nothing` line" not in report.section("boiler_drum")


# The owner's pick, 2026-12-28 ("Narrow it"): the ``mpc`` part takes from
# ``scripts/record_v1.py`` only the functions the MPC line runs (``mpc``,
# ``_builder``, ``scenario_params``), so an edit to the v1 record machinery
# stales no transfer record, and an edit to one of those functions does.
_SCRIPT = "scripts/record_v1.py"


def _script_with(edit):
    def read_script(path):
        text = report._read_script(path)
        return edit(text) if path == _SCRIPT else text

    return read_script


def _mpc(read_script):
    return report.mpc_digest("glass_furnace", report._read, read_script)


def test_the_mpc_part_ignores_the_v1_record_machinery():
    base = _mpc(report._read_script)
    edited = _script_with(lambda t: t + "\n\ndef record_more():\n    return 1\n")
    assert _mpc(edited) == base
    moved = _script_with(lambda t: t.replace("KEPT = (", "KEPT = ('extra', ", 1))
    assert _mpc(moved) == base


def test_the_mpc_part_moves_with_the_functions_the_mpc_line_runs():
    base = _mpc(report._read_script)
    for name in ("mpc", "_builder", "scenario_params"):
        head = f"def {name}(task"
        bump = _script_with(lambda t, h=head: t.replace(h, f"{h}_name", 1))
        assert _mpc(bump) != base, name


def test_the_functions_the_mpc_line_runs_reach_no_unlisted_script_name():
    """A helper or constant of record_v1.py that the listed functions read
    must be listed too, or an edit to it would move no stamp."""
    import ast

    tree = ast.parse(report._read_script(_SCRIPT))
    defined = {
        target.id if isinstance(target, ast.Name) else node.name
        for node in tree.body
        for target in (
            node.targets if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign)
            else [node] if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            else []
        )
        if isinstance(target, ast.Name) or target is node
    }  # fmt: skip
    listed = set(report.MPC_FUNCTIONS)
    assert listed <= defined
    reached = {
        n.id
        for node in tree.body
        if getattr(node, "name", None) in listed
        for n in ast.walk(node)
        if isinstance(n, ast.Name)
    }
    assert reached & defined <= listed
