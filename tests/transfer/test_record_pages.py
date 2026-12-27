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
KNOWN_STALE: dict[str, list[str]] = {
    task: sorted(
        _STALE_BEFORE_V2.get(task, [])
        # Records before v2 store no environment version (``env``).
        + ["env", "operators"]
        + (["catalogue"] if task in _V2_CATALOGUES else [])
        # The frozen reference now names unstable_cstr-v8 (same fingerprint);
        # the record ran against the v7 file.
        + (["reference"] if task == "unstable_cstr" else [])
    )
    for task in report.tasks()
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
    # wind_turbine's seed set: each gap's and each value's spread over seeds.
    wind = report.load("wind_turbine")
    base = wind["design"]["reference"]["mean"]
    plants = [
        p
        for levels in wind["splits"].values()
        for line in levels.values()
        for p in line["reference"]["plants"]
    ]
    gaps = [100 * p["gap"]["sample_se"] / base for p in plants]
    values = [100 * p["value"]["sample_se"] / base for p in plants]
    quoted = re.search(
        r"`sample_se` is ([\d.]+) to ([\d.]+) % of the design value, under 1 % on "
        r"(\d+) of the (\d+) plants, while a value's is ([\d.]+) to ([\d.]+) %",
        text,
    )
    assert quoted.groups() == (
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
