"""``scripts/record_transfer.py`` on tasks the lens program records.

Contract (pilot, lens program Rulings revised, items 2 and 3, 2026-12-07):

- with no v1 record, a record runs the reference, and adds the shipped expert
  as its own line only when the reference is not the expert (its rung is not
  ``"expert"``); the merged record leaves out ``v1_parts``;
- ``--method auto`` works where the task's AUTO picks a refined method
  (``rqmc+anti``, ``rqmc+kl``): each plant's gap is paired with the design on
  the same points, so per scenario the gap is the plant's value less the
  design's (a difference of means over common episodes);
- a merged record names the transfer parts it was run on (catalogue, hidden
  plants, frozen reference), so ``transfer.report.stale`` can tell when the
  tree moves past it, and refuses parts run on different settings (audit
  items s2r-23 and s2r-19, 2026-12-25).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The script, its data folder holding the package data but no v1 records."""
    spec = importlib.util.spec_from_file_location(
        "record_transfer", ROOT / "scripts" / "record_transfer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "v1_records").mkdir()
    monkeypatch.setattr(mod, "DATA", tmp_path)
    return mod


@pytest.mark.parametrize("task, expert", [("cstr", True), ("reactor", False)])
def test_with_no_v1_record_the_expert_is_a_line_unless_it_is_the_reference(
    script, task, expert
):
    # cstr's reference is a frozen PI rung; the reactor's is its shipped expert.
    assert ("expert" in script.lines(task, nulls=False)) == expert
    assert "reference" in script.lines(task, nulls=False)


def _part(task):
    plant = {
        "index": 0,
        "value": {"mean": 2.0, "se": 0.1, "trip_rate": 0.0, "episodes": 8},
        "gap": {"mean": 1.0, "se": 0.05, "trip_rate": 0.0, "episodes": 8},
    }
    line = {"design": {"mean": 1.0, "se": 0.1, "trip_rate": 0.0}, "plants": [plant]}
    return {
        "task": task, "split": "dev", "level": 1, "method": "mc", "episodes": 8,
        "replicates": 8, "seed": 0, "lines": {"reference": line},
    }  # fmt: skip


def test_with_no_v1_record_the_merged_record_has_no_v1_parts(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "cstr__dev_1.json").write_text(json.dumps(_part("cstr")))
    script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    record = json.loads((tmp_path / "transfer" / "cstr.json").read_text())
    assert "v1_parts" not in record
    assert record["splits"]["dev"]["1"]["reference"]["gap_median"] == 1.0


def test_the_merged_record_names_the_transfer_parts_it_was_run_on(script, tmp_path):
    from target_gym.transfer import report

    parts = tmp_path / "parts"
    parts.mkdir()
    # four_tank: an Extra task with no v1 manifest, so only transfer parts count
    (parts / "four_tank__dev_1.json").write_text(json.dumps(_part("four_tank")))
    script.merge(argparse.Namespace(task="four_tank", parts=str(parts)))
    record = json.loads((tmp_path / "transfer" / "four_tank.json").read_text())
    assert record["transfer_parts"] == report.parts("four_tank")
    assert report.stale("four_tank", record) == []


def test_merge_refuses_parts_run_on_different_settings(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    first, second = _part("cstr"), {**_part("cstr"), "level": 2, "episodes": 16}
    (parts / "cstr__dev_1.json").write_text(json.dumps(first))
    (parts / "cstr__dev_2.json").write_text(json.dumps(second))
    with pytest.raises(SystemExit, match="different settings"):
        script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    assert not (tmp_path / "transfer" / "cstr.json").exists()


@pytest.mark.medium
def test_auto_records_a_task_whose_auto_is_a_refined_method(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "record_transfer", ROOT / "scripts" / "record_transfer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = argparse.Namespace(
        task="hvac", split="dev", level=1, method="auto", episodes=16,
        replicates=8, seed=0, out=str(tmp_path), lines="reference", tag="",
    )  # fmt: skip
    mod.run(args)
    part = json.loads((tmp_path / "hvac__dev_1.json").read_text())
    line = part["lines"]["reference"]
    assert len(line["plants"]) == 8
    for p in line["plants"]:
        for s, d in line["design"]["scenarios"].items():
            v, g = p["value"]["scenarios"][s]["mean"], p["gap"]["scenarios"][s]["mean"]
            # float32 sums over 16 episodes of up to ~3 000 steps each
            assert g == pytest.approx(v - d["mean"], rel=1e-4, abs=1e-6)
