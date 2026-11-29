"""The record command and the readiness it gives a freeze (task protocol, items
4 and 5).

Contract, from the protocol and the brief of 2026-11-28:

- a task is ready to freeze when its record holds every baseline (doing nothing,
  the expert, the observation-only MPC, PPO and SAC), recorded on the parts the
  tree has now, and the MPC or a learned agent beats the expert with an interval
  above zero; a freeze refuses a scored task that is not;
- ``tg.score`` takes one policy per scenario, for an MPC built on each
  scenario's model, and that is the same comparison as one policy everywhere;
- the record command scores each line with ``tg.score`` on the scoring seeds,
  and the expert beats doing nothing (item 6).

The end-to-end tests run on cstr, a scored task, against a stand-in reference,
the shipped expert frozen on today's plant into a temporary folder, so they do not
depend on the frozen reference being current. They ran on pH until pH left the
scored suite (owner, 2026-11-29).
"""

import importlib
import json
import pathlib
import sys

import pytest

import target_gym as tg
from target_gym import provenance, reference, v1
from target_gym.registry import REGISTRY

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
record_v1 = importlib.import_module("record_v1")

PARTS = {"plant": "a", "scoring": "b", "reference": "c"}


def _line(lo, hi):
    return {"saving": (lo + hi) / 2, "saving_ci": [lo, hi]}


def _complete(**overrides):
    lines = {line: _line(-0.1, 0.1) for line in v1.LINES}
    lines["mpc"] = _line(0.05, 0.2)
    lines.update(overrides)
    return {"parts": dict(PARTS), "lines": lines}


def test_a_complete_current_record_with_room_is_ready():
    assert v1.ready(_complete(), PARTS) == []


def test_room_from_a_learned_agent_counts():
    rec = _complete(mpc=_line(-0.1, 0.2), sac=_line(0.01, 0.3))
    assert v1.ready(rec, PARTS) == []


def test_an_interval_that_reaches_zero_is_no_room():
    rec = _complete(mpc=_line(0.0, 0.2))
    assert v1.ready(rec, PARTS) == [
        "no room: neither the MPC nor a learned agent beats the expert"
    ]


def test_a_missing_baseline_and_a_moved_part_keep_a_task_back():
    rec = _complete()
    del rec["lines"]["sac"]
    moved = {**PARTS, "plant": "z"}
    assert v1.ready(rec, moved) == [
        "plant changed since the record",
        "sac not recorded",
    ]


def test_a_task_with_no_record_is_not_ready():
    assert v1.ready(None, PARTS) == ["no v1 record: run scripts/record_v1.py"]


@pytest.fixture
def stand_in_reference(tmp_path, monkeypatch):
    """cstr's shipped expert as its reference, frozen on today's plant."""
    spec = REGISTRY["cstr"]
    frozen = {
        "task": "cstr",
        "kind": "expert",
        "rung": "expert",
        "params": {},
        "stamp": provenance.environment_fingerprint(spec),
        "expert": provenance.expert_fingerprint(spec),
        "format": 1,
    }
    folder = tmp_path / "reference"  # apart from any manifest a test writes
    reference.write("cstr", frozen, folder)
    build, load = reference.build, reference.load
    monkeypatch.setattr(reference, "build", lambda task, root=folder: build(task, root))
    monkeypatch.setattr(reference, "load", lambda task, root=folder: load(task, root))
    return folder


SEEDS = (200, 201)


@pytest.mark.medium
def test_one_policy_per_scenario_is_the_same_comparison(stand_in_reference):
    ref = tg.make_reference("cstr")
    one = tg.score("cstr", ref, seeds=SEEDS)
    each = tg.score(
        "cstr",
        {s: ref for s in tg.list_scenarios("cstr")},
        seeds=SEEDS,
    )
    assert each["scenarios"] == one["scenarios"]
    with pytest.raises(ValueError, match="policies for"):
        tg.score("cstr", {"normal": ref}, seeds=SEEDS)


@pytest.mark.medium
def test_the_record_scores_doing_nothing_and_the_expert(stand_in_reference, tmp_path):
    rec = record_v1.record(
        "cstr", ["nothing", "expert"], seeds=SEEDS, root=tmp_path / "rec"
    )
    nothing, expert = rec["lines"]["nothing"], rec["lines"]["expert"]
    assert expert["saving"] == 0.0 and expert["J"] == pytest.approx(
        expert["J_reference"]
    )
    assert nothing["read_state"] and nothing["J"] > expert["J"]  # item 6
    assert rec["parts"] == v1.manifest("cstr")["parts"]
    assert expert["commit"] == (record_v1._git("rev-parse", "HEAD") or None)
    again = v1.record("cstr", tmp_path / "rec")
    assert again["lines"].keys() == {"nothing", "expert"}
    assert "mpc not recorded" in v1.ready(again, rec["parts"])


@pytest.mark.medium
def test_a_task_its_record_does_not_show_ready_is_not_frozen(
    stand_in_reference, tmp_path
):
    with pytest.raises(v1.NotReady, match="no v1 record"):
        v1.freeze("cstr", root=tmp_path, records=tmp_path / "none")


# Episodes saved apart (contract, 2026-11-29): an MPC whose episode takes hours
# is recorded in parallel, one episode per process. ``--episodes`` runs only the
# named episodes of a line run on the host and saves each, stamped with the
# plant, the scoring, the reference's own params and the line's own code, at
# <root>/<task>/<line>/<scenario>_<seed>.json with its cost at
# ["episode"]["cost"]; a record of the line then reads them and runs only those
# missing. A saved episode of another plant, scoring or code is refused.

JOBS = [(s, seed) for s in ("normal", "setpoint_move") for seed in SEEDS]


@pytest.mark.medium
def test_a_line_from_saved_episodes_is_the_line_scored_in_one_run(
    stand_in_reference, tmp_path
):
    whole = record_v1.record("cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "a")
    saved = tmp_path / "episodes"
    record_v1.run_episodes("cstr", "nothing", JOBS, root=saved)  # some, not all
    pieced = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "b", episodes=saved
    )
    a, b = whole["lines"]["nothing"], pieced["lines"]["nothing"]
    assert b["J"] == pytest.approx(a["J"], rel=1e-9)
    assert b["saving_ci"] == pytest.approx(a["saving_ci"], rel=1e-9)


@pytest.mark.medium
def test_a_record_reads_the_saved_episodes_instead_of_running_them(
    stand_in_reference, tmp_path
):
    saved = tmp_path / "episodes"
    record_v1.run_episodes("cstr", "nothing", JOBS, root=saved)
    before = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "a", episodes=saved
    )["lines"]["nothing"]
    # One saved episode made dearer by 1 a step: if the record read it, the
    # scenario's mean moves by 1 / 2 seeds, and J by its weight times that.
    path = saved / "cstr" / "nothing" / "normal_200.json"
    episode = json.loads(path.read_text())
    episode["episode"]["cost"] += 1.0
    path.write_text(json.dumps(episode))
    after = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "b", episodes=saved
    )["lines"]["nothing"]
    weight = {r["scenario"]: r["weight"] for r in before["scenarios"]}["normal"]
    assert after["J"] - before["J"] == pytest.approx(weight / len(SEEDS), rel=1e-6)


@pytest.mark.medium
def test_a_saved_episode_of_other_parts_is_refused(
    stand_in_reference, tmp_path, monkeypatch
):
    saved = tmp_path / "episodes"
    record_v1.run_episodes("cstr", "nothing", JOBS[:1], root=saved)
    now = v1.manifest("cstr")
    moved = {**now, "parts": {**now["parts"], "plant": "another plant"}}
    monkeypatch.setattr(v1, "manifest", lambda task: moved)
    with pytest.raises(ValueError, match="other parts or code"):
        record_v1.record(
            "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "a", episodes=saved
        )


@pytest.mark.medium
def test_a_new_reference_law_keeps_the_saved_episodes(
    stand_in_reference, tmp_path, monkeypatch
):
    # A host episode runs on the scenario's params, which the reference's own
    # params set, never on its law: a reference frozen again, whose law moved in
    # its last bits, leaves the episodes as they were. Only the reference's side
    # of the comparison, run when the line is assembled, reads the law.
    saved = tmp_path / "episodes"
    record_v1.run_episodes("cstr", "nothing", JOBS, root=saved)
    before = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "a", episodes=saved
    )["lines"]["nothing"]
    now = v1.manifest("cstr")
    moved = {**now, "parts": {**now["parts"], "reference": "another law"}}
    monkeypatch.setattr(v1, "manifest", lambda task: moved)
    after = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "b", episodes=saved
    )["lines"]["nothing"]
    assert after["J"] == before["J"]
