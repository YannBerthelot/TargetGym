"""The one comparison every reader of a stamp uses (``target_gym.stamps``).

Contract (refactor plan, step 2, "Safety net"; owner, 2027-01-02: stamps and
records are due on main only):

- a recorded stamp equal to the tree's is current, everywhere;
- on the integration branch (the tree carries ``stamps.INTEGRATION``) a moved
  stamp is accepted when stored identity proofs cover the move (each proof's
  ``moved`` holds the old and the new stamp of a proven task, on committed
  code), or when the move is listed as changed on purpose with its booked
  recording; a chain of such moves counts;
- anything else is stale, and so is every moved stamp on main and in a
  release, which never carry the file;
- every reader of a stamp takes this comparison: a frozen task's id
  (``v1.make``), the protocol rows
  (``scoring.recorded``), the v1 record's lines (``v1.stale_lines``) and the
  transfer records (``transfer.report.stale``);
- each task declares its plant's files, and an edit to any of them moves the
  task's plant stamp.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import shutil

import pytest

from target_gym import provenance, registry, stamps

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "target_gym" / "data"
OLD, MID, NEW = "0ld0ld0ld0ld0ld0", "m1dm1dm1dm1dm1d0", "n3wn3wn3wn3wn3w0"


def _proof(path: pathlib.Path, moved: dict, *, task="t", proven=True, dirty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"proven": proven, "moved": moved}
    path.write_text(json.dumps({"dirty": dirty, "tasks": {task: result}}))


def _listed(path: pathlib.Path, *entries) -> pathlib.Path:
    rows = [dict(zip(("task", "stamp", "recorded", "now"), e)) for e in entries]
    for row in rows:
        row |= {"why": "a test", "recording": "booked for the gate"}
    path.write_text(json.dumps({"branch": "int/test", "changed_on_purpose": rows}))
    return path


@pytest.fixture
def branch(tmp_path, monkeypatch):
    """An integration branch with no proofs and nothing listed; the readers
    below see it through the module's defaults."""
    proofs = tmp_path / "proofs"
    proofs.mkdir()
    monkeypatch.setattr(stamps, "PROOFS", proofs)
    monkeypatch.setattr(stamps, "INTEGRATION", _listed(tmp_path / "int.json"))
    return tmp_path


def test_an_unmoved_stamp_is_current_on_main_and_on_the_branch(tmp_path, branch):
    assert stamps.state("t", "env", OLD, OLD) == stamps.CURRENT
    missing = tmp_path / "no-such-file.json"
    assert stamps.state("t", "env", OLD, OLD, integration=missing) == stamps.CURRENT


def test_a_proven_move_is_accepted_on_the_branch(branch):
    _proof(branch / "proofs" / "p.json", {"env": [OLD, NEW]})
    assert stamps.state("t", "env", OLD, NEW) == stamps.PROVEN
    assert stamps.accepted("t", "env", OLD, NEW)


def test_a_move_listed_as_changed_on_purpose_is_accepted_on_the_branch(branch):
    _listed(stamps.INTEGRATION, ("t", "mpc_line", None, NEW))
    assert stamps.state("t", "mpc_line", None, NEW) == stamps.ON_PURPOSE


def test_a_chain_of_moves_counts_and_is_on_purpose_if_any_link_is(branch):
    _proof(branch / "proofs" / "a.json", {"env": [OLD, MID]})
    _proof(branch / "proofs" / "b.json", {"env": [MID, NEW]})
    assert stamps.state("t", "env", OLD, NEW) == stamps.PROVEN
    (branch / "proofs" / "b.json").unlink()
    _listed(stamps.INTEGRATION, ("t", "env", MID, NEW))
    assert stamps.state("t", "env", OLD, NEW) == stamps.ON_PURPOSE


@pytest.mark.parametrize(
    "what",
    ["nothing", "other task", "other stamp", "other target", "unproven", "dirty"],
)
def test_a_move_nothing_covers_is_stale(branch, what):
    proof = branch / "proofs" / "p.json"
    if what == "other task":
        _proof(proof, {"env": [OLD, NEW]}, task="u")
    elif what == "other stamp":
        _proof(proof, {"expert": [OLD, NEW]})
    elif what == "other target":
        _proof(proof, {"env": [OLD, MID]})
    elif what == "unproven":
        _proof(proof, {"env": [OLD, NEW]}, proven=False)
    elif what == "dirty":
        _proof(proof, {"env": [OLD, NEW]}, dirty=True)
    assert stamps.state("t", "env", OLD, NEW) == stamps.STALE
    assert not stamps.accepted("t", "env", OLD, NEW)


def test_a_listed_change_is_pinned_to_the_stamp_it_listed(branch):
    """A later edit moves the stamp again: nothing covers that move."""
    _listed(stamps.INTEGRATION, ("t", "env", OLD, MID))
    assert stamps.state("t", "env", OLD, NEW) == stamps.STALE


def test_main_and_releases_are_strict(branch):
    """Without the integration file, proofs and the list count for nothing."""
    _proof(branch / "proofs" / "p.json", {"env": [OLD, NEW]})
    _listed(stamps.INTEGRATION, ("t", "expert", OLD, NEW))
    stamps.INTEGRATION.unlink()
    assert stamps.state("t", "env", OLD, NEW) == stamps.STALE
    assert stamps.state("t", "expert", OLD, NEW) == stamps.STALE


def test_the_integration_file_never_reaches_main_or_a_release():
    """The file is the branch's alone: it names a branch other than main, CI
    refuses it on a run for main or a tag, and the release check refuses a
    release that carries it."""
    ref = os.environ.get("GITHUB_REF", "")
    on_main = os.environ.get("GITHUB_BASE_REF") == "main" or ref == "refs/heads/main"
    if on_main or ref.startswith("refs/tags/"):
        assert not stamps.INTEGRATION.exists(), (
            f"{stamps.INTEGRATION.name} is on a run for {ref}: stamp the proven "
            "tasks again, record the listed ones, and delete it at the gate"
        )
    if stamps.INTEGRATION.exists():
        listed = json.loads(stamps.INTEGRATION.read_text())
        assert listed["branch"] not in ("main", "")
        for entry in listed["changed_on_purpose"]:
            assert entry["why"] and entry["recording"], entry["task"]
    spec = importlib.util.spec_from_file_location(
        "_release_check", ROOT / "scripts" / "release_check.py"
    )
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    head = "a" * 40
    args = dict(version="9.9.9", changelog="## 9.9.9\n", tags=[], commit=head)
    args |= dict(branch="main", branch_head=head)
    assert check.problems(**args, integration=False) == []
    assert check.problems(**args, integration=True) != []


def test_distillations_mpc_line_is_listed_with_its_recording_booked():
    """Its identity proof failed (the episode differs between a1190af5 and
    int 8f70dd12); the owner deferred its re-record to the gate."""
    listed = json.loads(stamps.INTEGRATION.read_text())["changed_on_purpose"]
    (entry,) = [e for e in listed if e["task"] == "distillation"]
    assert entry["stamp"] == "mpc_line" and entry["recording"]


# --- the readers ------------------------------------------------------------


def test_a_frozen_id_makes_on_proven_parts_and_refuses_unproven_ones(branch):
    from target_gym import v1

    root = branch / "v1"
    root.mkdir()
    for name in ("cstr.json", "cstr-v2.json"):
        shutil.copy(DATA / "v1" / name, root / name)
    latest = json.loads((root / "cstr-v2.json").read_text())
    # The tree's parts, with only the plant's stamp moved.
    latest["parts"] = v1.manifest("cstr")["parts"]
    now, latest["parts"]["plant"] = latest["parts"]["plant"], OLD
    (root / "cstr-v2.json").write_text(json.dumps(latest))
    with pytest.raises(v1.FrozenTaskChanged):
        v1.make("cstr", root=root)
    _proof(branch / "proofs" / "p.json", {"v1.plant": [OLD, now]}, task="cstr")
    v1.make("cstr", root=root)


def test_a_v1_records_line_is_stale_unless_its_move_is_covered(branch):
    from target_gym import v1

    rec = {"lines": {"expert": {"fingerprint": OLD}, "mpc": {"fingerprint": OLD}}}
    code = {"expert": OLD, "mpc": NEW}
    assert v1.stale_lines(rec, code, task="t") == ["mpc"]
    _proof(branch / "proofs" / "p.json", {"mpc_line": [OLD, NEW]})
    assert v1.stale_lines(rec, code, task="t") == []


def test_a_protocol_row_keeps_a_part_whose_move_is_proven(branch, monkeypatch):
    from target_gym import records, scoring

    spec = registry.get("hvac")
    now = provenance.fingerprints(spec)
    row = {
        "expert_fingerprint": OLD,
        "oracle_fingerprint": now["oracle"],
        "pid": {"x": 1.0},
    }
    load_row = records.load_row

    def stored(kind, task):
        return dict(row) if kind == "protocol_results" else load_row(kind, task)

    monkeypatch.setattr(records, "load_row", stored)
    assert scoring.recorded("hvac") == {}
    _proof(branch / "proofs" / "p.json", {"expert": [OLD, now["expert"]]}, task="hvac")
    assert scoring.recorded("hvac") == row


def test_a_transfer_records_part_is_stale_unless_its_move_is_listed(branch):
    from target_gym.transfer import report

    record = report.load("cstr")
    parts = report.parts("cstr")
    moved = record | {"transfer_parts": {**parts, "expert": OLD}}
    assert "expert" in report.stale("cstr", moved, manifest=False)
    _listed(stamps.INTEGRATION, ("cstr", "transfer.expert", OLD, parts["expert"]))
    assert "expert" not in report.stale("cstr", moved, manifest=False)


# --- each task's plant files --------------------------------------------------


@pytest.mark.parametrize("task", sorted(registry.REGISTRY))
def test_an_edit_to_any_declared_plant_file_moves_the_plant_stamp(task, monkeypatch):
    """A task names the files its physics is in, independent of where its
    environment class lives: a generic class in a shared package must not
    leave a plant's own physics unhashed."""
    spec = registry.get(task)
    files = stamps.plant_files(spec)
    assert files, f"{task} declares no plant files"
    before = provenance.environment_fingerprint(spec)
    read = pathlib.Path.read_text
    for path in files:
        assert path.is_file(), path

        def edited(self, *a, path=path, **k):
            text = read(self, *a, **k)
            return text + "\n_edited_for_the_test = 1\n" if self == path else text

        monkeypatch.setattr(pathlib.Path, "read_text", edited)
        assert provenance.environment_fingerprint(spec) != before, path
        monkeypatch.setattr(pathlib.Path, "read_text", read)


def _test(file: str, name: str):
    spec = importlib.util.spec_from_file_location(file, ROOT / "tests" / f"{file}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


@pytest.mark.parametrize(
    "file, name",
    [
        ("test_v1_freeze", "test_a_frozen_task_still_matches_its_manifest"),
        (
            "test_current_rows",
            "test_a_scored_page_gives_no_cost_for_a_stale_charter_line",
        ),
    ],
)
def test_the_frozen_part_tests_take_a_proven_move_on_the_branch_only(
    file, name, branch, monkeypatch
):
    """Owner, 2027-01-02 ("Accept proven, int only"): the frozen-manifest test
    and the check of a page's record parts take a proven plant move on the
    integration branch; an unproven move fails, and on main every move does."""
    from target_gym import v1

    check, task = _test(file, name), "glass_furnace"
    stored = dict(v1.frozen()[task]["parts"])
    moved = dict(stored, plant=NEW)
    manifest = v1.manifest
    monkeypatch.setattr(
        v1, "manifest", lambda t, *a, **k: dict(manifest(t, *a, **k), parts=moved)
    )
    with pytest.raises(AssertionError):  # unproven
        check(task)
    _proof(
        branch / "proofs" / "p.json", {"v1.plant": [stored["plant"], NEW]}, task=task
    )
    check(task)  # proven, on the branch
    monkeypatch.setattr(stamps, "INTEGRATION", branch / "no-such-file.json")
    with pytest.raises(AssertionError):  # proven, on main
        check(task)
