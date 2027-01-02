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
    rows = [
        dict(zip(("task", "stamp", "recorded", "now", "ran_at"), e)) for e in entries
    ]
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
    monkeypatch.setattr(stamps, "branch", lambda: "int/test")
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
    _listed(stamps.INTEGRATION, ("t", "mpc_line", OLD, NEW))
    assert stamps.state("t", "mpc_line", OLD, NEW) == stamps.ON_PURPOSE
    assert stamps.accepted("t", "mpc_line", OLD, NEW)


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
    int 8f70dd12); the owner deferred its re-record to the gate. Pinned to the
    commit its line ran at, since the line carries no stamp."""
    if not stamps.INTEGRATION.exists():
        pytest.skip("not the integration branch: the file is deleted at the gate")
    listed = json.loads(stamps.INTEGRATION.read_text())["changed_on_purpose"]
    (entry,) = [e for e in listed if e["task"] == "distillation"]
    assert entry["stamp"] == "mpc_line" and entry["recording"]
    assert entry["ran_at"] and entry["recorded"] is None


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
    # Its figures no longer describe the tree: still stale, marked as listed.
    assert "expert" in report.stale("cstr", moved, manifest=False)
    got = report.states("cstr", moved, manifest=False)["expert"]
    assert got == stamps.ON_PURPOSE
    _proof(
        branch / "proofs" / "p.json",
        {"transfer.expert": [OLD, parts["expert"]]},
        task="cstr",
    )
    assert "expert" not in report.stale("cstr", moved, manifest=False)


# --- each task's plant files --------------------------------------------------


@pytest.mark.parametrize("task", sorted(registry.REGISTRY))
def test_an_edit_to_any_declared_plant_file_moves_the_plant_stamp(task, monkeypatch):
    """A task names the files its physics is in, independent of where its
    environment class lives: a generic class in a shared package must not
    leave a plant's own physics unhashed."""
    spec = registry.get(task)
    assert spec.plant, f"{task} names no plant folders in registry.PLANTS"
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


# --- review fixes (2027-01-02) ------------------------------------------------


def test_a_proofs_first_stamp_covers_no_unstamped_record(branch):
    """A proof's verdict writes ``[None, new]`` for a stamp it sets first; that
    proves nothing about a record that carries no stamp."""
    _proof(branch / "proofs" / "p.json", {"mpc_line": [None, NEW]})
    assert stamps.state("t", "mpc_line", None, NEW) == stamps.STALE


@pytest.mark.parametrize("where", ["feat/x", "main", None])
def test_the_file_counts_only_on_the_branch_it_names(branch, monkeypatch, where):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    _proof(branch / "proofs" / "p.json", {"env": [OLD, NEW]})
    assert stamps.state("t", "env", OLD, NEW) == stamps.PROVEN
    monkeypatch.setattr(stamps, "branch", lambda: where)
    assert stamps.state("t", "env", OLD, NEW) == stamps.STALE


def test_ci_names_the_branch_a_run_is_for(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_BASE_REF", "main")  # a pull request into main
    monkeypatch.setenv("GITHUB_REF_NAME", "123/merge")
    assert stamps.branch() == "main"
    monkeypatch.setenv("GITHUB_BASE_REF", "")  # a push (docs-deploy on main)
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    assert stamps.branch() == "main"
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    assert stamps.branch() is None


def test_a_listed_move_is_no_current_number(branch):
    """A guard lets it pass; a reader of numbers does not take it as current."""
    _listed(stamps.INTEGRATION, ("t", "expert", OLD, NEW))
    assert stamps.accepted("t", "expert", OLD, NEW)
    assert not stamps.proven("t", "expert", OLD, NEW)
    assert stamps.seen_as("t", "expert", OLD, NEW) == NEW
    _proof(branch / "proofs" / "p.json", {"expert": [OLD, NEW]})
    assert stamps.proven("t", "expert", OLD, NEW)


def test_a_listed_unstamped_record_is_pinned_to_the_commit_it_ran_at(branch):
    _listed(stamps.INTEGRATION, ("t", "mpc_line", None, NEW, "a1190af5"))
    assert (
        stamps.state("t", "mpc_line", None, NEW, ran_at="a1190af5322")
        == stamps.ON_PURPOSE
    )
    assert stamps.state("t", "mpc_line", None, NEW, ran_at="7e76274a") == stamps.STALE
    assert stamps.state("t", "mpc_line", None, NEW) == stamps.STALE
    _listed(stamps.INTEGRATION, ("t", "mpc_line", None, NEW))  # not pinned
    assert stamps.state("t", "mpc_line", None, NEW, ran_at="a1190af5") == stamps.STALE


def test_an_edited_proof_is_read_again_at_the_same_mtime(branch):
    proof = branch / "proofs" / "p.json"
    _proof(proof, {"env": [OLD, MID]})
    assert stamps.state("t", "env", OLD, NEW) == stamps.STALE
    stat = proof.stat()
    _proof(proof, {"env": [OLD, NEW]})
    os.utime(proof, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert stamps.state("t", "env", OLD, NEW) == stamps.PROVEN


def test_every_task_names_its_plant_folders():
    assert sorted(registry.PLANTS) == sorted(registry.REGISTRY)


def test_the_page_check_fails_on_a_part_the_record_lacks(branch, monkeypatch):
    from target_gym import v1

    check = _test(
        "test_current_rows", "test_a_scored_page_gives_no_cost_for_a_stale_charter_line"
    )
    manifest = v1.manifest
    extra = dict(manifest("glass_furnace")["parts"], extra=NEW)
    monkeypatch.setattr(
        v1, "manifest", lambda t, *a, **k: dict(manifest(t, *a, **k), parts=extra)
    )
    with pytest.raises(AssertionError):
        check("glass_furnace")


def _script(name: str, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        f"{name}_stamps", ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _moved_plant(monkeypatch, task):
    from target_gym import v1

    manifest = v1.manifest
    stored = manifest(task)["parts"]
    monkeypatch.setattr(
        v1,
        "manifest",
        lambda t, *a, **k: dict(manifest(t, *a, **k), parts=dict(stored, plant=NEW)),
    )
    return stored["plant"]


def test_the_results_row_takes_proven_parts_and_marks_listed_lines(branch, monkeypatch):
    from target_gym import v1

    gen = _script("generate_baseline_table", monkeypatch)
    rec = v1.record("cstr")
    lines = {line: rec["lines"][line].get("fingerprint") for line in ("expert", "mpc")}
    was = _moved_plant(monkeypatch, "cstr")
    assert gen._v1_row("cstr", rec, lines) is None
    _listed(stamps.INTEGRATION, ("cstr", "v1.plant", was, NEW))
    assert gen._v1_row("cstr", rec, lines) is None  # listed: not its numbers
    _proof(branch / "proofs" / "p.json", {"v1.plant": [was, NEW]}, task="cstr")
    assert gen._v1_row("cstr", rec, lines) is not None
    ran = rec["lines"]["mpc"]["commit"]
    _listed(stamps.INTEGRATION, ("cstr", "mpc_line", lines["mpc"], NEW, ran))
    row = gen._v1_row("cstr", rec, {**lines, "mpc": NEW})
    assert [c.strip() for c in row.split("|")[2:-1]][2] == "changed on purpose"


def test_a_task_page_keeps_a_row_whose_expert_move_is_proven(branch, monkeypatch):
    from target_gym import v1

    gen = _script("generate_env_pages", monkeypatch)
    monkeypatch.setattr(v1, "record", lambda task, root=None: None)
    spec = registry.get("cstr")
    fps = provenance.fingerprints(spec)
    row = {"steps": int(spec.make_test_params().max_steps_in_episode), "seeds": 2}
    row |= {"expert_fingerprint": OLD, "pid_returns": [-5038.0, -5038.0]}
    row |= {"oracle_fingerprint": fps.get("oracle"), "mpc_returns": [-7.0, -7.0]}
    row |= {"mpc_trips": 0}
    section = gen._baseline_section(spec, row, True, fps)
    assert "-5038" not in section
    _proof(branch / "proofs" / "p.json", {"expert": [OLD, fps["expert"]]}, task="cstr")
    assert "-5038" in gen._baseline_section(spec, row, True, fps)


def test_the_null_table_is_fresh_when_its_experts_move_is_proven(branch):
    from target_gym import charter

    assert charter.stale_artefacts({"expert_fingerprint": OLD}, NEW, "t")
    _proof(branch / "proofs" / "p.json", {"expert": [OLD, NEW]})
    assert not charter.stale_artefacts({"expert_fingerprint": OLD}, NEW, "t")


def test_a_learned_record_is_current_when_its_plant_move_is_proven(branch):
    from target_gym import rl_results

    spec = registry.get("cstr")
    now = provenance.environment_fingerprint(spec)
    record = {"env": "cstr", "env_fingerprint": OLD}
    record["expert_fingerprint"] = provenance.expert_fingerprint(spec)
    assert not rl_results.is_current(record)
    _listed(stamps.INTEGRATION, ("cstr", "env", OLD, now))
    assert not rl_results.is_current(record)
    _proof(branch / "proofs" / "p.json", {"env": [OLD, now]}, task="cstr")
    assert rl_results.is_current(record)


def test_a_re_record_skips_a_proven_move_and_books_a_listed_one(branch, monkeypatch):
    script = _script("stale_records", monkeypatch)
    rows = {"t": {"expert_fingerprint": OLD}}
    current = {"t": {"expert": NEW}}
    assert script.stale({}, rows, current) == [("t", "expert")]
    _listed(stamps.INTEGRATION, ("t", "expert", OLD, NEW))
    assert script.stale({}, rows, current) == [("t", "expert")]
    _proof(branch / "proofs" / "p.json", {"expert": [OLD, NEW]})
    assert script.stale({}, rows, current) == []


def test_a_transfer_records_v1_parts_take_a_proven_move(branch, monkeypatch):
    from target_gym.transfer import report

    record = report.load("cstr")
    v1_parts = report._manifest_parts("cstr")
    moved = dict(record, v1_parts=dict(v1_parts, plant=OLD))
    moved["transfer_parts"] = report.parts("cstr")
    assert "v1_parts" in report.stale("cstr", moved)
    _proof(
        branch / "proofs" / "p.json",
        {"v1.plant": [OLD, v1_parts["plant"]]},
        task="cstr",
    )
    assert "v1_parts" not in report.stale("cstr", moved)
    lacking = dict(moved, v1_parts={k: v for k, v in v1_parts.items() if k != "plant"})
    assert "v1_parts" in report.stale("cstr", lacking)
