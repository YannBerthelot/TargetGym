"""``scripts/prove_identity.py``: the proof that lets a refactor keep a task's
version and records (the freeze rule as amended on 2026-12-25).

Contract, from the owner's decision and docs/task-protocol.md ("Re-stamping a
refactor in place"):

- a program's digest depends on what it computes, not on how the Python that
  builds it is arranged: a helper extracted or inlined gives the same digest,
  and a changed constant or closed-over array gives another;
- each changed file is covered by the part whose programs or episodes run it
  (the plant, the expert, the reference, the oracle, the observation-only MPC
  or the scored runs), and a file no part runs (a recorder script, a data file)
  covers nothing;
- a task is proven when every stamp of it that moved was moved only by
  covered files, and every part covering them is identical at both trees; it
  is refused otherwise, with the reason;
- a plant's or a scored stream's traced program that changed is still
  proven when its rollouts are bit-identical: full episodes through the
  auto-reset, random actions, the scoring seeds and drawn keys, every
  scenario, params traced and constant (owner, by picker, 2026-12-26: "Accept
  bit-identical"). Rollouts never prove a changed episode or a changed
  controller program;
- the re-stamp replaces each moved stamp, as a whole JSON string, in the
  records, and its note names the proof and keeps the earlier note;
- every re-stamp in the repository names a proof that exists and proves that
  task with that stamp.

``first_order`` stands in for a task where a real one is needed: it is the
cheapest, and nothing here touches the real records.
"""

import importlib.util
import inspect
import json
import pathlib

import jax.numpy as jnp
import pytest

from target_gym import records, v1
from target_gym.registry import REGISTRY

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "prove_identity_under_test", ROOT / "scripts" / "prove_identity.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PI = _load()

X = jnp.arange(4.0)


def _inline(x):
    return jnp.tanh(x * 0.25) + 1.0


def _scaled(x):
    return x * 0.25


def _extracted(x):
    return jnp.tanh(_scaled(x)) + 1.0


def test_a_helper_inlined_or_extracted_gives_one_digest():
    assert PI.program_digest(_inline, X) == PI.program_digest(_extracted, X)


def test_a_changed_constant_gives_another_digest():
    assert PI.program_digest(_inline, X) != PI.program_digest(
        lambda x: jnp.tanh(x * 0.26) + 1.0, X
    )


def test_a_changed_closed_over_array_gives_another_digest():
    one, other = jnp.ones(64), jnp.ones(64).at[63].set(2.0)
    assert PI.program_digest(lambda x: x @ one, jnp.ones(64)) != PI.program_digest(
        lambda x: x @ other, jnp.ones(64)
    )


def test_the_plant_programs_cover_both_param_modes_and_catch_a_value():
    """The plant's reset and step, with params traced and closed over: a
    parameter value that changes shows in the constant mode, where XLA would
    fold it."""
    spec = REGISTRY["first_order"]
    params = spec.make_test_params()
    same = PI.plant_programs(spec, {"test": params})
    assert PI.plant_programs(spec, {"test": params}) == same
    assert {"reset/test/traced", "step/test/constant"} <= set(same)
    moved = PI.plant_programs(spec, {"test": params.replace(K=params.K * 1.5)})
    assert moved["step/test/traced"] == same["step/test/traced"]
    assert moved["step/test/constant"] != same["step/test/constant"]


@pytest.mark.parametrize(
    "path, part",
    [
        ("src/target_gym/pc_gym/cstr/env.py", "plant"),
        ("src/target_gym/pc_gym/cstr/env_jax.py", "plant"),
        ("src/target_gym/base.py", "plant"),
        ("src/target_gym/pc_gym/cstr/experts.py", "expert"),
        ("src/target_gym/experts/pid.py", "expert"),
        ("src/target_gym/pc_gym/cstr/oracle.py", "oracle"),
        ("src/target_gym/experts/mpc.py", "oracle"),
        ("src/target_gym/oracles/shooting.py", "oracle"),
        ("src/target_gym/observing/plane.py", "mpc_line"),
        ("src/target_gym/reference/rows/cstr.py", "reference"),
        ("src/target_gym/scoring_runs.py", "runs"),
        ("scripts/reference_ladder.py", None),
        ("src/target_gym/null_policies.py", None),
        ("src/target_gym/data/null_policies/cstr.json", None),
    ],
)
def test_each_changed_file_is_covered_by_the_part_that_runs_it(path, part):
    assert PI.cover(path) == part


@pytest.mark.parametrize("task", ["plane", "cstr"])
def test_a_task_without_an_oracle_still_stamps_its_mpc_line(task):
    """plane and cstr ship no oracle (no make_mpc), but each has an
    observation-only MPC line (plane's in observing/, cstr's in its package's
    oracle.py): the line gets its stamp, fed by the file that builds the line,
    so a proof can see the line move."""
    spec = REGISTRY[task]
    build = PI._builder(spec)
    assert spec.make_mpc is None and build is not None
    values, feeds = PI.stamps(task, ROOT)
    assert "mpc_line" in values
    source = pathlib.Path(inspect.getsourcefile(build)).resolve().relative_to(ROOT)
    assert str(source) in feeds["mpc_line"]


def _dump(stamps, feeds, programs):
    return {"tasks": {"t": {"stamps": stamps, "feeds": feeds, "programs": programs}}}


ENV = "src/target_gym/pc_gym/cstr/env.py"
LADDER = "scripts/reference_ladder.py"


def test_a_task_whose_moved_stamps_have_identical_parts_is_proven():
    base = _dump(
        {"env": "a", "expert": "e"},
        {"env": [ENV], "expert": [ENV]},
        {"step/test/traced": "s"},
    )
    head = _dump(
        {"env": "b", "expert": "e"},
        {"env": [ENV], "expert": [ENV]},
        {"step/test/traced": "s"},
    )
    out = PI.verdict(base, head, [ENV])["t"]
    assert out["proven"] and out["moved"] == {"env": ["a", "b"]}
    assert out["parts"] == ["plant"]


def test_a_task_whose_program_moved_is_refused_and_names_it():
    base = _dump({"env": "a"}, {"env": [ENV]}, {"step/test/traced": "s"})
    head = _dump({"env": "b"}, {"env": [ENV]}, {"step/test/traced": "z"})
    out = PI.verdict(base, head, [ENV])["t"]
    assert not out["proven"] and out["differs"] == ["step/test/traced"]


def test_a_stamp_moved_by_a_file_no_part_runs_is_refused():
    base = _dump({"charter.reference": "a"}, {"charter.reference": [LADDER]}, {})
    head = _dump({"charter.reference": "b"}, {"charter.reference": [LADDER]}, {})
    out = PI.verdict(base, head, [LADDER])["t"]
    assert not out["proven"] and LADDER in out["reason"]


def test_a_stamp_moved_by_no_changed_file_is_refused():
    base = _dump({"env": "a"}, {"env": [ENV]}, {})
    head = _dump({"env": "b"}, {"env": [ENV]}, {})
    assert not PI.verdict(base, head, [])["t"]["proven"]


def test_a_part_with_no_programs_at_either_tree_proves_nothing():
    base = _dump({"oracle": "a"}, {"oracle": ["src/target_gym/experts/mpc.py"]}, {})
    head = _dump({"oracle": "b"}, {"oracle": ["src/target_gym/experts/mpc.py"]}, {})
    out = PI.verdict(base, head, ["src/target_gym/experts/mpc.py"])["t"]
    assert not out["proven"] and "oracle" in out["reason"]


HASHER = "src/target_gym/provenance.py"


def test_a_new_digest_is_proven_on_every_part_the_task_has():
    """A change to the hasher moves every stamp with no code edit, so every
    part the task has is compared, not only the parts a changed file feeds."""
    programs = {"step/test/traced": "s", "reference/1/traced": "r"}
    programs |= {"oracle/episode": "o"}
    base = _dump({"env": "a", "charter.anchor": "c"}, {"env": [ENV]}, programs)
    head = _dump({"env": "b", "charter.anchor": "d"}, {"env": [ENV]}, programs)
    out = PI.verdict(base, head, [HASHER])["t"]
    assert out["proven"], out["reason"]
    assert out["parts"] == ["oracle", "plant", "reference"]


def test_a_new_digest_with_any_part_moved_is_refused():
    programs = {"step/test/traced": "s", "oracle/episode": "o"}
    base = _dump({"env": "a"}, {"env": [ENV]}, programs)
    head = _dump({"env": "b"}, {"env": [ENV]}, programs | {"oracle/episode": "p"})
    out = PI.verdict(base, head, [HASHER])["t"]
    assert not out["proven"] and out["differs"] == ["oracle/episode"]


def test_a_new_digest_beside_a_change_no_part_runs_is_refused():
    """With every stamp moving, which file moved a stamp cannot be told, so
    every other changed module must be one a compared part runs."""
    programs = {"step/test/traced": "s"}
    base = _dump({"charter.mpc": "a"}, {}, programs)
    head = _dump({"charter.mpc": "b"}, {}, programs)
    charter = "src/target_gym/charter.py"
    out = PI.verdict(base, head, [HASHER, charter])["t"]
    assert not out["proven"] and charter in out["reason"]


# A changed plant program, proven by its rollouts.

ROLL = "plant-rollout/test/traced/fixed"


def test_a_changed_plant_program_is_proven_by_bit_identical_rollouts():
    base = _dump({"env": "a"}, {"env": [ENV]}, {"step/test/traced": "s", ROLL: "r"})
    head = _dump({"env": "b"}, {"env": [ENV]}, {"step/test/traced": "z", ROLL: "r"})
    out = PI.verdict(base, head, [ENV])["t"]
    assert out["proven"] and out["by_rollouts"] == ["step/test/traced"]


def test_a_changed_plant_program_whose_rollout_differs_is_refused():
    base = _dump({"env": "a"}, {"env": [ENV]}, {"step/test/traced": "s", ROLL: "r"})
    head = _dump({"env": "b"}, {"env": [ENV]}, {"step/test/traced": "z", ROLL: "x"})
    out = PI.verdict(base, head, [ENV])["t"]
    assert not out["proven"] and ROLL in out["differs"]


@pytest.mark.parametrize(
    "changed, moved",
    [
        ("src/target_gym/pc_gym/cstr/experts.py", {"expert/1/traced": "d"}),
        ("src/target_gym/scoring_runs.py", {"runs/host": "d"}),
    ],
)
def test_rollouts_never_prove_a_changed_controller_or_episode(changed, moved):
    kind = "expert" if "experts" in changed else "runs"
    same = {"expert/1/traced": "c", "runs/host": "h", ROLL: "r"}
    same |= {"runs-rollout/normal/traced/fixed": "q"}
    base = _dump({kind: "a"}, {kind: [changed]}, same)
    head = _dump({kind: "b"}, {kind: [changed]}, {**same, **moved})
    out = PI.verdict(base, head, [changed])["t"]
    assert not out["proven"] and out["differs"] == list(moved)


def test_a_changed_plant_or_stream_program_asks_for_its_rollouts():
    first = {
        "a": {"parts": ["expert", "plant"], "differs": ["step/test/traced"]},
        "b": {"parts": ["plant"], "differs": []},
        "c": {"parts": ["runs"], "differs": ["runs/normal/step/run/constant"]},
    }
    assert PI.second_round(first) == {
        "a": ["expert", "plant-rollout"],
        "c": ["runs", "runs-rollout"],
    }


def test_a_rollout_runs_whole_episodes_through_the_auto_reset():
    """Every rollout ends at least one episode, so the auto-reset runs, and a
    parameter that moves the plant moves the rollout in both param modes."""
    spec = REGISTRY["first_order"]
    env, params = spec.make_env(), spec.make_test_params()
    keys = PI.rollout_keys()[:2]
    for traced in (True, False):
        out = PI.rollout_outputs(env, params, keys, traced)
        assert out["done"].shape == (2, PI.rollout_steps(params))
        assert out["done"].any(axis=1).all()
    same = PI.rollout_digest(env, params, keys, True)
    assert PI.rollout_digest(env, params, keys, True) == same
    slower = params.replace(K=params.K * 1.5)
    for traced in (True, False):
        assert PI.rollout_digest(env, slower, keys, traced) != same


def test_a_note_for_a_proof_by_rollouts_says_so():
    note = PI.restamp_note("p", "672ff46c", "abcdef12", "", rollouts=True)
    assert "rollouts" in note and "bit-identical" in note


def test_a_substitution_replaces_whole_stamps_only(tmp_path):
    (tmp_path / "a").mkdir()
    rec = tmp_path / "a" / "t.json"
    rec.write_text(
        '{\n  "stamp": "0123456789abcdef",\n  "other": "0123456789abcdef00"\n}\n'
    )
    untouched = tmp_path / "a" / "u.json"
    untouched.write_text('{"stamp": "fedcba9876543210"}\n')
    changed = PI.substitute(tmp_path, {"0123456789abcdef": "1111111111111111"})
    assert changed == [rec]
    assert rec.read_text() == (
        '{\n  "stamp": "1111111111111111",\n  "other": "0123456789abcdef00"\n}\n'
    )
    assert untouched.read_text() == '{"stamp": "fedcba9876543210"}\n'


def test_a_substitution_leaves_the_identity_proofs_as_written(tmp_path):
    """A proof is the evidence a re-stamp rests on: the stamps it compared stay
    as the proof read them, though later re-stamps replace them in records."""
    proofs = tmp_path / "identity_proofs"
    proofs.mkdir()
    proof = proofs / "p.json"
    proof.write_text('{"moved": {"env": ["0123456789abcdef", "2222222222222222"]}}\n')
    rec = tmp_path / "t.json"
    rec.write_text('{"stamp": "0123456789abcdef"}\n')
    changed = PI.substitute(tmp_path, {"0123456789abcdef": "1111111111111111"})
    assert changed == [rec]
    assert proof.read_text() == (
        '{"moved": {"env": ["0123456789abcdef", "2222222222222222"]}}\n'
    )


def test_a_restamp_note_names_the_proof_and_keeps_the_earlier_note():
    note = PI.restamp_note("2026-12-26-defaults", "672ff46c", "abcdef12", "earlier")
    assert "2026-12-26-defaults" in note and note.endswith("Earlier note: earlier")


# The repository's own re-stamps.


def _proof(label):
    path = PI.PROOFS / f"{label}.json"
    assert path.is_file(), f"no proof {label} in {PI.PROOFS}"
    return json.loads(path.read_text())


NAMED = sorted(
    (name, label)
    for name, entry in records.load("env_versions").items()
    for label in PI.named_proofs(entry.get("note", ""))
)
RESTAMPED = sorted(
    (task, entry["proof"])
    for task, manifest in v1.frozen().items()
    for entry in manifest.get("restamps", [])
)


@pytest.mark.parametrize("name, label", NAMED)
def test_every_version_restamped_by_a_proof_is_proven_by_it(name, label):
    task = PI.proven_task(_proof(label), name.rsplit("-v", 1)[0])
    assert task["proven"], f"{name}: proof {label} refused it"


@pytest.mark.parametrize("task, label", RESTAMPED)
def test_every_frozen_task_restamped_by_a_proof_is_proven_by_it(task, label):
    assert PI.proven_task(_proof(label), task)["proven"]
