"""Frozen tasks never change (task protocol, item 9).

Contract, from the protocol's item 9 and W5 and W6 of the v1 task pages:

- a frozen task's manifest records its plant, its scoring definition and its
  reference, and the tree matches it until one of them moves; the guard then
  names the part that moved;
- a frozen task is never frozen again in place: a change becomes
  ``<task>-v2`` beside it;
- ``gymnasium.make("TargetGym/<task>-v1")`` finds every frozen task once
  ``target_gym`` is imported, on the episode its score runs, and refuses one
  whose tree moved.

``first_order`` stands in for a frozen task here, frozen into a temporary
folder: it is the cheapest task, and the real manifests are never touched.
"""

import dataclasses
import importlib
import json
import pathlib
import sys

import gymnasium
import numpy as np
import pytest

import target_gym as tg
from target_gym import charter, provenance, reference, v1
from target_gym.registry import REGISTRY

FROZEN = v1.frozen()


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_a_frozen_task_still_matches_its_manifest(task):
    """Exact on main and in a release; on the integration branch a part whose
    move a stored proof covers, or that is listed as changed on purpose,
    passes (owner, 2027-01-02, "Accept proven, int only")."""
    moved = v1.unaccepted(task, v1.frozen()[task]["parts"])
    assert not moved, (
        f"{v1.gym_id(task)} is frozen, and its {', '.join(moved)} changed. A "
        f"frozen task never changes: put the change in {task}-v2 beside it "
        "(docs/task-protocol.md, item 9)."
    )


def test_a_scoring_definitions_shares_are_the_same_on_every_python():
    # A frozen task's scoring definition holds its weights, so they cannot
    # depend on how the interpreter adds floats. distillation declares shares
    # of 0.7, 0.1, 0.1 and 0.1 (pc_gym/distillation/scenarios.py). Added left
    # to right, as Python 3.11's sum does, they total 0.9999999999999999; their
    # correctly rounded total, which 3.12's sum gives, is 1, so each weight is
    # its declared share.
    want = {
        "normal": 0.7,
        "feed_rate_step": 0.1,
        "feed_composition_step": 0.1,
        "both_steps": 0.1,
    }
    assert v1.scenario_names("distillation") == want


@pytest.mark.records
@pytest.mark.parametrize("task", sorted(FROZEN))
def test_a_frozen_tasks_v1_record_was_taken_on_its_frozen_parts(task):
    """A frozen task is checked against its v1 record, which replaces its charter
    record, baseline rows and protocol row (owner, picker 2026-11-29, "v1 records
    replace them"): the record was taken on the plant, scoring and reference the
    task froze with, and it shows what freezing it needed, every line recorded
    and a room line whose interval is above zero (items 4 and 5)."""
    rec = v1.record(task)
    assert rec is not None, f"{task} is frozen with no v1 record in {v1.RECORDS}"
    assert rec["parts"] == FROZEN[task]["parts"]
    assert v1.ready(rec, FROZEN[task]["parts"]) == []


@pytest.mark.records
@pytest.mark.parametrize("task", sorted(FROZEN))
def test_a_frozen_tasks_recorded_lines_ran_the_trees_code(task):
    """Each recorded expert and MPC line carries the fingerprint of the code it
    ran, and the tree's is the same (owner, 2026-12-27, "Stamp the record
    lines"): a line whose code moved since is stale until recorded again, or
    until an identity proof re-stamps it. On the integration branch a move that a
    stored proof covers, or that is listed as changed on purpose, is accepted
    (``target_gym.stamps``; owner, 2027-01-02: stamps are due on main only)."""
    rec, code = v1.record(task), v1.line_fingerprints(task)
    assert v1.stale_lines(rec, code, task=task) == []


#: How far a frozen line's per-scenario cost may sit from its v1 record when it is
#: scored again on another machine or stack: per task, ten times the worst drift
#: measured (audit tests-7, owner 2026-12-25, "measured per-task drift bounds at 10x
#: the worst drift"). Measured 2026-12-26 on flanders (Intel, 32 cores) on int at
#: ba1489d5, against the records made on bob, smithers and GitHub's runner: both
#: lines of every frozen task rescored on Python 3.14.10 with JAX 0.11.2 and on the
#: locked Python 3.13.18 with JAX 0.6.2. The worst relative drift of J_policy or
#: J_reference over both stacks, both lines and every scenario, leaving out the
#: ``TRIPS_ONLY`` scenarios and the ``OWN_STACK`` line off its stack:
#: cement_kiln 1.30e-6, cstr 4.32e-8, distillation 2.13e-6, glass_furnace 9.44e-5,
#: hvac 5.38e-6, plane 8.55e-5, plane3d_racetrack 1.72e-5, reactor 1.40e-6 and
#: wind_turbine 4.51e-5. A task not in the table is held to ``STEP_RTOL``.
RESCORE_RTOL = {
    "cement_kiln": 1.3e-5,
    "cstr": 4.3e-7,
    "distillation": 2.1e-5,
    "glass_furnace": 9.4e-4,
    "hvac": 5.4e-5,
    "plane": 8.6e-4,
    "plane3d_racetrack": 1.7e-4,
    "reactor": 1.4e-5,
    "wind_turbine": 4.5e-4,
}
#: cstr charges a step's product as off-spec when T is outside its band, a step
#: function, and doing nothing crosses it on catalyst_loss: a seed's crossing that
#: moves by one step moves the scenario's mean by about 1 / (10 seeds x 960 steps)
#: = 1.0e-4 of it (1.2e-4 measured across smithers and bob, 2026-11-29). STEP_RTOL
#: allows about ten such flips. A line measured to flip one (``FLIPS``) is held to
#: it; the reference's column of every line keeps its task's bound.
STEP_RTOL = 1e-3
FLIPS = {("cstr", "nothing")}
#: Lines held to their record on the stack that recorded it, and on any other to
#: their trips and scenarios only (owner, 2026-12-04, "Strict on its own stack").
#: wind_turbine's doing nothing holds the pitch, so its overspeed supervisor is
#: the only feedback on the rotor; that loop carries float rounding far, and the
#: line's cost moved by 0.3 % to 17 % from Python 3.14 and JAX 0.11.2 to 3.13
#: and 0.6.2 (0.29 % to 17.0 % again on 2026-12-26) while the expert's moved by
#: 4.5e-5 at most.
OWN_STACK = {("wind_turbine", "nothing")}
#: Scenarios held to their trips only, on every stack and for every line (audit
#: tests-2, owner 2026-12-25). plane's severe zone (weight 0.0001) carries
#: rounding into a different band excursion, and not only the stack's: its expert
#: there cost 1.3792 as recorded on bob and 1.3637 on GitHub's runner on the same
#: stack, and on 2026-12-26 drifted by 6.7e-3 on flanders on that stack and by
#: 1.9e-2 on Python 3.13. Every other plane scenario drifted by 8.6e-5 at most,
#: so it is held to its costs.
TRIPS_ONLY = {("plane", "severe_zone")}


def test_the_package_gate_holds_each_reference_as_this_file_does():
    """tests/release_smoke.py scores each frozen task's reference (the ``expert``
    line) again on the installed wheel, on GitHub's Python 3.11 and 3.14 with the
    newest dependencies the ranges allow. It holds a reference to its trips and
    scenarios only in the scenarios ``TRIPS_ONLY`` names, and every other one to its costs
    (owner, 2026-12-22, "Match the freeze test"), so the two lists cannot drift
    apart."""
    from tests import release_smoke

    assert release_smoke.TRIPS_ONLY == TRIPS_ONLY


def _own_stack(line: dict) -> bool:
    """Whether this process runs the Python (major and minor) and the JAX that
    recorded ``line``."""
    import jax

    ran = line.get("stack", {})
    here = ".".join(sys.version.split()[0].split(".")[:2])
    there = ".".join(str(ran.get("python", "")).split(".")[:2])
    return here == there and jax.__version__ == ran.get("jax")


def _rescore(task: str, line: str, costs: bool) -> None:
    """``line`` of ``task`` scored again through ``tg.score`` on its seeds (the
    line's own, else the record's) by the record command's own line builder: each
    scenario's costs (when ``costs``) and its trips as the v1 record says."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    record_v1 = importlib.import_module("record_v1")
    rec = v1.record(task)
    want = {row["scenario"]: row for row in rec["lines"][line]["scenarios"]}
    seeds = rec["lines"][line].get("seeds", rec["seeds"])
    got = record_v1.record_line(task, line, seeds=seeds)
    for row in got["scenarios"]:
        was = want[row["scenario"]]
        held = costs and (task, row["scenario"]) not in TRIPS_ONLY
        for key in ("J_policy", "J_reference") if held else ():
            rtol = _rescore_rtol(task, line, key)
            assert row[key] == pytest.approx(was[key], rel=rtol), (
                row["scenario"],
                key,
            )
        assert (row["policy_trips"], row["reference_trips"]) == (
            was["policy_trips"],
            was["reference_trips"],
        ), row["scenario"]
    assert set(want) == {row["scenario"] for row in got["scenarios"]}


def _rescore_rtol(task: str, line: str, key: str) -> float:
    if key == "J_policy" and (task, line) in FLIPS:
        return STEP_RTOL
    return RESCORE_RTOL.get(task, STEP_RTOL)


#: 22 to 77 s a case on one bob core, compilation included: medium.
@pytest.mark.records
@pytest.mark.medium
@pytest.mark.parametrize("line", ["nothing", "expert"])
@pytest.mark.parametrize("task", sorted(FROZEN))
def test_a_frozen_tasks_lines_score_as_its_v1_record_says(task, line):
    """A frozen task never changes (item 9), and its manifest fingerprints the
    scoring as data only. So doing nothing and the reference (``expert``), scored
    again through ``tg.score`` on the record's seeds by the record command's own
    line builder, cost per scenario what the v1 record says, with the same trips:
    a change to the evaluation's code, the rollout or the reference's stepping
    shows here. A change inside the MPC alone does not (owner, picker 2026-11-29,
    "Re-aim it at v1 tasks"). A line in ``OWN_STACK`` is held here to its trips
    and scenarios unless this is the stack that recorded it; its costs are held
    on that stack (``test_a_frozen_line_scores_as_recorded_on_its_own_stack``).
    A scenario in ``TRIPS_ONLY`` is held to its trips on every stack."""
    own = _own_stack(v1.record(task)["lines"][line])
    _rescore(task, line, costs=(task, line) not in OWN_STACK or own)


#: Doing nothing on wind_turbine took about 4 min on one bob core.
@pytest.mark.own_stack
@pytest.mark.medium
@pytest.mark.parametrize("task, line", sorted(OWN_STACK))
def test_a_frozen_line_scores_as_recorded_on_its_own_stack(task, line):
    """A line in ``OWN_STACK``, on the Python and the JAX that recorded it, costs
    per scenario what its v1 record says, at the usual tolerance, with the same
    trips. Elsewhere it skips: CI runs it in the own-stack job, on Python 3.14
    from the lock, which fails on a skip."""
    if task not in FROZEN:
        pytest.skip(f"{task} is not frozen")
    line_rec = v1.record(task)["lines"][line]
    if not _own_stack(line_rec):
        pytest.skip(f"{task}'s {line} was recorded on {line_rec.get('stack')}")
    _rescore(task, line, costs=True)


@pytest.mark.parametrize("task", sorted(FROZEN))
def test_a_frozen_task_is_registered_on_import(task):
    assert gymnasium.spec(v1.gym_id(task)).kwargs["task"] == task


@pytest.fixture
def frozen_first_order(tmp_path):
    v1.freeze("first_order", root=tmp_path)
    return tmp_path


def test_a_frozen_task_matches_its_manifest(frozen_first_order):
    assert v1.changes("first_order", frozen_first_order) == []
    stored = json.loads((frozen_first_order / "first_order.json").read_text())
    assert stored["id"] == "TargetGym/first_order-v1"
    assert stored["stamp"] == REGISTRY["first_order"].versioned_name


def test_a_parameter_that_moves_moves_the_plant(frozen_first_order, monkeypatch):
    """The scored lag goes from 0.5 s to 0.6 s."""
    spec_type = type(REGISTRY["first_order"])
    scored = spec_type.make_test_params

    def slower(self, **overrides):
        return scored(self, **{"tau": 0.6, **overrides})

    monkeypatch.setattr(spec_type, "make_test_params", slower)
    assert "plant" in v1.changes("first_order", frozen_first_order)


def test_new_scoring_seeds_move_the_scoring_alone(frozen_first_order, monkeypatch):
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", tuple(range(200, 211)))
    assert v1.changes("first_order", frozen_first_order) == ["scoring"]


def test_retuned_gains_move_the_reference_alone(
    frozen_first_order, tmp_path_factory, monkeypatch
):
    gains = json.loads(provenance.GAINS_PATH.read_text())
    gains["first_order"]["Kp"] *= 1.1
    path = tmp_path_factory.mktemp("gains") / "pid_gains.json"
    path.write_text(json.dumps(gains))
    monkeypatch.setattr(provenance, "GAINS_PATH", path)
    assert v1.changes("first_order", frozen_first_order) == ["reference"]


def test_a_frozen_task_is_never_frozen_again(frozen_first_order):
    with pytest.raises(FileExistsError, match="first_order-v2"):
        v1.freeze("first_order", root=frozen_first_order)


@pytest.fixture
def registered(frozen_first_order):
    ids = v1.register(frozen_first_order)
    yield frozen_first_order
    for i in ids:
        gymnasium.registry.pop(i, None)


def test_gymnasium_makes_a_frozen_task_on_its_scored_episode(registered):
    env = gymnasium.make("TargetGym/first_order-v1")
    _, scored = tg.make("first_order")
    assert vars(env.unwrapped.env_params) == vars(scored)
    obs, _ = env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape and np.isfinite(reward)


def test_gymnasium_refuses_a_frozen_task_whose_tree_moved(registered, monkeypatch):
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", tuple(range(200, 211)))
    with pytest.raises(v1.FrozenTaskChanged, match="scoring"):
        gymnasium.make("TargetGym/first_order-v1")


def test_a_task_whose_reference_is_stale_is_not_frozen(tmp_path, monkeypatch):
    """hvac's reference is frozen on its plant's stamp; with the comfort band's
    floor moved from 21 C to 20.5 C, it no longer describes the plant."""
    spec_type = type(REGISTRY["hvac"])
    scored = spec_type.make_test_params

    def moved(self, **overrides):
        if self.name == "hvac":
            overrides = {"band_low": 20.5, **overrides}
        return scored(self, **overrides)

    monkeypatch.setattr(spec_type, "make_test_params", moved)
    with pytest.raises(reference.StaleReference):
        v1.freeze("hvac", root=tmp_path)


@pytest.mark.medium
@pytest.mark.parametrize("task", charter.FLAGSHIP)
def test_a_scored_task_is_made_on_the_episode_its_score_runs(task, tmp_path):
    """With a manifest as ``freeze`` writes it, each scored task is made on its
    reference's configuration of its heaviest scenario (``Reference.params``),
    or on its scored run, and passes Gymnasium's own checker."""
    from gymnasium.utils.env_checker import check_env

    from target_gym import scoring_runs

    (tmp_path / f"{task}.json").write_text(json.dumps(v1.manifest(task)))
    env = v1.make(task, root=tmp_path)
    heaviest = next(iter(v1.scenario_names(task)))
    if task in scoring_runs.PROTOCOLS:
        steps = scoring_runs.scored_steps(task)
        assert env.env_params.max_steps_in_episode == steps
    else:
        changed = reference.changes(reference.load(task))
        expected = tg.make(task, scenario=heaviest, **changed)[1]
        assert vars(env.env_params) == vars(expected)
    check_env(env, skip_render_check=True)


def test_crediting_the_window_edge_moves_the_scoring_alone(
    frozen_first_order, monkeypatch
):
    """The edge charge's credit (``Evaluation.edge_credit``, pH's since PR 320)
    is part of how a task is scored."""
    from target_gym import evaluation

    declared = evaluation.of(REGISTRY["first_order"])
    credited = dataclasses.replace(declared, edge_credit=not declared.edge_credit)
    monkeypatch.setattr(evaluation, "of", lambda spec: credited)
    assert v1.changes("first_order", frozen_first_order) == ["scoring"]


def test_every_field_of_a_runs_protocol_but_its_line_seeds_is_scoring(monkeypatch):
    """A task scored on runs, the reactor: each field of its protocol moves the
    scoring, its end charge and its credit (PR 329) included, but the charter
    lines' seed counts and the source's text do not."""
    from target_gym import scoring_runs

    base = scoring_runs.PROTOCOLS["reactor"]

    def scoring(**changed):
        protocol = dataclasses.replace(base, **changed)
        monkeypatch.setitem(scoring_runs.PROTOCOLS, "reactor", protocol)
        return v1.manifest("reactor")["parts"]["scoring"]

    before = scoring()
    assert scoring(edge_credit=not base.edge_credit) != before
    assert scoring(edge_charge=None if base.edge_charge else "stored_value") != before
    assert scoring(days=base.days + 1) != before
    for line in ("seeds", "more", "first"):
        assert scoring(**{line: getattr(base, line) + 1}) == before, line
    assert scoring(source="another") == before
