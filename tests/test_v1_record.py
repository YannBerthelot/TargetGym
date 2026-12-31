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
  and the expert beats doing nothing (item 6);
- each line names the Python and the JAX it ran on (owner, 2026-11-30);
- an MPC line runs on the first 4 of the record's seeds of each scenario, against
  the expert on the same windows, and says which (owner, 2026-12-05, "4 MPC
  seeds per scenario"); every other line runs on all of them.

The end-to-end tests run on cstr, a scored task, against a stand-in reference,
the shipped expert frozen on today's plant into a temporary folder, so they do not
depend on the frozen reference being current. They ran on pH until pH left the
scored suite (owner, 2026-11-29).
"""

import importlib
import json
import pathlib
import shutil
import sys

import pytest

import target_gym as tg
from target_gym import charter, provenance, reference, v1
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


# Line stamps (owner, 2026-12-27, "Stamp the record lines"): a recorded expert
# or MPC line carries the fingerprint of the code it ran (the expert's, the MPC
# line's); the records check and the results page read the line stale once the
# tree's fingerprint for it differs, or when the line carries none. The other
# lines run no code of their own beyond the task's parts, so this never stales
# them.
CODE = {"expert": "e1", "mpc": "m1"}


def _stamped(**fingerprints):
    rec = _complete()
    for line, fingerprint in fingerprints.items():
        rec["lines"][line]["fingerprint"] = fingerprint
    return rec


def test_lines_stamped_with_the_trees_code_are_current():
    assert v1.stale_lines(_stamped(expert="e1", mpc="m1"), CODE) == []


def test_a_line_whose_code_moved_is_stale():
    assert v1.stale_lines(_stamped(expert="e1", mpc="m0"), CODE) == ["mpc"]


def test_a_code_line_with_no_stamp_is_stale_and_a_codeless_line_never_is():
    assert v1.stale_lines(_complete(), CODE) == ["expert", "mpc"]


# A line's per-scenario ``room`` is the task's room on that scenario: the
# per-scenario saving of the room line, the best of the MPC's and the learned
# agents' savings (scorecard.lines). Every line of one record reads the same
# room, refreshed whenever a line is written (pilot, 2026-12-29: two definitions
# on one record are a bug).


def _scored(line, saving, by_scenario):
    rows = [{"scenario": s, "saving": v, "room": 58.5} for s, v in by_scenario.items()]
    return {
        "saving": saving,
        "saving_ci": [saving - 0.1, saving + 0.1],
        "scenarios": rows,
    }


def test_the_room_by_scenario_is_the_best_room_lines_saving_on_each_scenario():
    # MPC saves 0.3 overall (0.5 on a, 0.1 on b); PPO 0.2; the expert, not a
    # room line, 0.9. The room is MPC's: 0.5 on a, 0.1 on b.
    rec = {
        "lines": {
            "expert": _scored("expert", 0.9, {"a": 0.9, "b": 0.9}),
            "mpc": _scored("mpc", 0.3, {"a": 0.5, "b": 0.1}),
            "ppo": _scored("ppo", 0.2, {"a": 0.2, "b": 0.2}),
        }
    }
    assert v1.room_by_scenario(rec) == {"a": 0.5, "b": 0.1}


def test_a_record_with_no_room_line_has_no_room_by_scenario():
    rec = {"lines": {"expert": _scored("expert", 0.9, {"a": 0.9})}}
    assert v1.room_by_scenario(rec) == {}


def test_every_line_of_a_written_record_reads_the_same_room(monkeypatch, tmp_path):
    # The record already holds MPC (0.5 on a) and an expert line whose copy reads
    # an older room (58.5). Recording PPO rewrites the record: every line's copy
    # then reads MPC's 0.5, and PPO's own too.
    old = {
        "task": "cstr",
        "parts": v1.manifest("cstr")["parts"],
        "stamp": v1.manifest("cstr")["stamp"],
        "lines": {
            "expert": _scored("expert", 0.0, {"a": 0.0}),
            "mpc": _scored("mpc", 0.3, {"a": 0.5}),
        },
    }
    (tmp_path / "cstr.json").write_text(json.dumps(old))
    new = _scored("ppo", 0.1, {"a": 0.1})
    new.update(J=1.0)
    monkeypatch.setattr(record_v1, "record_line", lambda *a, **k: dict(new))
    rec = record_v1.record("cstr", ["ppo"], seeds=[200], root=tmp_path)
    rooms = {
        line: [row["room"] for row in got["scenarios"]]
        for line, got in rec["lines"].items()
    }
    assert rooms == {"expert": [0.5], "mpc": [0.5], "ppo": [0.5]}
    on_disk = json.loads((tmp_path / "cstr.json").read_text())
    assert on_disk["lines"]["expert"]["scenarios"][0]["room"] == 0.5


def test_the_trees_line_code_is_the_experts_and_the_mpc_lines_fingerprint():
    spec = REGISTRY["cstr"]
    assert v1.line_fingerprints("cstr") == {
        "expert": provenance.expert_fingerprint(spec),
        "mpc": provenance.mpc_line_fingerprint(spec),
    }


def _freeze_stand_in(folder, monkeypatch):
    """cstr's shipped expert frozen on today's plant into ``folder``, which
    ``reference`` then reads."""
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
    reference.write("cstr", frozen, folder)
    build, load = reference.build, reference.load
    monkeypatch.setattr(reference, "build", lambda task, root=folder: build(task, root))
    monkeypatch.setattr(reference, "load", lambda task, root=folder: load(task, root))


@pytest.fixture
def stand_in_reference(tmp_path, monkeypatch):
    """cstr's shipped expert as its reference, frozen on today's plant."""
    folder = tmp_path / "reference"  # apart from any manifest a test writes
    _freeze_stand_in(folder, monkeypatch)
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


# rl-api-8 (audit of 2026-12-25): a line keeps each run's per-seed costs,
# trips, travel and reversals, the travel and reversal ratios and the trip
# split. The stand-in reference is the expert, so the expert's line moves its
# actuators exactly as much as the reference does.
@pytest.mark.medium
def test_a_line_keeps_its_episodes_and_its_actuator_ratios(
    stand_in_reference, tmp_path
):
    rec = record_v1.record("cstr", ["expert"], seeds=SEEDS, root=tmp_path / "rec")
    line = rec["lines"]["expert"]
    assert set(line["episodes"]) == set(tg.list_scenarios("cstr"))
    for ep in line["episodes"].values():
        assert len(ep["policy"]) == len(ep["policy_trips"]) == len(SEEDS)
        assert ep["policy_travel"] == ep["reference_travel"]
    assert line["travel_ratio"] == 1.0 and line["reversal_ratio"] == 1.0
    assert line["ratio_runs_dropped"] == 0
    assert line["trip_split"]["saving_trip_free"] == 0.0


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
    # Each line names the stack it ran on (owner, 2026-11-30).
    import platform

    import jax

    stack = {"python": platform.python_version(), "jax": jax.__version__}
    assert nothing["stack"] == expert["stack"] == stack
    # Each code line carries its code's stamp (owner, 2026-12-27).
    assert expert["fingerprint"] == v1.line_fingerprints("cstr")["expert"]
    assert "fingerprint" not in nothing
    again = v1.record("cstr", tmp_path / "rec")
    assert again["lines"].keys() == {"nothing", "expert"}
    assert "mpc not recorded" in v1.ready(again, rec["parts"])


def test_an_mpc_line_runs_four_seeds_a_scenario():
    assert record_v1.LINE_SEEDS == {"mpc": 4}
    assert record_v1.line_seeds("hvac", "mpc", 10) == 4
    assert record_v1.line_seeds("hvac", "expert", 10) == 10


def test_a_tasks_own_line_size_overrides_the_default(monkeypatch):
    """A task whose owner picked more MPC seeds than the default four names them
    in ``TASK_LINE_SEEDS``, one entry per task that its build adds: that task's
    line runs them, never more than the record has, and every other task keeps
    the default."""
    monkeypatch.setitem(record_v1.TASK_LINE_SEEDS, "stand_in", {"mpc": 10})
    assert record_v1.line_seeds("stand_in", "mpc", 10) == 10
    assert record_v1.line_seeds("stand_in", "mpc", 6) == 6
    assert record_v1.line_seeds("stand_in", "expert", 10) == 10
    assert record_v1.line_seeds("hvac", "mpc", 10) == 4


def test_glass_furnaces_mpc_line_runs_the_owners_ten_seeds():
    """The owner's pick of 2026-12-06, "Run seeds 204 to 209": glass_furnace's room
    is read on seeds 200 to 209 of every scenario, so its MPC line keeps all ten."""
    assert record_v1.line_seeds("glass_furnace", "mpc", 10) == 10
    assert record_v1.line_seeds("glass_furnace", "expert", 10) == 10


def test_the_kilns_mpc_line_runs_every_seed_by_the_owners_pick():
    """The owner's pick for cement_kiln (2026-12-06, "10 seeds, every step"):
    its MPC line runs all ten scoring seeds, not the default four."""
    assert record_v1.line_seeds("cement_kiln", "mpc", 10) == 10


@pytest.mark.medium
def test_a_line_sized_to_fewer_seeds_runs_the_first_and_says_so(
    stand_in_reference, tmp_path, monkeypatch
):
    """Stood in by doing nothing on the first of two seeds: its line holds what
    scoring it on that seed alone gives, and names the seed; the expert's line,
    on both, names none, and the record keeps both as its seeds."""
    monkeypatch.setattr(record_v1, "LINE_SEEDS", {"nothing": 1})
    rec = record_v1.record(
        "cstr", ["nothing", "expert"], seeds=SEEDS, root=tmp_path / "rec"
    )
    nothing, expert = rec["lines"]["nothing"], rec["lines"]["expert"]
    assert rec["seeds"] == list(SEEDS)
    assert nothing["seeds"] == [SEEDS[0]] and "seeds" not in expert
    alone = record_v1.record_line("cstr", "nothing", seeds=SEEDS[:1])

    # The per-scenario room is the record's, not the scoring's (owner,
    # 2026-12-30, "Edit the assertion"): compared apart, below.
    def scored(rows):
        return [{k: v for k, v in row.items() if k != "room"} for row in rows]

    assert scored(nothing["scenarios"]) == scored(alone["scenarios"])
    assert nothing["J"] == alone["J"]
    # This record holds no MPC or learned line, so it has no room yet.
    for line in rec["lines"].values():
        assert [row["room"] for row in line["scenarios"]] == [
            charter.NOT_MEASURED for _ in line["scenarios"]
        ]


@pytest.mark.medium
def test_a_task_its_record_does_not_show_ready_is_not_frozen(
    stand_in_reference, tmp_path
):
    with pytest.raises(v1.NotReady, match="no v1 record"):
        v1.freeze("cstr", root=tmp_path, records=tmp_path / "none")


# An MPC line recorded in parallel (contract, the pilot's conditions of
# 2026-11-29). ``--episodes`` runs named episodes of a host line, each through
# the path ``tg.score`` takes (``scorecard._scenario_run``), and saves each one
# at <root>/<task>/<line>/<scenario>_<seed>_<host>.json: its task, line,
# scenario, seed, the tree's parts, the line's code, the commit, the host and
# the episode, with its cost at ["episode"]["cost"]. ``--assemble`` records the
# line from saved results alone, and refuses a missing episode, one saved twice,
# a result of other parts or another scoring; the line lists its hosts, since
# results are bit-identical only on one CPU. A plain run is unchanged.

JOBS = [(s, seed) for s in tg.list_scenarios("cstr") for seed in SEEDS]


@pytest.fixture(scope="module")
def saved_once(tmp_path_factory):
    """Every episode of cstr's ``nothing`` line on SEEDS, run once, read-only."""
    with pytest.MonkeyPatch.context() as mp:
        folder = tmp_path_factory.mktemp("reference")
        _freeze_stand_in(folder, mp)
        root = tmp_path_factory.mktemp("episodes")
        record_v1.run_episodes("cstr", "nothing", JOBS, root=root)
    return root


@pytest.fixture
def saved(saved_once, tmp_path, stand_in_reference):
    """A copy of ``saved_once`` the test may change, beside the stand-in."""
    copy = tmp_path / "episodes"
    shutil.copytree(saved_once, copy)
    return copy


def _results(root):
    return sorted((root / "cstr" / "nothing").glob("*.json"))


def _assembled(saved, tmp_path, name="rec"):
    rec = record_v1.record(
        "cstr", ["nothing"], seeds=SEEDS, root=tmp_path / name, assemble=saved
    )
    return rec["lines"]["nothing"]


def _edit(path, change):
    result = json.loads(path.read_text())
    change(result)
    path.write_text(json.dumps(result))


@pytest.mark.medium
def test_a_line_assembled_from_saved_episodes_is_the_line_run_in_one_process(
    saved, tmp_path, monkeypatch
):
    monkeypatch.setattr(record_v1, "EPISODES", tmp_path / "untouched")
    whole = record_v1.record("cstr", ["nothing"], seeds=SEEDS, root=tmp_path / "a")
    assert not (tmp_path / "untouched").exists()  # a plain run saves nothing
    pieced = _assembled(saved, tmp_path)
    a = whole["lines"]["nothing"]
    assert pieced["J"] == a["J"]
    assert pieced["saving_ci"] == a["saving_ci"]
    assert pieced["episodes"]["one_host"]


@pytest.mark.medium
def test_the_assembled_line_reads_the_saved_results(saved, tmp_path):
    before = _assembled(saved, tmp_path, "a")
    # One saved episode made dearer by 1 a step: the scenario's mean moves by
    # 1 / 2 seeds, and J by the scenario's weight times that.
    first = _results(saved)[0]
    scenario = json.loads(first.read_text())["scenario"]
    _edit(first, lambda r: r["episode"].update(cost=r["episode"]["cost"] + 1.0))
    after = _assembled(saved, tmp_path, "b")
    weight = {r["scenario"]: r["weight"] for r in before["scenarios"]}[scenario]
    assert after["J"] - before["J"] == pytest.approx(weight / len(SEEDS), rel=1e-6)


@pytest.mark.medium
def test_the_assembler_refuses_a_missing_episode(saved, tmp_path):
    _results(saved)[0].unlink()
    with pytest.raises(ValueError, match="missing"):
        _assembled(saved, tmp_path)


@pytest.mark.medium
def test_the_assembler_refuses_an_episode_saved_twice(saved, tmp_path):
    first = _results(saved)[0]
    twin = first.with_name(first.name.replace(".json", "_elsewhere.json"))
    shutil.copy(first, twin)
    _edit(twin, lambda r: r["host"].update(name="elsewhere"))
    with pytest.raises(ValueError, match="twice"):
        _assembled(saved, tmp_path)


@pytest.mark.medium
def test_the_assembler_refuses_a_result_of_other_parts(saved, tmp_path):
    _edit(_results(saved)[0], lambda r: r["parts"].update(plant="another plant"))
    with pytest.raises(ValueError, match="other parts"):
        _assembled(saved, tmp_path)


@pytest.mark.medium
def test_the_assembler_refuses_results_of_another_scoring(saved, tmp_path):
    for path in _results(saved):
        _edit(path, lambda r: r["parts"].update(scoring="another scoring"))
    with pytest.raises(ValueError, match="another scoring"):
        _assembled(saved, tmp_path)


@pytest.mark.medium
def test_a_line_run_on_two_hosts_says_so(saved, tmp_path):
    _edit(_results(saved)[0], lambda r: r["host"].update(name="elsewhere"))
    line = _assembled(saved, tmp_path)
    assert not line["episodes"]["one_host"]
    assert len(line["episodes"]["hosts"]) == 2


def test_a_saved_episode_carries_its_cost_by_term(saved_once):
    # Each reward term's mean a step over the scored window, with the edge
    # charge where the task has one, adds up to the episode's cost: the figures
    # a card's breakdown reads.
    for path in _results(saved_once):
        episode = json.loads(path.read_text())["episode"]
        assert sum(episode["terms"].values()) == pytest.approx(
            episode["cost"], rel=1e-9, abs=1e-12
        )


# A job killed and run again (owner, 2026-12-09: "Can we make it default to have
# checkpoints to prevent data loss on long runs?"). Contract, from the pilot's
# brief: run again, the same ``--episodes`` command keeps each episode this host
# already saved on the tree's parts and code and runs it no more; an episode saved
# on other parts is run again. Given a checkpoint folder, an episode in flight
# resumes from its last save (``target_gym.checkpoint``), as the episode never
# interrupted, and leaves no checkpoint once it is saved.


class Killed(Exception):
    """The job killed at a policy call."""


CALLS: list[int] = []  # the policy calls of the latest run, outside its memory
KILL_AT: list[int] = []  # the call the job is killed at, if any, outside it too


class KilledAt:
    """``policy``, killed at call ``KILL_AT`` of a run."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        CALLS.append(1)
        if KILL_AT and len(CALLS) == KILL_AT[0]:
            raise Killed
        return self.policy(obs)


def _host_expert(task):
    """cstr's expert run on the host as its ``mpc`` line."""
    from target_gym.api import as_policy

    return {
        s: KilledAt(as_policy(tg.make_expert(task))) for s in tg.list_scenarios(task)
    }


@pytest.mark.medium
def test_a_killed_episodes_job_run_again_resumes_its_episode_in_flight(
    stand_in_reference, tmp_path, monkeypatch
):
    from target_gym import checkpoint

    job = [("normal", 200)]
    monkeypatch.setitem(record_v1.HOST_LINES, "mpc", _host_expert)
    KILL_AT.clear()
    CALLS.clear()
    record_v1.run_episodes("cstr", "mpc", job, root=tmp_path / "whole")
    steps = len(CALLS)

    ckpts = tmp_path / "checkpoints"
    monkeypatch.setattr(checkpoint, "EVERY_S", 0.0)  # a save after every step
    KILL_AT.append(5)
    CALLS.clear()
    with pytest.raises(Killed):
        record_v1.run_episodes("cstr", "mpc", job, tmp_path / "eps", ckpts)
    monkeypatch.setattr(checkpoint, "EVERY_S", float("inf"))
    KILL_AT.clear()
    CALLS.clear()
    record_v1.run_episodes("cstr", "mpc", job, tmp_path / "eps", ckpts)

    assert len(CALLS) == steps - 4  # four steps were saved before the kill
    (whole,) = (tmp_path / "whole" / "cstr" / "mpc").glob("*.json")
    (resumed,) = (tmp_path / "eps" / "cstr" / "mpc").glob("*.json")
    episode = json.loads(resumed.read_text())["episode"]
    assert episode == json.loads(whole.read_text())["episode"]
    assert not [p for p in ckpts.rglob("*") if p.is_file()]


@pytest.mark.medium
def test_a_rerun_keeps_the_episodes_this_host_saved(saved):
    first = _results(saved)[0]
    _edit(first, lambda r: r["episode"].update(cost=r["episode"]["cost"] + 1.0))
    kept = first.read_text()
    record_v1.run_episodes("cstr", "nothing", JOBS, root=saved)
    assert first.read_text() == kept


@pytest.mark.medium
def test_an_episode_saved_on_other_parts_is_run_again(saved):
    first = _results(saved)[0]
    _edit(first, lambda r: r["parts"].update(plant="another plant"))
    record_v1.run_episodes("cstr", "nothing", JOBS, root=saved)
    assert json.loads(first.read_text())["parts"] == v1.manifest("cstr")["parts"]


# An unscored task's lines (the pilot, 2026-12-08: a finished task has an
# observation-only MPC line, scored or not). Contract: a task outside
# ``charter.FLAGSHIP`` with a frozen reference (``data/reference/<task>.json``)
# is recorded in unscored mode: only the lines ``--lines`` names, on the same
# seeds, protocol and assembly, into ``v1.UNSCORED/<task>.json``, with no
# readiness check and no card. A task with neither is refused, and so is an
# unscored run that names no line. A scored task is recorded as before.


def test_a_task_outside_the_scored_set_with_a_frozen_reference_is_unscored():
    assert record_v1.mode("ph_neutralization") == "unscored"
    assert record_v1.mode("cstr") == "scored"
    with pytest.raises(ValueError, match="frozen reference"):
        record_v1.mode("first_order")


@pytest.mark.parametrize(
    "argv", [["first_order", "--lines", "expert"], ["ph_neutralization"]]
)
def test_the_recorder_refuses_a_task_with_no_reference_or_a_run_naming_no_line(
    argv,
):
    with pytest.raises(SystemExit):
        record_v1.main(argv)


def test_the_public_score_still_refuses_an_unscored_task():
    # Only the recorder's unscored mode measures one, for its own record: a
    # number for a task outside the scored set is never a published score.
    with pytest.raises(ValueError, match="not scored"):
        tg.score("ph_neutralization", tg.make_reference("ph_neutralization"))


@pytest.mark.medium
def test_an_unscored_tasks_lines_are_recorded_apart_with_no_readiness_or_card(
    tmp_path, monkeypatch, capsys
):
    from target_gym import charter

    monkeypatch.setattr(v1, "UNSCORED", tmp_path / "unscored")
    monkeypatch.setattr(v1, "RECORDS", tmp_path / "v1_records")
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", (200,))
    assert record_v1.main(["ph_neutralization", "--lines", "expert"]) == 0
    rec = json.loads((tmp_path / "unscored" / "ph_neutralization.json").read_text())
    assert rec["lines"].keys() == {"expert"}
    assert rec["seeds"] == [200]
    assert rec["lines"]["expert"]["saving"] == 0.0
    assert not (tmp_path / "v1_records").exists()
    out = capsys.readouterr().out
    assert "ready to freeze" not in out and "not ready" not in out
    assert "card:" not in out


# Where an observation-only MPC is built (the pilot, 2026-12-08). Contract: every
# module in a task's package is hashed (``provenance``: the plant stamp, or the
# oracle's or the expert's part by its name), so a builder added there moves a
# stamp. ``target_gym/observing/<task>.py`` is in no task's sources. The MPC
# line is built by ``observation_only_mpc(env, params, plan)`` from that module
# when the task has one, else from its package's ``oracle`` module, which may
# serve several tasks, on each scenario's params and the planner's; and the line's code stamp then covers that
# module too, so a saved episode of another builder is refused. With no such
# module the stamp is the oracle's fingerprint, as before.


def test_no_task_hashes_the_observing_folder():
    for name, spec in REGISTRY.items():
        for path in (
            *provenance.expert_sources(spec),
            *provenance.oracle_sources(spec),
        ):
            assert provenance.OBSERVING not in path.parents, (name, path)


def _stand_in_module(monkeypatch, name, build=None):
    """``name`` in ``sys.modules`` for the test: ``build`` as its
    ``observation_only_mpc``, or no builder at all."""
    import types

    module = types.ModuleType(name)
    if build is not None:
        module.observation_only_mpc = build
    monkeypatch.setitem(sys.modules, name, module)


def _stand_in_builder(monkeypatch, task, build):
    _stand_in_module(monkeypatch, f"target_gym.observing.{task}", build)


def test_the_line_takes_its_builder_from_the_tasks_observing_module(monkeypatch):
    _stand_in_builder(monkeypatch, "ph_neutralization", lambda e, p, plan: (p, plan))
    built = record_v1.mpc("ph_neutralization")
    assert built.keys() == set(v1.scenario_names("ph_neutralization"))
    params, plan = built["buffer_loss"]
    assert float(params.q2_nominal) == 0.0  # the buffer-loss scenario's own
    assert float(params.sensor_noise_scale) == 1.0
    assert float(plan.sensor_noise_scale) == 0.0  # the planner's, noise zeroed


def test_a_tasks_own_observing_module_wins_over_its_packages_oracle(monkeypatch):
    def own(env, params, plan):
        return "own"

    _stand_in_builder(monkeypatch, "cstr", own)
    assert record_v1._builder("cstr") is own


def test_a_package_oracle_serving_several_tasks_builds_only_those_without_their_own(
    monkeypatch,
):
    """One oracle module for a package of several tasks (plane3d: heading, circle,
    figure8 and the racetrack): a task with its own observing module takes that
    one, the others the package's, and a module with no builder counts as none."""

    def package(env, params, plan):
        return "package"

    def heading(env, params, plan):
        return "heading"

    _stand_in_module(monkeypatch, "target_gym.plane3d.oracle", package)
    _stand_in_builder(monkeypatch, "plane3d_heading", heading)
    _stand_in_module(monkeypatch, "target_gym.observing.plane3d_circle")
    assert record_v1._builder("plane3d_heading") is heading
    assert record_v1._builder("plane3d_circle") is package


def test_an_mpc_line_built_outside_its_package_stamps_that_module_too(
    tmp_path, monkeypatch
):
    spec = REGISTRY["ph_neutralization"]
    oracle = provenance.oracle_fingerprint(spec)
    monkeypatch.setattr(provenance, "OBSERVING", tmp_path / "observing")

    def code():
        return record_v1.Saving("ph_neutralization", "mpc", tmp_path).stamp["code"]

    assert code() == oracle  # no module of its own there
    (tmp_path / "observing").mkdir()
    builder = tmp_path / "observing" / "ph_neutralization.py"
    builder.write_text("def observation_only_mpc(env, params, plan):\n    return 1\n")
    one = code()
    builder.write_text("def observation_only_mpc(env, params, plan):\n    return 2\n")
    assert one != oracle and code() not in (one, oracle)


def test_a_helper_moves_the_stamp_of_every_builder_importing_it_and_no_other(
    tmp_path, monkeypatch
):
    """A module of ``observing/`` that a task's builder imports, directly or
    through another helper, absolutely or relatively, is covered by that task's
    MPC line stamp, and by no other task's (the pilot, 2026-12-08: three 3D
    aircraft builders share one helper)."""
    folder = tmp_path / "observing"
    folder.mkdir()
    monkeypatch.setattr(provenance, "OBSERVING", folder)
    deeper, shared = folder / "_deeper.py", folder / "_shared.py"
    deeper.write_text("K = 1\n")
    shared.write_text("from target_gym.observing._deeper import K\n\nJ = K\n")
    (folder / "ph_neutralization.py").write_text(
        "from ._shared import J\n\n\ndef observation_only_mpc(env, params, plan):\n"
        "    return J\n"
    )
    (folder / "compressor_surge.py").write_text(
        "def observation_only_mpc(env, params, plan):\n    return 0\n"
    )

    def stamps():
        return tuple(
            provenance.mpc_line_fingerprint(REGISTRY[t])
            for t in ("ph_neutralization", "compressor_surge")
        )

    first = stamps()
    shared.write_text("from target_gym.observing._deeper import K\n\nJ = K + 1\n")
    second = stamps()
    assert second[0] != first[0] and second[1] == first[1]
    deeper.write_text("K = 2\n")
    third = stamps()
    assert third[0] != second[0] and third[1] == second[1]
