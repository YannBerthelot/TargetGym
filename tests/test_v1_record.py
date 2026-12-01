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
- each line names the Python and the JAX it ran on (owner, 2026-11-30), and a
  line run on a GPU names the GPU: its model, the CUDA and driver versions and
  whether XLA's deterministic GPU ops were on (owner, 2026-12-01).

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
    again = v1.record("cstr", tmp_path / "rec")
    assert again["lines"].keys() == {"nothing", "expert"}
    assert "mpc not recorded" in v1.ready(again, rec["parts"])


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
# Each saved result names the stack it ran on (``record_v1.stack``), and
# ``--assemble`` refuses episodes run on different stacks: never CPU and GPU
# episodes in one line (owner, 2026-12-01). The line names its episodes' stack.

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


def test_batch_runs_only_with_episodes(capsys):
    # --batch steps a run's episodes in lockstep (target_gym.lockstep): it is a
    # way to run --episodes, so it is refused without them.
    with pytest.raises(SystemExit):
        record_v1.main(["cstr", "--lines", "mpc", "--batch", "2"])
    refusal = capsys.readouterr().err
    assert "--batch" in refusal and "--episodes" in refusal
    assert "unrecognized" not in refusal


@pytest.mark.medium
def test_batched_episodes_are_saved_as_the_serial_ones_and_say_so(
    saved_once, tmp_path, stand_in_reference
):
    # Doing nothing makes no solve, so its episodes run batched are the serial
    # ones exactly; each saved result names its batch, and the line assembled
    # from them lists the batch with the host.
    root = tmp_path / "batched"
    record_v1.run_episodes("cstr", "nothing", JOBS, root=root, batch=2)
    batched, serial = _results(root), _results(saved_once)
    assert [p.name for p in batched] == [p.name for p in serial]
    for b, s in zip(batched, serial):
        b, s = json.loads(b.read_text()), json.loads(s.read_text())
        assert b["batch"] == 2 and "batch" not in s
        assert b["episode"] == s["episode"]
    line = _assembled(root, tmp_path)
    assert line["episodes"]["one_host"]
    assert all("batch 2" in host for host in line["episodes"]["hosts"])


#: A stack as a GPU process names it (``record_v1.stack``), for the tests that
#: put one on saved results.
GPU_STACK = {
    "python": "3.14.10",
    "jax": "0.11.2",
    "gpu": {
        "model": "NVIDIA L40S",
        "cuda": "12.9",
        "driver": "580.178.04",
        "deterministic": True,
    },
}


def test_each_saved_episode_names_the_stack_it_ran_on(saved_once):
    stack = record_v1.stack()
    for path in _results(saved_once):
        assert json.loads(path.read_text())["stack"] == stack


@pytest.mark.medium
def test_an_assembled_line_names_its_episodes_stack(saved, tmp_path):
    # The episodes ran on a GPU; the line is assembled on this CPU process, and
    # names the GPU stack its episodes ran on.
    for path in _results(saved):
        _edit(path, lambda r: r.update(stack=GPU_STACK))
    assert _assembled(saved, tmp_path)["stack"] == GPU_STACK


def _gpu(**change):
    return {**GPU_STACK, "gpu": {**GPU_STACK["gpu"], **change}}


@pytest.mark.medium
@pytest.mark.parametrize(
    "other",
    [
        GPU_STACK,  # a GPU episode among CPU ones
        {"python": "3.14.10", "jax": "0.6.2"},  # another JAX
    ],
    ids=["gpu-among-cpu", "other-jax"],
)
def test_the_assembler_refuses_episodes_run_on_different_stacks(saved, tmp_path, other):
    _edit(_results(saved)[0], lambda r: r.update(stack=other))
    with pytest.raises(ValueError, match="different stacks"):
        _assembled(saved, tmp_path)


@pytest.mark.medium
@pytest.mark.parametrize(
    "other",
    [
        _gpu(model="NVIDIA A100-SXM4-80GB"),
        _gpu(cuda="12.8"),
        _gpu(driver="570.86.15"),
        _gpu(deterministic=False),
    ],
    ids=["model", "cuda", "driver", "deterministic"],
)
def test_the_assembler_refuses_gpu_episodes_of_different_gpus(saved, tmp_path, other):
    paths = _results(saved)
    for path in paths:
        _edit(path, lambda r: r.update(stack=GPU_STACK))
    _edit(paths[-1], lambda r: r.update(stack=other))
    with pytest.raises(ValueError, match="different stacks"):
        _assembled(saved, tmp_path)


def test_a_gpu_is_named_by_model_cuda_driver_and_the_deterministic_flag():
    # JAX's GPU backend gives CUDA's version as "cuda <major * 1000 + minor * 10>"
    # (12.9 as "cuda 12090", as on bob's L40S, JAX 0.11.2, 2026-12-01).
    named = record_v1.gpu(
        "NVIDIA L40S",
        "cuda 12090",
        "580.178.04",
        "--xla_force_host_platform_device_count=1 --xla_gpu_deterministic_ops=true",
    )
    assert named == GPU_STACK["gpu"]


@pytest.mark.parametrize(
    "flags, on",
    [
        ("", False),
        ("--xla_gpu_deterministic_ops=true", True),
        ("--xla_gpu_deterministic_ops", True),  # a bare boolean flag is on
        ("--xla_gpu_deterministic_ops=false", False),
        ("--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false", False),
        ("--xla_gpu_deterministic_ops_extra=true", False),  # another flag
    ],
)
def test_the_deterministic_flag_is_read_from_xla_flags(flags, on):
    assert record_v1.gpu("m", "cuda 12090", None, flags)["deterministic"] is on
