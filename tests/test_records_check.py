"""The checks a ``re-record`` fixes run in a CI job of their own, ``records``.

They fail whenever a change leaves a recorded row stale, which says nothing
about whether the change is right. Kept apart, a stale record fails the
``records`` check alone, and a failing test job always means a real bug.
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "python-app.yml"

#: Every test that reads the rows the ``re-record`` label writes
#: (``baseline_returns.json`` and ``protocol_results.json``), by file.
RECORD_CHECKS = {
    "tests/experts/test_mpc_baselines.py": {
        "test_recorded_baseline_still_describes_this_tree",
        "test_mpc_controls_at_least_as_well_as_the_pid",
        "test_an_oracle_under_the_rule_beats_its_expert_on_every_seed",
    },
    "tests/test_reward_contract.py": {
        "test_recorded_protocol_row_still_describes_this_tree",
        "test_mpc_does_not_beat_a_measured_floor",
    },
    "tests/test_charter_records.py": {
        "test_each_charter_task_has_a_current_valid_record",
        "test_a_scored_task_has_its_lines_measured_and_is_accepted",
        "test_the_ceiling_never_costs_more_than_the_oracle_on_the_same_seed",
    },
}


def _marked_records(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any("mark.records" in ast.unparse(d) for d in node.decorator_list)
    }


def test_the_record_checks_and_only_they_are_marked():
    for rel, names in RECORD_CHECKS.items():
        assert _marked_records(ROOT / rel) == names, rel


def test_ci_runs_the_record_checks_in_their_own_job():
    runs = [line for line in WORKFLOW.read_text().splitlines() if "run: " in line]
    runs = [line for line in runs if "pytest" in line]
    own = [line for line in runs if "-m records" in line]
    assert len(own) == 1, own
    rest = [line for line in runs if line not in own]
    assert rest and all("not records" in line for line in rest), rest


def test_the_tests_wait_for_the_record_checks():
    """A stale record fails ``records`` alone, before the tests spend their
    runner minutes (the task brief, 2026-10-29): every job that runs pytest
    outside the ``records`` job needs it."""
    import yaml

    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    testing = [
        name
        for name, job in jobs.items()
        if name != "records"
        and any("pytest" in step.get("run", "") for step in job.get("steps", []))
    ]
    assert testing
    for name in testing:
        needs = jobs[name].get("needs", [])
        assert "records" in ([needs] if isinstance(needs, str) else needs), name


def test_a_stack_sensitive_line_is_held_on_its_own_stack_in_its_own_job():
    """wind_turbine's doing-nothing line is held to its v1 record on the stack
    that recorded it, and on the records job's stack to its trips and its
    scenarios only (owner, 2026-12-04, "Strict on its own stack"): a job of its
    own runs the ``own_stack`` tests on Python 3.14 from the lock, after
    ``records``, and fails on a skip, which would mean that stack did not
    install."""
    import yaml

    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    own = [
        name
        for name, job in jobs.items()
        if any("own_stack" in step.get("run", "") for step in job.get("steps", []))
    ]
    assert own == ["own-stack"], own
    job = jobs["own-stack"]
    assert job["env"]["UV_PYTHON"] == "3.14"
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert '-m "own_stack and not records"' in run
    assert "skipped" in run
