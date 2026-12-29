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

#: Every test that checks a recorded number against the tree (a v1 record, a
#: frozen reference, a certified value, a card), by file: the tests marked
#: ``records``. A mark added or dropped in these files is caught here.
RECORD_CHECKS: dict[str, set[str]] = {
    "tests/certified/test_certified.py": {
        "test_mc_on_a_records_seeds_is_the_record",
        "test_mc_on_a_records_seeds_reproduces_its_do_nothing_line",
    },
    "tests/certified/test_seed_set.py": {
        "test_the_seed_set_value_is_the_records",
        "test_wind_turbines_auto_value_is_mc_and_its_seed_set_value_its_record",
    },
    "tests/pc_gym/ph_neutralization/test_ph_capacity.py": {
        "test_draining_the_tanks_at_the_episodes_end_never_pays",
    },
    "tests/test_reference.py": {
        "test_a_reference_steps_like_an_expert_under_jit_and_vmap",
        "test_make_reference_costs_what_the_ladders_rung_cost_on_the_scoring_seeds",
        "test_the_reactors_reference_is_its_shipped_expert",
        "test_the_reference_and_the_charters_tasks_need_no_repository",
    },
    "tests/test_scorecard.py": {
        "test_a_frozen_tasks_lines_carry_the_room_its_card_shows",
        "test_a_full_state_policy_is_scored_and_said_to_read_the_state",
        "test_a_pure_policy_costs_the_same_compiled_and_on_the_host",
        "test_cstrs_lines_are_the_baselines_on_its_card",
        "test_score_policy_on_a_scored_task_is_the_charters_comparison",
        "test_the_reference_against_itself_saves_nothing_and_ties_every_seed",
        "test_the_result_keeps_every_episode_it_read",
        "test_the_scenario_table_adds_up_to_the_headline",
    },
    "tests/test_v1_freeze.py": {
        "test_a_frozen_tasks_lines_score_as_its_v1_record_says",
        "test_a_frozen_tasks_recorded_lines_ran_the_trees_code",
        "test_a_frozen_tasks_v1_record_was_taken_on_its_frozen_parts",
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
