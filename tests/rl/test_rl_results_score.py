"""A learned result recorded from ``tg.score``'s output (audit of 2026-12-25,
rl-api-7).

Contract, from docs/rl-protocol.md sections 4 and 13 as rewritten for the v1
tasks: a result on a scored task is ``tg.score``'s comparison with the frozen
reference, so ``record_result(..., score=result)`` keeps the headline (the
saving, its interval, each run's saving and the rows per scenario) and stamps
the task's v1 parts (``v1.manifest``: plant, scoring and reference), so a
change to any of them marks the record stale, as a change of the environment
does. It refuses a score of another task, or one that leaves out a scenario
the score weighs. With no tracking returns, none are stored, and the episode is
the environment's own.
"""

from __future__ import annotations

import pytest

from target_gym import certified, rl_results, v1
from target_gym.registry import REGISTRY

TASK = "cstr"


def _score(task=TASK, scenarios=None):
    """A result in ``tg.score``'s shape (``scorecard.score``'s docstring), two
    training runs on one seed."""
    names = list(certified.weights(task)) if scenarios is None else scenarios
    return {
        "task": task,
        "seeds": [200],
        "saving": -0.25,
        "saving_ci": (-0.4, -0.1),
        "run_savings": [-0.2, -0.3],
        "worst": names[0],
        "probability_of_improvement": 0.1,
        "ties": 0.0,
        "scenarios": [
            {
                "scenario": s,
                "weight": 1.0 / len(names),
                "J_policy": 1.25,
                "J_reference": 1.0,
                "saving": -0.25,
                "policy_trips": 0,
                "reference_trips": 0,
            }
            for s in names
        ],
        "read_state": False,
    }


def _record(tmp_path, monkeypatch, score):
    monkeypatch.setattr(rl_results, "RL_RESULTS_PATH", tmp_path / "rl_results.json")
    return rl_results.record_result(
        env=TASK,
        algorithm="PPO",
        library="ajax",
        total_timesteps=204_800,
        score=score,
    )


def test_a_score_is_kept_with_the_tasks_v1_parts(tmp_path, monkeypatch):
    _record(tmp_path, monkeypatch, _score())
    stored = rl_results.load_results()[rl_results.result_key(TASK, "PPO")]
    assert stored["score"]["saving"] == -0.25
    assert stored["score"]["saving_ci"] == [-0.4, -0.1]
    assert stored["score"]["run_savings"] == [-0.2, -0.3]
    assert [r["scenario"] for r in stored["score"]["scenarios"]] == list(
        certified.weights(TASK)
    )
    now = v1.manifest(TASK)
    assert stored["v1"] == {"stamp": now["stamp"], "parts": now["parts"]}
    assert stored["returns"] == [] and stored["n_seeds"] == 0
    episode = int(REGISTRY[TASK].make_test_params().max_steps_in_episode)
    assert stored["episode_steps"] == episode
    assert rl_results.is_current(stored)


@pytest.mark.parametrize("part", ["plant", "scoring", "reference"])
def test_a_moved_v1_part_marks_a_score_stale(tmp_path, monkeypatch, part):
    record = _record(tmp_path, monkeypatch, _score())
    moved = {**record["v1"], "parts": {**record["v1"]["parts"], part: "older"}}
    assert not rl_results.is_current({**record, "v1": moved})


def test_a_score_of_another_task_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _record(tmp_path, monkeypatch, _score(task="hvac"))


def test_a_score_missing_a_scenario_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _record(tmp_path, monkeypatch, _score(scenarios=["normal"]))
