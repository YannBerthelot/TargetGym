"""The scoring runner: every seed at once, compiled once (outside review L2).

Contract: for a policy in the experts' form (``memory = policy.reset(n)``, then
``action, memory = policy.step(memory, obs)``, pure), ``scorecard.rollouts`` runs
the episodes ``benchmark.run_policy`` runs on the same seeds: the same reset and
step keys, the same per-seed parameters (the compressor places its machine by
the seed), and an episode frozen once it terminates. It returns what each step
gave: the reward, whether the plant tripped, and the store's value on a plant
that stores what it buys (hvac), which an evaluation's edge charge reads.
``scorecard.episode_costs`` reads them as ``evaluation.episode_cost`` reads an
episode. The oracle is ``run_policy`` stepping the same controller one jitted
step at a time. Compiled as one program, XLA orders some of the plant's float32
arithmetic differently (flanders, 2026-11-27): a step's reward differed by up to
3e-5 of its size on compressor_surge, whose surge dynamics are the stiffest, and
by far less elsewhere; the scored costs of the four frozen references, over full
episodes on the scoring seeds, by at most 3.5e-6. Hence 1e-4 on a step's reward
and 1e-5 on an episode's cost.
"""

from __future__ import annotations

import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import evaluation, scorecard
from target_gym.benchmark import episodes_of, run_policy, task_info
from target_gym.registry import REGISTRY


class Stepped:
    """``expert`` stepped by ``run_policy``, one jitted step at a time."""

    name, oracle = "expert", False

    def __init__(self, expert):
        self.expert = expert
        self._step = jax.jit(jax.vmap(expert.step))

    def reset(self, key, obs, task):
        return self.expert.reset(task.n_episodes)

    def act(self, carry, obs, t):
        action, carry = self._step(carry, jnp.asarray(obs))
        return np.asarray(action, float), carry


def _both(name, steps, seeds, **over):
    spec = REGISTRY[name]
    env = spec.make_env()
    params = spec.make_test_params(max_steps_in_episode=steps, **over)
    expert = tg.make_expert(name)
    got = scorecard.rollouts(spec, params, expert, seeds)
    task = task_info(name, env, params, len(seeds))
    want = run_policy(Stepped(expert), env, params, task, seeds=list(seeds))
    return spec, got, want


# compressor_surge on the demand range the check was written on, 0.35 to 0.95: the
# default became the normal day (owner, 2026-11-27, review H1), where the expert's
# ringing valve (PHYSICS.md section 7) amplifies the rounding between a scan and
# step-by-step calls until seed 200's two runs part, after 23 steps.
@pytest.mark.parametrize(
    "name, over",
    [("compressor_surge", {"demand_range": (0.35, 0.95)}), ("cstr", {})],
)
def test_the_compiled_episodes_are_the_ones_run_policy_runs(name, over):
    _, got, want = _both(name, 40, (200, 201, 202), **over)
    np.testing.assert_allclose(got["reward"], want["reward"], rtol=1e-4, atol=1e-9)
    np.testing.assert_allclose(
        got["reward"].mean(axis=1), want["reward"].mean(axis=1), rtol=1e-5
    )
    np.testing.assert_array_equal(got["tripped"], want["tripped"])
    np.testing.assert_array_equal(got["length"], want["length"])


def test_a_plants_store_is_read_as_the_evaluation_reads_it():
    # hvac's evaluation scores days 4 to 10 and charges the store's change across
    # them once: 1152 steps of 15 min, the first 288 unscored.
    spec, got, want = _both("hvac", 1152, (200, 201))
    stored = want["records"]["stored_value"]
    np.testing.assert_allclose(got["stored_value"], stored, rtol=1e-5)
    ours = scorecard.episode_costs(spec, got)
    theirs = [evaluation.episode_cost(spec, e) for e in episodes_of(want)]
    np.testing.assert_allclose(ours, theirs, rtol=1e-5)


# ``tg.score`` (charter J4; outside review C1, owner's pickers 2026-11-27). These
# build the shipped frozen references, so they are ``records`` tests: they fail on a
# plant changed since the last freeze, as the recorded rows' tests do. Contract:
# the saving is ``1 - J_policy / J_reference`` with ``J = sum_s w_s mean(cost |
# s)`` over the scenarios' shares of operating time, the policy and the reference
# run on the same seeds and worlds, each cost read over the scored window; one row
# per scenario beside the headline; the record's lines as context; whether the
# policy read the state. A task outside the scored suite is refused.

SEEDS = (200, 201)


@pytest.fixture(scope="module")
def expert_on_hvac():
    return tg.score("hvac", tg.make_expert("hvac"), seeds=SEEDS)


@pytest.mark.medium
@pytest.mark.records
def test_the_reference_against_itself_saves_nothing_and_ties_every_seed():
    ref = tg.make_reference("hvac")
    out = tg.score("hvac", ref, seeds=SEEDS)
    assert out["saving"] == 0.0
    assert out["ties"] == pytest.approx(1.0)
    assert out["probability_of_improvement"] == 0.0
    assert all(row["J_policy"] == row["J_reference"] for row in out["scenarios"])


@pytest.mark.medium
@pytest.mark.records
def test_the_scenario_table_adds_up_to_the_headline(expert_on_hvac):
    out = expert_on_hvac
    rows = out["scenarios"]
    assert [r["scenario"] for r in rows] == list(tg.list_scenarios("hvac"))
    assert sum(r["weight"] for r in rows) == pytest.approx(1.0)
    j_policy = sum(r["weight"] * r["J_policy"] for r in rows)
    j_reference = sum(r["weight"] * r["J_reference"] for r in rows)
    assert out["saving"] == pytest.approx(1.0 - j_policy / j_reference, rel=1e-9)
    for r in rows:
        assert r["saving"] == pytest.approx(1.0 - r["J_policy"] / r["J_reference"])
    assert out["seeds"] == list(SEEDS)
    assert out["read_state"] is False
    assert out["reference"]["rung"] == tg.make_reference("hvac").rung
    assert set(out["lines"]) >= {"current", "J", "room"}
    # hvac is frozen, so its lines are its v1 record's: the README's +22.4 %
    # (TargetGym/hvac-v2; owner, 2026-12-28, "Approve both").
    assert out["lines"]["current"] is True
    assert out["lines"]["room"] == pytest.approx(0.224, abs=5e-4)
    for r in rows:
        assert r["room"] == out["lines"]["room_by_scenario"][r["scenario"]]


# rl-api-8 (audit of 2026-12-25; owner: "store per-run, per-seed costs, trips,
# travel and reversals ... from the next record"): the result keeps every
# episode it read, so an interval can be recomputed and chatter checked, in a
# form a record writes as JSON.
@pytest.mark.medium
@pytest.mark.records
def test_the_result_keeps_every_episode_it_read(expert_on_hvac):
    import json

    out = expert_on_hvac
    for row in out["scenarios"]:
        ep = out["episodes"][row["scenario"]]
        assert len(ep["policy"]) == len(ep["reference"]) == len(SEEDS)
        assert np.mean(ep["policy"]) == pytest.approx(row["J_policy"], rel=1e-12)
        assert np.mean(ep["reference"]) == pytest.approx(row["J_reference"], rel=1e-12)
        assert sum(ep["policy_trips"]) == row["policy_trips"]
        assert len(ep["policy_travel"]) == len(ep["policy_reversals"]) == len(SEEDS)
    json.dumps(out["episodes"])
    # The trip split is the one its kept episodes give.
    weights = {r["scenario"]: r["weight"] for r in out["scenarios"]}
    assert out["trip_split"] == scorecard.trip_split(out["episodes"], weights)


# --- The trip-separated split beside the headline (audit of 2026-12-25,
# rl-api-15; owner, 2026-12-25: "Approve all", the recommended answer: add the
# decomposition, no cross-task aggregate). Contract: ``score`` adds
# ``trip_split``, ``trip_split(costs, weights)`` on the episodes it read,
# which says how much of the comparison is crashes and how much is holding:
#   - ``policy_trip_share`` and ``reference_trip_share``: the weighted share of
#     episodes with a trip, over seeds (and runs);
#   - ``saving_trip_free``: the saving over the seed pairs where neither side
#     tripped (each run paired with the reference's seed on an agent), with
#     ``trip_free_weight``, the operating-time share of the scenarios that
#     have such a pair, the weights renormalised over those;
#   - ``policy_cost_from_trips``: the share of the policy's weighted J that
#     comes from its episodes with a trip.
# It is descriptive: the trip-free pairs are chosen by the outcome.


def _trip_costs():
    return {
        "a": {
            "policy": [1.0, 10.0],
            "reference": [2.0, 2.0],
            "policy_trips": [0, 1],
            "reference_trips": [0, 0],
        },
        "b": {
            "policy": [3.0, 3.0],
            "reference": [4.0, 6.0],
            "policy_trips": [0, 0],
            "reference_trips": [0, 1],
        },
    }


def test_the_trip_split_separates_crashes_from_holding():
    split = scorecard.trip_split(_trip_costs(), {"a": 0.75, "b": 0.25})
    # Trip shares: a 1 of 2 policy episodes, b 1 of 2 reference episodes.
    assert split["policy_trip_share"] == pytest.approx(0.75 * 0.5)
    assert split["reference_trip_share"] == pytest.approx(0.25 * 0.5)
    # Trip-free pairs: a seed 0 (1 against 2), b seed 0 (3 against 4).
    assert split["saving_trip_free"] == pytest.approx(1 - 1.5 / 2.5)
    assert split["trip_free_weight"] == pytest.approx(1.0)
    # J_policy = 0.75 * 5.5 + 0.25 * 3 = 4.875, of which 0.75 * 10 / 2 = 3.75
    # comes from the tripped episode.
    assert split["policy_cost_from_trips"] == pytest.approx(3.75 / 4.875)


def test_the_trip_split_normalises_the_weights():
    split = scorecard.trip_split(_trip_costs(), {"a": 3.0, "b": 1.0})
    assert split["policy_trip_share"] == pytest.approx(0.75 * 0.5)
    assert split["policy_cost_from_trips"] == pytest.approx(3.75 / 4.875)


def test_an_agents_trip_split_pairs_each_run_with_the_reference():
    costs = {
        "a": {
            "policy": [[1.0, 10.0], [2.0, 4.0]],
            "reference": [2.0, 3.0],
            "policy_trips": [[0, 1], [0, 0]],
            "reference_trips": [0, 0],
        }
    }
    split = scorecard.trip_split(costs, {"a": 1.0})
    assert split["policy_trip_share"] == pytest.approx(0.25)
    # Pairs (run 0, seed 0), (1, 0), (1, 1): policy 1 + 2 + 4, reference 2 + 2 + 3.
    assert split["saving_trip_free"] == pytest.approx(0.0)
    assert split["policy_cost_from_trips"] == pytest.approx(10 / 17)


def test_a_scenario_without_a_trip_free_pair_leaves_the_trip_free_saving():
    costs = _trip_costs()
    costs["b"]["reference_trips"] = [1, 1]
    split = scorecard.trip_split(costs, {"a": 0.75, "b": 0.25})
    assert split["trip_free_weight"] == pytest.approx(0.75)
    assert split["saving_trip_free"] == pytest.approx(1 - 1.0 / 2.0)


def test_no_trip_free_pair_anywhere_gives_no_trip_free_saving():
    costs = _trip_costs()
    for row in costs.values():
        row["reference_trips"] = [1, 1]
    split = scorecard.trip_split(costs, {"a": 0.75, "b": 0.25})
    assert split["trip_free_weight"] == 0.0
    assert np.isnan(split["saving_trip_free"])


@pytest.mark.medium
@pytest.mark.records
def test_a_pure_policy_costs_the_same_compiled_and_on_the_host():
    def hold(obs):  # both of cstr's moves at mid-range
        return jnp.zeros(2, jnp.float32)

    compiled = tg.score("cstr", hold, seeds=(200,))
    host = tg.score("cstr", hold, seeds=(200,), jit=False)
    for a, b in zip(compiled["scenarios"], host["scenarios"]):
        assert a["J_policy"] == pytest.approx(b["J_policy"], rel=1e-5), a["scenario"]


@pytest.mark.medium
@pytest.mark.records
def test_a_full_state_policy_is_scored_and_said_to_read_the_state():
    probe = tg.FullState(lambda obs, state: np.zeros(2))
    out = tg.score("cstr", probe, seeds=(200,))
    assert out["read_state"] is True


class _HoldsTheReset:
    """Doing nothing: the reset's own move held. In the experts' form with
    ``start(memory, state) -> memory``, which reads the state once, at the reset;
    on the host, ``policy(obs, state)``, which reads it at the first step."""

    def __init__(self, env, params):
        self.env, self.params = env, params
        self.n_act = env.action_space(params).shape[0]
        self.held = None

    def reset(self, n_envs=None):
        self.held = None
        return jnp.zeros((self.n_act,) if n_envs is None else (n_envs, self.n_act))

    def start(self, memory, state):
        held = jnp.asarray(self.env.initial_action(state, self.params), memory.dtype)
        return jnp.reshape(held, memory.shape)

    def step(self, memory, obs):
        return memory, memory

    def __call__(self, obs, state):
        if self.held is None:
            self.held = np.asarray(self.env.initial_action(state, self.params))
        return self.held


def test_a_policy_that_reads_the_reset_state_runs_compiled_as_on_the_host():
    """``rollouts`` hands a policy with ``start`` each episode's state once, at
    its reset, so doing nothing (the reset's move held, as ``record_v1`` writes
    it) runs compiled the episodes it runs on the host. cstr's reset leaves its
    moves off mid-range, so a held mid-range move would part from it."""
    from target_gym import eval as E

    spec = REGISTRY["cstr"]
    env = spec.make_env()
    params = spec.make_test_params(max_steps_in_episode=40)
    seeds = (200, 201)
    got = scorecard.rollouts(spec, params, _HoldsTheReset(env, params), seeds)
    want = [
        evaluation.episode_cost(
            spec,
            E.run_episode(spec, params, tg.FullState(_HoldsTheReset(env, params)), s),
        )
        for s in seeds
    ]
    np.testing.assert_allclose(scorecard.episode_costs(spec, got), want, rtol=1e-5)


def test_a_task_outside_the_scored_suite_is_refused():
    with pytest.raises(ValueError, match="not scored"):
        tg.score("plane_energy", lambda obs: obs[:1])


# The lines tg.score reports beside a policy's saving. Contract (owner,
# 2026-12-02, decision 3 of the 0.8.0 release): a frozen task's lines come from
# its v1 record, the record its card shows, not from the charter-era record:
# each baseline's J, the room as the card defines it (the best line's saving
# over the expert, which is the frozen reference), each scenario's room, and
# whether the record was measured on the tree as it is. The expected figures
# are the ones docs/cards/*.md and the README print, rounded as printed.


def _readme_rooms() -> dict:
    """Each frozen task's room as the README's suite table prints it, a percent
    to a tenth (audit tests-8: read from the table, so every frozen task is
    held, not a list that stops at the first five)."""
    text = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text()
    rows = re.findall(r"`TargetGym/(\w+)-v\d+`.*\| ([+-]\d+\.\d) % \|\s*$", text, re.M)
    return {task: float(room) / 100.0 for task, room in rows}


#: Each frozen task's room, from the README's suite table.
README_ROOM = _readme_rooms()


def test_the_readme_lists_a_room_for_every_frozen_task():
    from target_gym import v1

    assert set(README_ROOM) == set(v1.frozen())


@pytest.mark.records
@pytest.mark.parametrize("name", sorted(README_ROOM))
def test_a_frozen_tasks_lines_carry_the_room_its_card_shows(name):
    lines = scorecard.lines(name)
    assert lines["record"] == "v1"
    assert lines["current"] is True
    assert lines["room_line"] == "mpc"
    assert lines["room"] == pytest.approx(README_ROOM[name], abs=5e-4)


@pytest.mark.records
def test_cstrs_lines_are_the_baselines_on_its_card():
    """docs/cards/cstr.md, its baselines table: J to four figures, savings to
    a tenth of a percent. TargetGym/cstr-v2's record (owner, 2026-12-28,
    "Approve both")."""
    lines = scorecard.lines("cstr")
    assert lines["J"] == {
        "nothing": pytest.approx(0.5083, abs=5e-5),
        "expert": pytest.approx(0.3352, abs=5e-5),
        "mpc": pytest.approx(0.2952, abs=5e-5),
        "ppo": pytest.approx(64.72, abs=5e-3),
        "sac": pytest.approx(32.68, abs=5e-3),
    }
    assert lines["room_ci"] == pytest.approx([0.049, 0.196], abs=5e-4)
    assert lines["room_by_scenario"] == {
        "normal": pytest.approx(0.006, abs=5e-4),
        "setpoint_move": pytest.approx(0.075, abs=5e-4),
        "catalyst_loss": pytest.approx(0.471, abs=5e-4),
        "feed_buildup": pytest.approx(0.269, abs=5e-4),
        "cooling_loss": pytest.approx(0.267, abs=5e-4),
    }


@pytest.mark.medium
@pytest.mark.records
def test_score_policy_on_a_scored_task_is_the_charters_comparison():
    # The outside review's M1: on the scored suite, score_policy's tracking score
    # and headroom were NaN or 0 while the charter measured room. There it now
    # returns tg.score's result, on the first ``seeds`` of the scoring seeds.
    from target_gym import charter

    expert = tg.make_expert("hvac")
    old = tg.score_policy("hvac", expert, seeds=2)
    new = tg.score("hvac", expert, seeds=charter.ANCHOR_SEEDS[:2])
    assert old["saving"] == new["saving"]
    assert old["scenarios"] == new["scenarios"]
    assert "score" not in old and "headroom" not in old


@pytest.mark.large
def test_the_reactor_reads_its_baseload_and_load_following_days_apart():
    # Owner, 2026-11-27: on the reactor the saving on baseload days and on
    # load-following days are two numbers. Its reference against itself saves
    # nothing on either, on its pinned 7-day streams.
    from target_gym import scoring_runs

    out = tg.score("reactor", tg.make_reference("reactor"), seeds=(200,))
    assert set(out["days"]) == {"baseload", "load_follow"}
    assert out["days"]["baseload"]["saving"] == 0.0
    assert out["days"]["load_follow"]["saving"] == 0.0
    assert {r["scenario"] for r in out["scenarios"]} == set(
        scoring_runs.weights("reactor")
    )


@pytest.mark.medium
def test_the_shipped_pid_as_make_pid_returns_it_scores_as_it_does_on_the_host():
    """Contract (``tg.score``'s docstring): an object in the experts' form,
    ``reset(n)`` and ``step(memory, obs)``, is compiled; a policy that keeps its
    own Python memory runs on the host. ``make_pid`` returns the PID holding its
    memory (``reset()``, then ``pid(obs)``), and it scores as the same PID run
    on the host. Tolerance: the host runs the loop in float64, the compiled form
    in float32, and a step that crosses cstr's band edge moves J by at most one
    step's product in 960, 0.1 %; a few such crossings stay inside 0.5 %."""
    from target_gym import charter

    pid = REGISTRY["cstr"].make_pid()

    class OnTheHost:
        def reset(self):
            pid.reset()

        def __call__(self, obs):
            return pid(obs)

    seeds = charter.ANCHOR_SEEDS[:1]
    host = tg.score("cstr", OnTheHost(), seeds=seeds)
    given = tg.score("cstr", REGISTRY["cstr"].make_pid(), seeds=seeds)
    assert given["saving"] == pytest.approx(host["saving"], abs=5e-3)
