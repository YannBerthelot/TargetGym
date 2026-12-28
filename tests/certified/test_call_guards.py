"""Calls the oracles cannot answer correctly are refused before anything runs
(re-audit 1 of 2026-12-26, items 5, 6 and 9).

Contract (docstrings of ``value``, ``Evaluator`` and ``value_at``; docs
"The value of a state"):

- seeds: ``seed=k`` draws from ``FIRST_SEED + SEED_STRIDE * k``. A
  ``jax.random.PRNGKey`` holds 32 bits per word, so a seed at or past ``2**32``
  would wrap and give ``value`` and ``Evaluator`` different episodes. Such a
  ``seed`` (and a negative one) raises ValueError. Seed ``k``'s whole block
  ``[base, base + 10**5)`` lies below ``2**32`` while ``k + 1 <= (2**32 -
  10**7) / 10**5 = 42 849.7``, so the last seed is ``k = 42 848``;
- ``start_value`` is the store at the window's start for an uncredited
  edge charge read past the window's start. On a task whose charge is credited
  (plane, ``edge_credit=True``) the formula reads ``stock(s_t)`` and has no
  place for it, so passing it raises ValueError instead of being used;
- the state-value and compiled paths run every step of the episode, so a plant
  whose episodes end at a trip (``continuing=False``) is refused (ValueError)
  rather than run past its end.

Re-audit 2 (2026-12-26), items 4 and 6:

- ``start_value`` feeds the edge charge alone, so with ``charge=False`` it has
  no place on any task and is refused (ValueError), on fresh runs and on a
  replayed seed alike (hvac, uncredited);
- ``differential`` converts ``value_at`` before step ``t``, which counts the
  scored steps alone. Before the window's start ``a`` a critic trained on the
  reward also counts the unscored steps ``t .. a - 1``, which ``value_at``
  leaves out, so ``differential`` warns there (hvac's ``a`` is 288).

Round 4 (2026-12-27), the refusals' text, which is their contract here:

- an unknown method names every form ``value`` takes: ``"mc"``,
  ``"rqmc"``, either with ``"+anti"`` or ``"+kl"``, ``"seed_set"`` and
  ``"auto"``;
- an RQMC count that does not split into ``replicates`` nets of 2^k points
  (k >= 1) names one that does: the smallest above it. With the default 8
  replicates, 100 episodes give 128 (8 x 16), and 8 episodes, one point a
  net, give 16 (8 x 2).

Round 5 (2026-12-27):

- ``Evaluator`` draws fresh episodes, so the evaluator takes no
  ``"seed_set"`` (docs, the table of calls): asked for one, the refusal
  points to ``value``, which runs the seed set. An unknown method given to
  ``Evaluator`` lists only what ``Evaluator`` takes, so no ``seed_set``;
- ``"+kl"`` orders the slow noise of a task in ``SLOW_NOISE`` under RQMC
  only. Anywhere else (``mc+kl``, or a task without slow noise such as cstr)
  the refusal names the tasks where ``+kl`` runs (hvac).

Round 6 (2026-12-27):

- a value needs at least one episode: ``episodes`` of 0 or below is refused
  (ValueError naming the count) by ``value``, ``sample`` and ``Evaluator``
  before anything runs. One MC episode is a value with no error to read: se
  nan and df 0;
- ``sample`` returns raw episodes, so it runs a method's points without the
  estimator's refinement. Under ``"auto"`` where the task's pick carries one
  (plane3d_racetrack's worst_zone picks ``"rqmc+anti"``), it runs the pick's
  points, ``"rqmc"``. Asked for a refinement by name, it refuses and names
  the method to pass.
"""

from __future__ import annotations

import warnings

import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import get

LAST_SEED = 42_848


def _ref(task):
    return tg.make_reference(task)


@pytest.mark.parametrize("seed", [LAST_SEED + 1, 10**6, -1])
def test_value_refuses_a_seed_whose_episodes_pass_32_bits(seed):
    with pytest.raises(ValueError, match="seed"):
        certified.value(
            "cstr", _ref("cstr"), "normal", method="mc", episodes=4, seed=seed
        )


def test_evaluator_refuses_a_seed_whose_episodes_pass_32_bits():
    ev = certified.Evaluator("cstr", _ref("cstr"), None, scenarios=["normal"],
                             method="mc", episodes=4)  # fmt: skip
    with pytest.raises(ValueError, match="seed"):
        ev(None, seed=LAST_SEED + 1)


def test_the_last_seed_below_32_bits_still_runs():
    ev = certified.Evaluator("cstr", _ref("cstr"), None, scenarios=["normal"],
                             method="mc", episodes=4)  # fmt: skip
    assert ev(None, seed=LAST_SEED)["design"].episodes == 4


def _reset(task, scenario):
    import jax

    params = _ref(task).params(scenario)
    obs, state = get(task).make_env().reset_env(jax.random.PRNGKey(0), params)
    return state, obs


def test_start_value_is_refused_where_the_edge_charge_is_credited():
    state, obs = _reset("plane", "normal")
    with pytest.raises(ValueError, match="start_value"):
        certified.value_at("plane", _ref("plane"), state, obs, 5, "normal",
                           episodes=2, start_value=0.0)  # fmt: skip


def _ending_plant(task):
    env = get(task).make_env()
    return certified.Plant(env, lambda p: p.replace(continuing=False))


def test_state_values_refuse_a_plant_whose_episodes_end_at_a_trip():
    state, obs = _reset("cstr", "normal")
    with pytest.raises(ValueError, match="continuing"):
        certified.value_at("cstr", _ref("cstr"), state, obs, 0, "normal",
                           plant=_ending_plant("cstr"), episodes=2)  # fmt: skip


def test_evaluator_refuses_a_plant_whose_episodes_end_at_a_trip():
    with pytest.raises(ValueError, match="continuing"):
        certified.Evaluator("cstr", _ref("cstr"), None, scenarios=["normal"],
                            plants=[_ending_plant("cstr")], method="mc", episodes=4)  # fmt: skip


def test_a_ratio_over_a_reference_that_costs_nothing_is_refused():
    # A saving over a reference of cost 0 has no meaning: refused by name,
    # not by a ZeroDivisionError (boiler_drum low_load on a dev plant).
    num = certified.Value(1.0, 0.1, 8, "mc")
    with pytest.raises(ValueError, match="0"):
        certified.ratio(num, certified.Value(0.0, 0.0, 8, "mc"))


@pytest.mark.parametrize("replay", [None, 3])
def test_start_value_is_refused_without_the_edge_charge(replay):
    state, obs = _reset("hvac", "normal")
    with pytest.raises(ValueError, match="start_value"):
        certified.value_at("hvac", _ref("hvac"), state, obs, 400, "normal", episodes=2,
                           start_value=1.0, charge=False, replay_seed=replay)  # fmt: skip


def test_the_differential_value_warns_before_the_window_starts():
    with pytest.warns(UserWarning, match="unscored"):
        certified.differential("hvac", "normal", 0.5, 287, 0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        certified.differential("hvac", "normal", 0.5, 288, 0.4)


@pytest.mark.parametrize("method", ["bogus", "bogus+anti", "rqmc+fast"])
def test_an_unknown_method_names_every_method_value_takes(method):
    with pytest.raises(ValueError) as e:
        certified.value("four_tank", tg.make_reference("four_tank"), "normal",
                        method=method, episodes=16)  # fmt: skip
    for name in ("'mc'", "'rqmc'", "+anti", "+kl", "'seed_set'", "'auto'"):
        assert name in str(e.value)


@pytest.mark.parametrize("episodes, works", [(100, 128), (8, 16)])
def test_an_rqmc_count_that_does_not_split_names_one_that_does(episodes, works):
    with pytest.raises(ValueError, match=rf"\b{works}\b"):
        certified.value("four_tank", tg.make_reference("four_tank"), "normal",
                        method="rqmc", episodes=episodes)  # fmt: skip


def test_the_evaluator_sends_a_seed_set_to_value():
    with pytest.raises(ValueError, match=r"seed_set.*value"):
        certified.Evaluator("cstr", tg.make_reference("cstr"), None, method="seed_set")


def test_the_evaluators_unknown_method_lists_only_what_the_evaluator_takes():
    with pytest.raises(ValueError) as e:
        certified.Evaluator("cstr", tg.make_reference("cstr"), None, method="bogus")
    assert "'mc'" in str(e.value) and "'auto'" in str(e.value)
    assert "seed_set" not in str(e.value)


@pytest.mark.parametrize("task, method", [("hvac", "mc+kl"), ("cstr", "rqmc+kl")])
def test_kl_off_its_tasks_names_the_tasks_it_runs_on(task, method):
    with pytest.raises(ValueError, match=r"\bhvac\b"):
        certified.Evaluator(task, tg.make_reference(task), None, method=method)


@pytest.mark.parametrize("episodes", [0, -5])
def test_a_count_below_one_episode_is_refused(episodes):
    ref = _ref("cstr")
    for call in (
        lambda: certified.value("cstr", ref, "normal", method="mc", episodes=episodes),
        lambda: certified.sample("cstr", ref, "normal", method="mc", episodes=episodes),
        lambda: certified.Evaluator("cstr", ref, None, scenarios=["normal"],
                                    method="mc", episodes=episodes),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=rf"{episodes} episodes.*at least 1"):
            call()


def test_one_episode_is_a_value_with_no_error_to_read():
    v = certified.value("cstr", _ref("cstr"), "normal", method="mc", episodes=1)
    assert v.episodes == 1 and v.df == 0
    assert v.se != v.se  # nan


def test_sample_under_auto_runs_the_picks_points_without_its_refinement():
    task, scenario = "plane3d_racetrack", "worst_zone"
    assert certified.AUTO[task][scenario] == "rqmc+anti"
    e = certified.sample(task, _ref(task), scenario, episodes=16)
    assert e.method == "rqmc" and e.costs.shape == (16,)


def test_sample_asked_for_a_refinement_names_the_method_to_pass():
    with pytest.raises(ValueError, match=r"pass 'rqmc'"):
        certified.sample("cstr", _ref("cstr"), "normal", method="rqmc+anti",
                         episodes=16)  # fmt: skip
