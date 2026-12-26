"""Values on a published seed set (``method="seed_set"``).

Contract (owner, 2026-12-05): a task's value on its record's scoring seeds,
the number ``tg.score`` and the card report. It is exact for those episodes,
so ``se`` is 0; ``sample_se`` is the spread across seeds over sqrt(n), what it
would carry as an estimate of the expectation. A gap on it is paired on the
same seeds. ``value_at(..., seed_set=i)`` replays exactly the rest of seed
``i``'s own episode. Oracles: the v1 record (recorded by ``tg.score``) and the
episode ``tg.score`` runs on that seed.
"""

from __future__ import annotations

import json
import pathlib

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.benchmark import episode_keys
from target_gym.registry import REGISTRY

RECORDS = pathlib.Path(certified.__file__).parent / "data" / "v1_records"


@pytest.mark.medium
@pytest.mark.records
def test_the_seed_set_value_is_the_records():
    rec = json.loads((RECORDS / "distillation.json").read_text())
    ref = tg.make_reference("distillation")
    v = certified.value("distillation", ref, method="seed_set")
    assert v.method == "seed_set" and v.se == 0.0 and v.sample_se > 0.0
    for row in rec["lines"]["expert"]["scenarios"]:
        got = v.scenarios[row["scenario"]]
        assert got.mean == pytest.approx(row["J_reference"], rel=1e-5)
        assert got.episodes == len(rec["seeds"]) and got.se == 0.0


@pytest.mark.medium
def test_a_seed_set_gap_to_an_equal_plant_is_nothing():
    ref = tg.make_reference("distillation")
    same = certified.Plant(REGISTRY["distillation"].make_env(), lambda p: p)
    g = certified.gap("distillation", ref, "normal", plant=same, method="seed_set")
    assert g.mean == 0.0 and g.se == 0.0 and g.sample_se == 0.0


@pytest.mark.medium
def test_a_seed_replays_the_rest_of_its_episode():
    task, scenario, seed, t = "distillation", "normal", 203, 150
    ref = tg.make_reference(task)
    env, params = REGISTRY[task].make_env(), ref.params(scenario)
    T = int(params.max_steps_in_episode)
    reset_keys, step_keys = episode_keys(jax.random.PRNGKey(seed), 1, T)
    obs, state = env.reset_env(reset_keys[0], params)
    memory, costs = ref.reset(), []
    for k in range(T):  # the episode tg.score runs on this seed, by hand
        if k == t:
            here = (state, obs, memory)
        action, memory = ref.step(memory, obs)
        obs, state, r, _, _ = env.step_env(step_keys[k, 0], state, action, params)
        costs.append(-float(r))
    want = np.sum(costs[t:]) / T  # distillation scores its whole episode
    state, obs, memory = here
    v = certified.value_at(
        task, ref, state, obs, t, scenario, memory=memory, seed_set=seed
    )
    assert v.mean == pytest.approx(want, rel=1e-5) and v.se == 0.0


# wind_turbine before its re-freeze had rare trip cascades, so ``auto`` reported
# it on the record's seeds (owner, 2026-12-05). The re-frozen plant (PR 373)
# never tripped in 1 024 MC episodes per scenario and MC reaches 1 % in under
# a minute per scenario, so ``auto`` runs MC with a standard error (owner,
# 2026-12-25, audit item oracle-7). Its record stays reproducible on its seeds:
# the record's expert J is the oracle, recorded by ``tg.score`` on another
# stack (py3.14, JAX 0.11.2), hence the records marker. Both estimate the same
# expected cost, so they agree within their errors.
@pytest.mark.medium
@pytest.mark.records
def test_wind_turbines_auto_value_is_mc_and_its_seed_set_value_its_record():
    rec = json.loads((RECORDS / "wind_turbine.json").read_text())
    ref = tg.make_reference("wind_turbine")
    seeds = certified.value("wind_turbine", ref, method="seed_set")
    auto = certified.value("wind_turbine", ref, episodes=64)
    for row in rec["lines"]["expert"]["scenarios"]:
        got = seeds.scenarios[row["scenario"]]
        assert got.method == "seed_set" and got.se == 0.0
        assert got.episodes == len(rec["seeds"])
        assert got.mean == pytest.approx(row["J_reference"], rel=1e-4)
        mc = auto.scenarios[row["scenario"]]
        assert mc.method == "mc" and mc.se > 0.0 and mc.df == 63
        assert abs(mc.mean - got.mean) < 4 * np.hypot(mc.se, got.sample_se)


# ``sample`` on the seed set (what a transfer record runs per plant): its
# episodes are the record's seeds, so ``estimate`` is ``value``'s seed-set
# value, and ``paired`` on two of them is the paired gap on those seeds.
@pytest.mark.medium
def test_sample_on_the_seed_set_estimates_and_pairs_as_value_and_gap():
    ref = tg.make_reference("distillation")
    e = certified.sample("distillation", ref, "normal", method="seed_set")
    v = certified.estimate(e)
    want = certified.value("distillation", ref, "normal", method="seed_set")
    assert v.method == "seed_set" and v.se == 0.0 and v.episodes == 10
    assert v.mean == want.mean and v.sample_se == want.sample_se
    same = certified.Plant(REGISTRY["distillation"].make_env(), lambda p: p)
    h = certified.sample("distillation", ref, "normal", plant=same, method="seed_set")
    g = certified.paired(h, e)
    assert g.method == "seed_set" and g.mean == 0.0 and g.se == 0.0
