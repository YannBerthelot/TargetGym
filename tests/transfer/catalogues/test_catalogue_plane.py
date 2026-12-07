"""The 2D airliner's hidden-plant catalogues and hidden envs (plane, and
plane_energy and plane_sine on plane's airframe errors), as the transfer core
reads them.

Contract (``transfer.plants``, ``transfer.perturbations.Entry``, the owner's
pick of 2026-12-06, "Bands on indicated values", and the lens program of
2026-12-07):

- a sensor entry names an observation channel, an actuator entry an action, a
  field entry a field of the design params; every entry cites a source or says
  it is unsourced, and every unsourced one is listed for the owner;
- at level 0 a plant is the design model bit for bit, and at level 3 every dev
  plant resets to a finite observation; a plant's reset makes exactly the design
  model's random draws, in order, so the evaluator can script them (RQMC) and
  pair plant and design episodes;
- on a plant, the bands are read on what the instruments show: the altitude
  band [RVSM A.4.1.4, "about the acquired altitude"] on the altimeter's reading
  and the speed band [AIM 4-4-12] on the airspeed indicator's, each the true
  value plus that instrument's systematic error (its bias and drift; noise and
  lag are the controller's to filter). The fuel stays on the true state.
"""

import dataclasses
import importlib
import pathlib
import re

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import scorecard
from target_gym.registry import get
from target_gym.transfer import apply, catalogue, make_plant
from target_gym.transfer.perturbations import ACTUATOR_OPS, SENSOR_OPS

TASKS = ("plane", "plane_energy", "plane_sine")
BANDS = ("tracking", "running", "level_off")
#: A scenario of each task's, the calmest it has.
CALM = {"plane": "calm", "plane_energy": "normal", "plane_sine": "normal"}
#: A second inside every task's window (plane_sine's is 480 s).
T = 300


def _module(task):
    return importlib.import_module(f"target_gym.transfer.catalogues.{task}")


@pytest.mark.parametrize("task", TASKS)
def test_every_entry_names_something_the_plant_has(task):
    env, params = tg.make(task)
    fields = {f.name for f in dataclasses.fields(params)}
    n_obs = env.observation_space(params).shape[0]
    n_act = env.action_space(params).shape[0]
    for e in catalogue(task):
        assert e.source, e.name
        if e.op in SENSOR_OPS:
            assert 0 <= e.target < n_obs, e.name
        elif e.op in ACTUATOR_OPS:
            assert 0 <= e.target < n_act, e.name
        else:
            assert e.target in fields, e.name


@pytest.mark.parametrize("task", TASKS)
def test_every_unsourced_magnitude_is_flagged_for_the_owner(task):
    module = _module(task)
    flagged = {e.name for e in module.ENTRIES if e.source.startswith("UNSOURCED")}
    assert flagged == set(module.UNSOURCED)


@pytest.mark.parametrize("task", TASKS)
def test_level_zero_is_the_design_model(task):
    # Physics and actions bit for bit; the reward to 2 float32 steps (owner,
    # 2026-12-07, "Bound these two at 2 ulp"), since the hidden env's second
    # reading of the terms changes how XLA compiles the 2D economy term's
    # transcendentals (transfer.hidden.plane). The rounding happens in the
    # sum, at the economy's scale of 1.0, where 2 steps are 2.4e-7: the bound
    # is absolute, since a relative 2.4e-7 is 4 steps on a reward just under 1.
    spec = get(task)
    _, params = tg.make(task, scenario="normal")
    env, _ = make_plant(task, "dev", 0, 0)
    plant = apply((task, "dev", 0, 0), params)
    expert = tg.make_expert(task)
    want = scorecard.rollouts(spec, params, expert, [5, 6], n_steps=40)
    got = scorecard.rollouts(spec, plant, expert, [5, 6], n_steps=40, env=env)
    np.testing.assert_array_equal(
        np.asarray(got["actions"]), np.asarray(want["actions"])
    )
    np.testing.assert_allclose(
        np.asarray(got["reward"]), np.asarray(want["reward"]), rtol=0, atol=2.4e-7
    )


@pytest.mark.parametrize("task", TASKS)
def test_every_level_three_plant_resets_finite(task):
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    env, _ = make_plant(task, "dev", 0, 3)
    reset = jax.jit(jax.vmap(env.reset_env, in_axes=(0, None)))
    for index in range(8):
        obs, _ = reset(keys, make_plant(task, "dev", index, 3)[1])
        assert np.isfinite(np.asarray(obs)).all(), index


def _plant_and_state(task, index=1, level=3):
    """A level-3 dev plant's params on the task's calmest scenario, and a reset
    state at the window's ``T``-th second."""
    _, params = tg.make(task, scenario=CALM[task])
    plant = apply((task, "dev", index, level), params)
    _, state = tg.make(task)[0].reset_env(jax.random.PRNGKey(3), params)
    return params, plant, state.replace(time=T)


@pytest.mark.parametrize("task", TASKS)
def test_the_bands_read_the_instruments_and_the_fuel_the_true_state(task):
    from target_gym.transfer.hidden.plane import indicated_terms

    params, plant, s = _plant_and_state(task)
    t = plant.transfer
    dz = float(t["altimeter_bias"])
    dv = float(t["airspeed_bias"] + t["airspeed_drift"] * T * params.delta_t)
    assert dz != 0.0 and dv != 0.0  # this plant's instruments read off
    # The aircraft where its instruments read the design state's values: the
    # plant charges the bands the design charges on what it reads, and its
    # own true fuel.
    true = s.replace(z=s.z - dz, x_dot=s.x_dot - dv)
    design = tg.make(task)[0]
    want = design.reward_terms(s, params)
    got = indicated_terms(true, plant, False)
    for k in BANDS:
        np.testing.assert_allclose(float(got[k]), float(want[k]), rtol=1e-5, atol=1e-9)
    fuel = design.reward_terms(true, params)["economy"]
    assert float(got["economy"]) == float(fuel)


@pytest.mark.parametrize("task", TASKS)
def test_a_plant_reading_off_pays_the_indicated_terms(task):
    from target_gym.transfer.hidden.plane import indicated_terms

    params, plant, s = _plant_and_state(task)
    hidden = _module(task).hidden_env()
    action = hidden.trim_action(s, plant)
    _, new, reward, _, info = hidden.step_env(jax.random.PRNGKey(0), s, action, plant)
    assert not bool(info["tripped"])
    terms = indicated_terms(new, plant, False)
    total = sum(float(v) for v in terms.values())
    assert float(reward) == pytest.approx(-total, rel=1e-6)


@pytest.mark.parametrize("task", TASKS)
def test_the_docs_page_lists_exactly_the_catalogue(task):
    # docs/transfer/<task>.md is what a reader checks a plant against: it names
    # every entry the catalogue carries, and no other, in its order.
    page = pathlib.Path(__file__).parents[3] / "docs" / "transfer" / f"{task}.md"
    rows = re.findall(r"^\| `(\w+)` \|", page.read_text(), re.M)
    assert rows == [e.name for e in catalogue(task)]


@pytest.mark.parametrize("task", TASKS)
def test_the_hidden_env_is_the_task_s_own_env(task):
    # A plant keeps the task's job: its scenarios, its target and its score
    # (plane_energy's clearances, plane_sine's sinusoid), so the hidden env is
    # the task's env class, not plane's.
    design, _ = tg.make(task)
    assert isinstance(_module(task).hidden_env(), type(design))


@pytest.mark.parametrize("task", TASKS)
def test_a_reset_makes_the_design_models_draws(task, monkeypatch):
    # The evaluator replaces the reset's draws (RQMC) and pairs plant and
    # design episodes on them, so a level-3 plant's reset draws exactly the
    # design model's, in order (tests/transfer/catalogues/test_catalogues.py
    # holds the five scored tasks to this; plane leaves out the deviation
    # class that file also asks for, by the owner's pick of 2026-12-07).
    from target_gym.transfer.hidden import widen
    from tests.transfer.catalogues.test_catalogues import _reset_draws

    design, params = tg.make(task)
    hidden = _module(task).hidden_env()
    bound = {e.target: e.magnitude[3] for e in catalogue(task) if e.kind == "deviation"}
    plant = widen(params, type(hidden.default_params), **bound)
    key = jax.random.PRNGKey(7)
    want = _reset_draws(design, params, key, monkeypatch)
    got = _reset_draws(hidden, plant, key, monkeypatch)
    assert want and [n for n, _ in got] == [n for n, _ in want]
    for (_, a), (_, b) in zip(got, want):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
