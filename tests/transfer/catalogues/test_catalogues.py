"""The catalogues as the transfer core reads them.

Contract (``transfer.plants``, ``transfer.perturbations.Entry``): a catalogue
loads with unique names and a class only ``test`` carries; a sensor entry
names an observation channel and an actuator entry an action; a spread moves a
field of the task's design params, a deviation a field its hidden environment
adds; every entry cites a source. A plant's reset makes exactly the design
model's random draws, in order (the coordinating session, 2026-12-02).
"""

import dataclasses
import importlib
import pathlib
import re

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer import catalogue, make_plant
from target_gym.transfer.hidden import widen
from target_gym.transfer.perturbations import ACTUATOR_OPS, SENSOR_OPS

TASKS = (
    "cstr",
    "distillation",
    "hvac",
    "plane3d_circle",
    "plane3d_figure8",
    "plane3d_heading",
    "plane3d_racetrack",
    "reactor",
    "wind_turbine",
    "wake_surf",
    "patrol",
    "patrol_range_bearing",
)
TASKS += ("glass_furnace", "overhead_crane", "cement_kiln", "unstable_cstr")
TASKS += ("compressor_surge", "ph_neutralization")
TASKS += ("boiler_drum", "four_tank", "battery")
#: The kiln's reset marches its lined-out profile 4,000 steps, which a run with
#: jit off (``certified.reset_draws``) or many resets takes minutes over.
RESET_HEAVY = tuple(
    pytest.param(t, marks=pytest.mark.medium) if t == "cement_kiln" else t
    for t in TASKS
)


def _fields(params):
    return {f.name for f in dataclasses.fields(params)}


@pytest.mark.parametrize("task", TASKS)
def test_every_entry_names_something_the_plant_has(task):
    module = importlib.import_module(f"target_gym.transfer.catalogues.{task}")
    design, params = tg.make(task)
    hidden = module.hidden_env()
    assert isinstance(hidden, type(design))
    added = _fields(hidden.default_params) - _fields(params)
    n_obs = design.observation_space(params).shape[0]
    n_act = design.action_space(params).shape[0]
    for e in catalogue(task):
        assert e.source, e.name
        if e.op in SENSOR_OPS:
            assert 0 <= e.target < n_obs, e.name
        elif e.op in ACTUATOR_OPS:
            assert 0 <= e.target < n_act, e.name
        elif e.kind == "deviation":
            assert e.target in added, e.name
        else:
            assert e.target in _fields(params), e.name
    assert {e.kind for e in catalogue(task)} >= {"generic", "deviation"}


def _reset_draws(env, params, key, monkeypatch):
    """Every public ``jax.random`` call ``env``'s reset makes, in order, with
    its array arguments, run eagerly so no compiled cache hides one."""
    calls = []

    def recorder(name, fn):
        def wrapped(*args, **kwargs):
            seen = []
            for a in args:
                try:
                    seen.append(np.asarray(a))
                except TypeError:
                    seen.append(repr(a))
            calls.append((name, seen))
            return fn(*args, **kwargs)

        return wrapped

    with monkeypatch.context() as m:
        for name in dir(jax.random):
            fn = getattr(jax.random, name)
            if not name.startswith("_") and callable(fn) and not isinstance(fn, type):
                m.setattr(jax.random, name, recorder(name, fn))
        with jax.disable_jit():
            env.reset_env(key, params)
    return calls


@pytest.mark.parametrize("task", RESET_HEAVY)
def test_a_reset_makes_the_design_models_draws(task, monkeypatch):
    # The evaluator replaces the reset's draws (RQMC) and pairs plant and
    # design episodes on them, so a plant's reset draws exactly the design's,
    # in order, with every deviation at its level-3 bound.
    module = importlib.import_module(f"target_gym.transfer.catalogues.{task}")
    design, params = tg.make(task)
    hidden = module.hidden_env()
    bound = {e.target: e.magnitude[3] for e in catalogue(task) if e.kind == "deviation"}
    plant = widen(params, type(hidden.default_params), **bound)
    key = jax.random.PRNGKey(7)
    want = _reset_draws(design, params, key, monkeypatch)
    got = _reset_draws(hidden, plant, key, monkeypatch)
    assert want and [n for n, _ in got] == [n for n, _ in want]
    for (_, a), (_, b) in zip(got, want):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_the_core_moves_its_mtc_and_boron_worth_together():
    # ours.json: the most negative MTC (-18e-5) goes with the largest worth
    # (-10.9e-5), both following the core's boron. On every level-3 dev plant
    # the two sit the same share of the way along their ranges.
    for index in range(8):
        _, p = make_plant("reactor", "dev", index, 3)
        mtc = (p.alpha_coolant - -18.0e-5) / (-9.0e-5 - -18.0e-5)
        worth = (p.boron_worth - -10.9e-5) / (-6.7e-5 - -10.9e-5)
        assert 0.0 <= mtc <= 1.0
        np.testing.assert_allclose(mtc, worth, atol=1e-5)


def test_the_catalogue_function_survives_a_real_plant():
    # A task's catalogue lives in the package ``transfer.catalogues``. Under
    # the package's earlier name, ``transfer.catalogue``, importing it (as
    # make_plant does) replaced the API function of that name (2026-12-02).
    from target_gym import transfer

    transfer.make_plant("cstr", "dev", 0, 1)
    module = importlib.import_module("target_gym.transfer.catalogues.cstr")
    assert transfer.catalogue("cstr") == tuple(module.ENTRIES)


@pytest.mark.parametrize("task", TASKS)
def test_the_docs_page_lists_exactly_the_catalogue(task):
    # docs/transfer/<task>.md is what a reader checks a plant against: it
    # names every entry the catalogue carries, and no other.
    page = pathlib.Path(__file__).parents[3] / "docs" / "transfer" / f"{task}.md"
    rows = re.findall(r"^\| `(\w+)` \|", page.read_text(), re.M)
    assert rows == [e.name for e in catalogue(task)]


@pytest.mark.parametrize("task", RESET_HEAVY)
def test_every_plant_starts_from_a_finite_state(task):
    # A design model's reset solves for its operating point in closed form,
    # inside the design's range: a cstr cooled 16 % harder than designed has no
    # rest point at 95 % water on a cold feed and reset to NaN (2026-12-02). The
    # catalogue keeps its plants inside the reset's range: on every level-3 dev
    # plant, 32 resets give finite observations.
    keys = jax.random.split(jax.random.PRNGKey(0), 32)
    env, _ = make_plant(task, "dev", 0, 3)
    reset = jax.jit(jax.vmap(env.reset_env, in_axes=(0, None)))
    for index in range(8):
        obs, _ = reset(keys, make_plant(task, "dev", index, 3)[1])
        assert np.isfinite(np.asarray(obs)).all(), (task, index)
