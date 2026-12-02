"""The four catalogues as the transfer core reads them.

Contract (``transfer.plants``, ``transfer.perturbations.Entry``): a catalogue
loads with unique names and a class only ``test`` carries; a sensor entry
names an observation channel and an actuator entry an action; a spread moves a
field of the task's design params, a deviation a field its hidden environment
adds; every entry cites a source.
"""

import dataclasses
import importlib

import pytest

import target_gym as tg
from target_gym.transfer import catalogue
from target_gym.transfer.perturbations import ACTUATOR_OPS, SENSOR_OPS

TASKS = ("cstr", "distillation", "hvac", "reactor")


def _fields(params):
    return {f.name for f in dataclasses.fields(params)}


@pytest.mark.parametrize("task", TASKS)
def test_every_entry_names_something_the_plant_has(task):
    module = importlib.import_module(f"target_gym.transfer.catalogue.{task}")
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
