"""plane3d_racetrack's draft catalogue as the transfer core reads it.

Contract (``transfer.plants``, ``transfer.perturbations.Entry``): a sensor
entry names an observation channel, an actuator entry an action, a field entry
a field of the design params; every entry cites a source or states its
rationale; a deviation names a field the hidden plant adds (the altimeter's
and the airspeed system's errors, read by the hold's limits). The parameter
errors load as a catalogue of their own
(``transfer.register``). At level 0 a plant is the design model bit for bit;
at level 3 every dev plant resets to a finite observation.
"""

import dataclasses

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import scorecard
from target_gym.registry import get
from target_gym.transfer import catalogue, make_plant, register
from target_gym.transfer.catalogues import plane3d_racetrack as C
from target_gym.transfer.perturbations import ACTUATOR_OPS, SENSOR_OPS

TASK = "plane3d_racetrack"


@pytest.mark.parametrize("entries", [C.ENTRIES, C.PARAMETERS])
def test_every_entry_names_something_the_plant_has(entries):
    register(TASK, entries)
    try:
        env, params = tg.make(TASK)
        hidden = C.hidden_env()
        added = {f.name for f in dataclasses.fields(hidden.default_params)}
        fields = {f.name for f in dataclasses.fields(params)}
        added -= fields
        n_obs = env.observation_space(params).shape[0]
        n_act = env.action_space(params).shape[0]
        for e in catalogue(TASK):
            assert e.source, e.name
            if e.op in SENSOR_OPS:
                assert 0 <= e.target < n_obs, e.name
            elif e.op in ACTUATOR_OPS:
                assert 0 <= e.target < n_act, e.name
            elif e.kind == "deviation":
                assert e.target in added, e.name
            else:
                assert e.target in fields, e.name
    finally:
        register(TASK, None)


def test_level_zero_is_the_design_model():
    spec = get(TASK)
    _, params = tg.make(TASK, scenario="moderate_wind")
    env, plant = make_plant(TASK, "dev", 0, 0)
    from target_gym.transfer import apply

    plant = apply((TASK, "dev", 0, 0), params)
    expert = tg.make_expert(TASK)
    want = scorecard.rollouts(spec, params, expert, [5, 6], n_steps=40)
    got = scorecard.rollouts(spec, plant, expert, [5, 6], n_steps=40, env=env)
    np.testing.assert_array_equal(np.asarray(got["reward"]), np.asarray(want["reward"]))


def test_every_level_three_plant_resets_finite():
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    env, _ = make_plant(TASK, "dev", 0, 3)
    reset = jax.jit(jax.vmap(env.reset_env, in_axes=(0, None)))
    for index in range(8):
        obs, _ = reset(keys, make_plant(TASK, "dev", index, 3)[1])
        assert np.isfinite(np.asarray(obs)).all(), index


def test_every_unsourced_magnitude_is_flagged_for_the_owner():
    # Contract (owner, 2026-12-05): every magnitude sourced, or flagged.
    flagged = {e.name for e in C.ENTRIES + C.PARAMETERS if "UNSOURCED" in e.source}
    assert flagged == set(C.UNSOURCED)
