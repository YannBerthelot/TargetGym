"""plane's hidden-plant catalogue and hidden env, as the transfer core reads them.

Contract (``transfer.plants``, ``transfer.perturbations.Entry``, and the owner's
pick of 2026-12-06, "Bands on indicated values"):

- a sensor entry names an observation channel, an actuator entry an action, a
  field entry a field of the design params; every entry cites a source or says
  it is unsourced, and every unsourced one is listed for the owner;
- at level 0 a plant is the design model bit for bit, and at level 3 every dev
  plant resets to a finite observation;
- on a plant, the bands are read on what the instruments show: the altitude
  band [RVSM A.4.1.4, "about the acquired altitude"] on the altimeter's reading
  and the speed band [AIM 4-4-12] on the airspeed indicator's, each the true
  value plus that instrument's systematic error (its bias and drift; noise and
  lag are the controller's to filter). The fuel stays on the true state.
"""

import dataclasses

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import scorecard
from target_gym.registry import get
from target_gym.transfer import apply, catalogue, make_plant
from target_gym.transfer.catalogues import plane as C
from target_gym.transfer.perturbations import ACTUATOR_OPS, SENSOR_OPS

TASK = "plane"
BANDS = ("tracking", "running", "level_off")


def test_every_entry_names_something_the_plant_has():
    env, params = tg.make(TASK)
    fields = {f.name for f in dataclasses.fields(params)}
    n_obs = env.observation_space(params).shape[0]
    n_act = env.action_space(params).shape[0]
    for e in catalogue(TASK):
        assert e.source, e.name
        if e.op in SENSOR_OPS:
            assert 0 <= e.target < n_obs, e.name
        elif e.op in ACTUATOR_OPS:
            assert 0 <= e.target < n_act, e.name
        else:
            assert e.target in fields, e.name


def test_every_unsourced_magnitude_is_flagged_for_the_owner():
    flagged = {e.name for e in C.ENTRIES if e.source.startswith("UNSOURCED")}
    assert flagged == set(C.UNSOURCED)


def test_level_zero_is_the_design_model():
    # Physics and actions bit for bit; the reward to 2 float32 steps (owner,
    # 2026-12-07, "Bound these two at 2 ulp"), since the hidden env's second
    # reading of the terms changes how XLA compiles the 2D economy term's
    # transcendentals (transfer.hidden.plane). The rounding happens in the
    # sum, at the economy's scale of 1.0, where 2 steps are 2.4e-7: the bound
    # is absolute, since a relative 2.4e-7 is 4 steps on a reward just under 1.
    spec = get(TASK)
    _, params = tg.make(TASK, scenario="normal")
    env, _ = make_plant(TASK, "dev", 0, 0)
    plant = apply((TASK, "dev", 0, 0), params)
    expert = tg.make_expert(TASK)
    want = scorecard.rollouts(spec, params, expert, [5, 6], n_steps=40)
    got = scorecard.rollouts(spec, plant, expert, [5, 6], n_steps=40, env=env)
    np.testing.assert_array_equal(
        np.asarray(got["actions"]), np.asarray(want["actions"])
    )
    np.testing.assert_allclose(
        np.asarray(got["reward"]), np.asarray(want["reward"]), rtol=0, atol=2.4e-7
    )


def test_every_level_three_plant_resets_finite():
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    env, _ = make_plant(TASK, "dev", 0, 3)
    reset = jax.jit(jax.vmap(env.reset_env, in_axes=(0, None)))
    for index in range(8):
        obs, _ = reset(keys, make_plant(TASK, "dev", index, 3)[1])
        assert np.isfinite(np.asarray(obs)).all(), index


def _plant_and_state(index=1, level=3):
    """A level-3 dev plant's params on the calm scenario, and a reset state at
    the window's 600th second."""
    _, params = tg.make(TASK, scenario="calm")
    plant = apply((TASK, "dev", index, level), params)
    _, state = tg.make(TASK)[0].reset_env(jax.random.PRNGKey(3), params)
    return params, plant, state.replace(time=600)


def test_the_bands_read_the_instruments_and_the_fuel_the_true_state():
    from target_gym.transfer.hidden.plane import indicated_terms

    params, plant, s = _plant_and_state()
    t = plant.transfer
    dz = float(t["altimeter_bias"])
    dv = float(t["airspeed_bias"] + t["airspeed_drift"] * 600 * params.delta_t)
    assert dz != 0.0 and dv != 0.0  # this plant's instruments read off
    # The aircraft where its instruments read the design state's values: the
    # plant charges the bands the design charges on what it reads, and its
    # own true fuel.
    true = s.replace(z=s.z - dz, x_dot=s.x_dot - dv)
    design = tg.make(TASK)[0]
    want = design.reward_terms(s, params)
    got = indicated_terms(true, plant, False)
    for k in BANDS:
        np.testing.assert_allclose(float(got[k]), float(want[k]), rtol=1e-5, atol=1e-9)
    fuel = design.reward_terms(true, params)["economy"]
    assert float(got["economy"]) == float(fuel)


def test_a_plant_reading_off_pays_the_indicated_terms():
    from target_gym.transfer.catalogues.plane import hidden_env
    from target_gym.transfer.hidden.plane import indicated_terms

    params, plant, s = _plant_and_state()
    hidden = hidden_env()
    action = hidden.trim_action(s, plant)
    _, new, reward, _, info = hidden.step_env(jax.random.PRNGKey(0), s, action, plant)
    assert not bool(info["tripped"])
    terms = indicated_terms(new, plant, False)
    total = sum(float(v) for v in terms.values())
    assert float(reward) == pytest.approx(-total, rel=1e-6)


def test_the_docs_page_lists_exactly_the_catalogue():
    # docs/transfer/plane.md is what a reader checks a plant against: it names
    # every entry the catalogue carries, and no other, in its order.
    import pathlib
    import re

    page = pathlib.Path(__file__).parents[3] / "docs" / "transfer" / "plane.md"
    rows = re.findall(r"^\| `(\w+)` \|", page.read_text(), re.M)
    assert rows == [e.name for e in catalogue(TASK)]
