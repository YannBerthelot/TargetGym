"""The observation-only MPCs of boiler_drum, four_tank and battery
(``target_gym.observing.<task>``), which ``scripts/record_v1.py`` records.

Contract (each module's docstring): the MPC acts on its filter's belief, never on
the plant's state, and writes into that belief what the observation shows
exactly. So after the first observation of a window:

- boiler_drum: the window starts lined out at the load and the setpoint it
  reads, so the belief is the plant's reset state, actuators included;
- four_tank: the belief's setpoints are the ones read, and its levels are within
  the readings' error (0.5 mm of scatter, 1 mm steps) of the true levels;
- battery: the belief's contracted response, locked baselines, four known
  prices and the period's requirements are the ones read.

Each first action is inside the action space.
"""

import importlib

import jax
import numpy as np
import pytest

from target_gym import registry
from target_gym.experts.mpc import plan_params


def _first(task, scenario="normal"):
    """The MPC's first action on a fresh window, its belief, and the plant's
    reset observation and state."""
    import record_v1

    spec = registry.get(task)
    params = record_v1.scenario_params(task, scenario)
    env = spec.make_env()
    module = importlib.import_module(f"target_gym.observing.{task}")
    policy = module.observation_only_mpc(env, params, plan_params(spec, params))
    policy.reset()
    obs, state = env.reset_env(jax.random.PRNGKey(200), params)
    action = np.asarray(policy(obs))
    space = env.action_space(params)
    assert np.all(np.isfinite(action))
    assert np.all(action >= np.asarray(space.low)) and np.all(
        action <= np.asarray(space.high)
    )
    return policy.belief.state, obs, state, params


@pytest.fixture(autouse=True)
def _scripts_on_path(monkeypatch):
    import pathlib
    import sys

    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parents[1] / "scripts"))
    sys.modules.pop("record_v1", None)


@pytest.mark.medium
def test_the_boilers_belief_starts_at_the_lined_out_reset():
    belief, obs, state, _ = _first("boiler_drum")
    for field in ("V_wt", "alpha_r", "V_sd", "level_ref", "Q_fuel", "q_feed"):
        np.testing.assert_allclose(
            np.asarray(getattr(belief, field)),
            np.asarray(getattr(state, field)),
            rtol=1e-4,
        )
    np.testing.assert_allclose(
        np.asarray(belief.actuator_held), np.asarray(state.actuator_held), atol=1e-5
    )


@pytest.mark.medium
def test_four_tanks_belief_reads_the_setpoints_and_the_levels():
    belief, obs, state, _ = _first("four_tank")
    assert float(belief.target_h1) == float(obs[4])
    assert float(belief.target_h2) == float(obs[5])
    for field in ("h1", "h2", "h3", "h4"):
        # 0.5 mm of scatter and 1 mm steps: within 3 mm of the truth.
        assert abs(float(getattr(belief, field)) - float(getattr(state, field))) < 3e-3


@pytest.mark.medium
def test_the_batterys_belief_reads_what_the_observation_shows():
    from target_gym.energy.battery.env import (
        N_PERIODS,
        contracted_power,
        period_of,
        requirements,
    )

    belief, obs, state, params = _first("battery")
    # The signal is drawn at the reset, so only reading it puts it in the belief.
    np.testing.assert_allclose(
        float(belief.regulation),
        float(obs[5]) * float(contracted_power(params)),
        rtol=1e-6,
    )
    k = int(period_of(belief.time, params))
    locked = [(k + i) % N_PERIODS for i in range(3)]
    priced = [(k + i) % N_PERIODS for i in range(4)]
    np.testing.assert_allclose(
        np.asarray(belief.baselines)[locked], np.asarray(obs[6:9]) * 1e6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(belief.prices)[priced], np.asarray(obs[13:17]), rtol=1e-6
    )
    out, back = requirements(belief.deficit_export, belief.deficit_import, params)
    np.testing.assert_allclose(
        [float(out) / 3.6e9, float(back) / 3.6e9], np.asarray(obs[9:11]), rtol=1e-5
    )


@pytest.mark.medium
def test_the_boilers_belief_holds_an_upset_once_it_shows():
    # An upset is read as it strikes (boiler_drum's obs 10 and 11): from then
    # the belief caps the firing at what the plant can still deliver.
    import record_v1

    from target_gym.boiler_drum.env import actuator_caps, plan_seconds

    spec = registry.get("boiler_drum")
    params = record_v1.scenario_params("boiler_drum", "id_fan_runback")
    env = spec.make_env()
    module = importlib.import_module("target_gym.observing.boiler_drum")
    policy = module.observation_only_mpc(env, params, plan_params(spec, params))
    policy.reset()
    obs, _ = env.reset_env(jax.random.PRNGKey(200), params)
    policy(obs)
    assert int(policy.belief.state.event_kind) == 0
    struck = np.asarray(obs).copy()
    struck[10] = 60.0  # the fans now hold firing to 60 % of its maximum
    policy(struck)
    belief = policy.belief.state
    assert int(belief.event_kind) == 1
    Q_cap, _ = actuator_caps(belief, plan_seconds(belief, params), params)
    assert float(Q_cap) < float(params.Q_max)


def _boiler(scenario):
    import record_v1

    spec = registry.get("boiler_drum")
    params = record_v1.scenario_params("boiler_drum", scenario)
    env, plan = spec.make_env(), plan_params(spec, params)
    policy = importlib.import_module("target_gym.observing.boiler_drum")
    policy = policy.observation_only_mpc(env, params, plan)
    policy.reset()
    obs, _ = env.reset_env(jax.random.PRNGKey(200), params)
    policy(obs)
    return policy, np.asarray(obs).copy(), plan


@pytest.mark.medium
def test_the_boilers_runback_runs_on_from_the_load_it_reads():
    # A runback shows as the load now (obs 7) falling toward the runback's load
    # (obs 8) while the fans hold the firing (obs 10). Its rate is the load's
    # move over a step. So from now the belief's plan starts at the load read
    # and falls at the rate read, the runback already run counted once.
    from target_gym.boiler_drum.env import load_plan, plan_seconds, runback_target

    policy, obs, plan = _boiler("id_fan_runback")
    load, rate = float(obs[7]), 0.3  # kg/s, and kg/s a second
    struck = obs.copy()
    struck[8], struck[10] = float(runback_target(plan)), 33.3
    policy(struck)
    struck[7] = load - rate * float(plan.delta_t)
    policy(struck)
    belief = policy.belief.state
    now = plan_seconds(belief, plan)
    np.testing.assert_allclose(
        float(load_plan(belief, now, plan)), struck[7], rtol=1e-5
    )
    # 20 s on: 6 kg/s lower, still above the runback's load (46.7 kg/s).
    np.testing.assert_allclose(
        float(load_plan(belief, now + 20.0, plan)), struck[7] - 20.0 * rate, atol=0.01
    )


@pytest.mark.medium
def test_the_boilers_feed_cap_lifts_once_the_standby_pump_shows():
    from target_gym.boiler_drum.env import actuator_caps, plan_seconds, runback_target

    policy, obs, plan = _boiler("feed_pump_trip")
    struck = obs.copy()
    struck[8], struck[11] = float(runback_target(plan)), 40.0
    policy(struck)
    _, q_cap = actuator_caps(
        policy.belief.state, plan_seconds(policy.belief.state, plan), plan
    )
    assert float(q_cap) < float(plan.q_feed_max)
    struck[11] = 100.0  # the standby pump delivers
    policy(struck)
    belief = policy.belief.state
    _, q_cap = actuator_caps(belief, plan_seconds(belief, plan), plan)
    assert float(q_cap) == float(plan.q_feed_max)
