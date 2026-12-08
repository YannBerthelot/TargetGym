"""pH's observation-only MPC (v1 item 5, as the owner read it on 2026-11-28).

Contract:

- The planner is the registry's MPC fed the shared estimator's belief
  (``estimation.ObservationOnly``), which reads the two pH probes, late and
  lagged as they are, by secants, the solve being a bisection.
- What the controller knows exactly it is told: the influent flow is metered
  (obs 6), so the belief's influent is the meter's, and no schedule the reset
  drew moves in its model (``known``).
- The influent's acid strength, which no reading shows and the reset schedules
  unannounced, is estimated as a random walk whose variance over an episode is
  what the scenario's upsets add: two, each uniform within its size, so
  ``2 size^2 / 3`` spread over the episode's steps; none on a day with no upsets.
- The four invariants walk by an allowance for the filter's own error, the same
  on each (the shared estimator's pH test sets its size on the design plant), and
  the same in pH on every scenario.

Expected values: the meter's reading, and the walk by hand.
"""

import jax
import numpy as np
import pytest

from target_gym.pc_gym.ph_neutralization.env import PHParams, acid_scale, influent_flow
from target_gym.pc_gym.ph_neutralization.env_jax import PHNeutralization

P = PHParams()


@pytest.mark.parametrize("step", [0, 700, 1439])
def test_the_belief_reads_the_metered_influent_and_holds_the_acid_still(step):
    from target_gym.observing.ph_neutralization import observed

    bad = P.replace(acid_upset_size=0.2, flow_swing=0.2)
    env = PHNeutralization()
    obs, s = env.reset_env(jax.random.PRNGKey(4), bad)
    obs = obs.at[6].set(19.3)  # a metered influent, mL/s
    s = s.replace(time=step, upset_levels=s.upset_levels.at[0].set(1.17))
    known = observed(bad)["known"](s, obs)
    assert float(influent_flow(known, bad)) == pytest.approx(19.3, rel=1e-6)
    assert float(acid_scale(known, bad)) == pytest.approx(1.17, rel=1e-6)


@pytest.mark.parametrize(
    "size, want", [(0.0, 0.0), (0.2, np.sqrt(2 * 0.04 / 3 / 1440))]
)
def test_the_acid_walks_by_the_variance_the_scenarios_upsets_add(size, want):
    from target_gym.observing.ph_neutralization import observed

    walk = observed(P.replace(acid_upset_size=size))["random_walk"]
    assert walk["upset_levels[0]"] == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_the_invariants_carry_one_allowance_for_the_filters_own_error():
    from target_gym.observing.ph_neutralization import (
        INVARIANT_ALLOWANCE,
        observed,
    )

    walk = observed(P)["random_walk"]
    assert {walk[f] for f in ("Wa", "Wb", "Wa_s1", "Wb_s1")} == {INVARIANT_ALLOWANCE}


# The allowance in pH (2026-12-06 room probe, buffer loss). Contract: the walk is
# the same allowance in the probe's units on every scenario: in M it is the design
# plant's allowance times the ratio of the titration's slope there to its slope at
# the scenario's own operating point (the reset's set point at its nominal buffer).
# With the buffer gone the curve is about 20 times steeper, and an allowance of
# 1e-5 M a step held the stated spread at 0.13 to 0.57 pH where the error was 0.01
# to 0.08. Expected values: the slopes by central differences of the env's own pH
# solve at the steady state, not the planner's derivative.


def _slope(p):
    from target_gym.pc_gym.ph_neutralization.env import (
        solve_pH,
        steady_base_flow,
        steady_state_invariants,
    )

    q3 = steady_base_flow(p.setpoint_pH, p.q2_nominal, p)
    Wa, Wb = steady_state_invariants(q3, p.q2_nominal, p)
    d = 2e-6  # M: a 0.006 to 0.13 pH swing, far above the bisection's 1.3e-5 steps
    return float(solve_pH(Wa + d, Wb, p) - solve_pH(Wa - d, Wb, p)) / (2 * d)


@pytest.mark.parametrize("buffer", [0.55, 0.0])
def test_the_invariants_walk_is_the_same_allowance_in_ph_on_every_scenario(buffer):
    from target_gym.observing.ph_neutralization import (
        INVARIANT_ALLOWANCE,
        observed,
    )

    p = P.replace(q2_nominal=buffer)
    walk = observed(p)["random_walk"]
    in_pH = INVARIANT_ALLOWANCE * abs(_slope(P))
    for f in ("Wa", "Wb", "Wa_s1", "Wb_s1"):
        assert walk[f] * abs(_slope(p)) == pytest.approx(in_pH, rel=0.02)


@pytest.mark.medium
def test_on_buffer_loss_the_stated_spread_matches_the_error_once_settled():
    """The filter alone on the true plant, valves held as the reset left them:
    from 20 to 60 steps (the warm-up) its mean stated pH spread is within a
    factor 3 of its realised RMS error, either way (shipped: about 10 times)."""
    import jax.numpy as jnp

    from target_gym.estimation import Estimator
    from target_gym.experts.mpc import plan_params
    from target_gym.observing.ph_neutralization import (
        OBSERVED_CHANNELS,
        OBSERVED_FIELDS,
        observed,
    )
    from target_gym.registry import get

    p = P.replace(q2_nominal=0.0)
    plan = plan_params(get("ph_neutralization"), p)
    env = PHNeutralization()
    est = Estimator(
        env, p, OBSERVED_FIELDS, channels=OBSERVED_CHANNELS, model=plan,
        linearize="cubature", **observed(p),
    )  # fmt: skip
    obs, s = env.reset_env(jax.random.PRNGKey(300), p)
    a = jnp.array([0.5, -1.0])
    b, spread, error = est.reset(obs), [], []
    for t in range(60):
        obs, s, *_ = env.step_env(jax.random.PRNGKey(10_000 + t), s, a, p)
        b = est.update(b, a, obs)
        if t >= 20:
            spread.append(float(est.std(b)["pH"]))
            error.append(float(b.state.pH - s.pH))
    ratio = np.mean(spread) / np.sqrt(np.mean(np.square(error)))
    assert 1 / 3 <= ratio <= 3


# The hedge (2026-12-05 room probe). Contract: the observation-only planner keeps
# the discharge further inside the permit's low edge by ``z`` times the spread its
# estimator states for the discharge pH, set afresh from each belief; the plant,
# the cost and every other output of the planner's step stay as they are. With no
# hedge the planner is the full-state MPC's, unchanged. Expected values by hand:
# z x the stated spread; a hedge of h pH moves the limit's reading h / 0.01.


class _FakeEstimator:
    """The estimator's port (reset, update, std): a belief whose discharge-pH
    spread the test sets."""

    def __init__(self, spreads):
        self.spreads = list(spreads)

    def reset(self, obs):
        return self.spreads.pop(0)

    def update(self, belief, action, obs):
        return self.spreads.pop(0)

    def std(self, belief):
        return {"pH": np.asarray(belief), "Wa": np.asarray(1.0)}


def test_the_hedge_is_z_times_the_stated_discharge_spread_of_each_belief():
    from target_gym.observing.ph_neutralization import Hedge, hedged

    hedge = Hedge()
    est = hedged(_FakeEstimator([0.01, 0.04, 0.002]), hedge, z=2.5)
    est.reset(None)
    assert hedge.value == pytest.approx(0.025)
    b = est.update(None, None, None)
    assert hedge.value == pytest.approx(0.10)
    est.update(b, None, None)
    assert hedge.value == pytest.approx(0.005)


@pytest.mark.parametrize("h", [0.0, 0.05, 0.3])
def test_a_hedge_reads_the_permit_limit_that_much_lower_and_nothing_else(h):
    import jax.numpy as jnp

    from target_gym.experts.mpc import plan_params
    from target_gym.observing.ph_neutralization import Hedge, hedged_model
    from target_gym.oracles.controller import enable_x64, float64
    from target_gym.pc_gym.ph_neutralization.oracle import ph_model
    from target_gym.registry import get

    spec = get("ph_neutralization")
    env = spec.make_env()
    with enable_x64():
        p = float64(plan_params(spec, P))
        _, s = env.reset_env(jax.random.PRNGKey(3), p)
        s = float64(s)
        plain, hedge = ph_model(env, p), Hedge()
        hedge.value = h
        model = hedged_model(env, p, hedge)
        u = jnp.array([0.1, -0.6])
        x = plain.state_x(s)
        a = plain.step({"task": plain.data(s)}, x, u, 5)
        b = model.step({"task": model.data(s)}, x, u, 5)
    np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))  # the plant
    assert float(a[1]) == float(b[1])  # the cost
    np.testing.assert_array_equal(np.asarray(a[3]), np.asarray(b[3]))  # the reading
    # The limit's reading, in hundredths of a pH: h lower.
    assert float(a[2][0] - b[2][0]) == pytest.approx(h / 0.01, abs=1e-9)


# The warm-up (2026-12-05 room probe). Contract: for its first ``steps`` calls
# after a reset the planner is not asked; the valves stay where the observation
# shows them (obs 1 and 5, percent of each valve's span, as raw moves); from
# then on every call goes to the planner. A reset starts the count again.


class _Planner:
    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def step(self, obs, state):
        self.calls += 1
        return np.array([0.3, -0.2])


def test_the_warm_up_holds_the_valves_the_observation_shows_then_plans():
    from target_gym.observing.ph_neutralization import WarmUp

    planner = _Planner()
    policy = WarmUp(planner, steps=3)
    obs = np.zeros(8)
    obs[1], obs[5] = 75.0, 10.0  # base valve 75 % open, trim 10 %
    held = [policy.step(obs, None) for _ in range(3)]
    for move in held:
        np.testing.assert_allclose(move, [0.5, -0.8])
    assert planner.calls == 0
    np.testing.assert_allclose(policy.step(obs, None), [0.3, -0.2])
    assert planner.calls == 1
    policy.reset()
    np.testing.assert_allclose(policy.step(obs, None), [0.5, -0.8])
    assert planner.calls == 1
