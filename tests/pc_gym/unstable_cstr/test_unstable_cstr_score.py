"""The LDPE autoclave's score in kg of polymer (the owner's pick, 2026-12-06:
"One more search, else kg"; no open off-grade discount was found).

Contract:

- The job is polymer on grade [L1, p. 3]: a second with the zone within
  ``T_band`` of its setpoint costs nothing.
- A second outside it loses that second's design production, whether the
  polymer is made off grade or, the reactor gone cold, not made at all: a cold
  reactor is no cheaper than an off-grade one.
- The design production is the feed's mass flow times the conversion the
  adiabatic energy balance allows at the setpoint, c_p (T_sp - T_feed) / (-dH /
  M_w).
- A trip loses a day of design production (the source's "one day to change the
  mixer" after a decomposition, Hydrocarbon Engineering, 6 Sep 2021), so it costs
  more than any episode of untripped steps.

Expected values by hand: 8 kg/s x 2500 J/(kg K) x (513 - 353) K x 28.05 kg/kmol
/ 93.6e6 J/kmol = 0.958974 kg/s; a 1 s step loses 0.958974 kg, a day 86 400 of
them, 82 855.4 kg.
"""

import jax
import numpy as np
import pytest

from target_gym.pc_gym.unstable_cstr.env import (
    UnstableCSTRParams,
    compute_reward,
    compute_reward_terms,
)
from target_gym.pc_gym.unstable_cstr.env_jax import UnstableCSTR

P = UnstableCSTRParams()
STEP_KG = 8.0 * 2500.0 * (513.0 - 353.0) * 28.05 / 93.6e6  # 0.958974
DAY_KG = 86_400 * STEP_KG


def _state(T):
    _, s = UnstableCSTR().reset_env(jax.random.PRNGKey(0), P)
    return s.replace(T=T, target_T=513.0)


@pytest.mark.parametrize("T", [513.0, 513.9, 512.1])
def test_a_second_on_grade_costs_nothing(T):
    terms = compute_reward_terms(_state(T), P)
    assert sum(float(v) for v in terms.values()) == 0.0


@pytest.mark.parametrize("T", [514.1, 511.9, 400.0])
def test_a_second_off_grade_or_cold_loses_a_second_of_design_production(T):
    terms = compute_reward_terms(_state(T), P)
    assert float(terms["failure"]) == 0.0
    assert sum(float(v) for v in terms.values()) == pytest.approx(STEP_KG, rel=1e-5)
    assert float(compute_reward(_state(T), P)) == pytest.approx(-STEP_KG, rel=1e-5)


def test_a_trip_loses_a_day_of_design_production():
    terms = compute_reward_terms(_state(float(P.T_trip) + 1.0), P)
    assert float(terms["failure"]) == pytest.approx(DAY_KG, rel=1e-5)
    assert sum(float(v) for k, v in terms.items() if k != "failure") == 0.0
    # More than an episode wholly off grade: tripping never pays.
    assert DAY_KG > P.max_steps_in_episode * STEP_KG


# The planner's objective (oracle.off_grade). Contract: the score's off-grade
# step in expectation over the zone read to the thermocouple's resolution
# (``e_floor``): symmetric about the setpoint and least there, half a step at the
# band's edge, and the score's step itself as the resolution shrinks. Expected
# values by hand: Phi(0) = 1/2, Phi(-1) = 0.158655, Phi(-2) = 0.022750.


@pytest.mark.parametrize(
    "e, floor, want",
    [
        (0.0, 1.0, 2 * 0.158655),  # Phi(-1) on each side
        (1.0, 1.0, 0.5 + 0.022750),  # at the edge: Phi(0), and Phi(-2) beyond
        (-1.0, 1.0, 0.5 + 0.022750),
        (0.5, 0.01, 0.0),  # inside, the resolution fine
        (1.5, 0.01, 1.0),  # outside
    ],
)
def test_the_planner_pays_the_off_grade_step_in_expectation(e, floor, want):
    from target_gym.pc_gym.unstable_cstr.oracle import off_grade

    cost = float(off_grade(e, P.replace(e_floor=floor)))
    assert cost == pytest.approx(want * STEP_KG, rel=1e-4, abs=1e-9)


# The start and the grade change (2026-12-06 probe on the kg score). Contracts:
# - the observation-only MPC holds the initiator pump where the observation shows
#   it (obs 1, percent of its span) for one residence time after a reset, while
#   its filter settles (the reset holds each plant's own steady feed, which the
#   filter's mean reset does not know), then plans;
# - off the band, the plan pays more the further the zone is, so a plan 24 K below
#   a new grade feeds more initiator than the hold. Seen: with the off-grade
#   expectation alone, flat a few kelvin out, it held for 956 s.


class _Planner:
    def __init__(self):
        self.calls = 0

    def reset(self):
        self.calls = 0

    def step(self, obs, state):
        self.calls += 1
        return np.array([0.7])


def test_the_mpc_holds_the_pump_the_reading_shows_for_one_residence_time():
    from target_gym.pc_gym.unstable_cstr.oracle import WarmUp, warm_up_steps

    assert warm_up_steps(P) == 31  # 0.498 m3 x 499 kg/m3 / 8 kg/s = 31.06 s
    planner = _Planner()
    policy = WarmUp(planner, 3)
    obs = np.array([512.9, 44.08, 513.0])
    held = [float(policy.step(obs, None)[0]) for _ in range(3)]
    assert held == pytest.approx([44.08 / 50.0 - 1.0] * 3)
    assert planner.calls == 0
    assert float(policy.step(obs, None)[0]) == pytest.approx(0.7)
    policy.reset()
    assert float(policy.step(obs, None)[0]) == pytest.approx(44.08 / 50.0 - 1.0)


@pytest.mark.medium
def test_a_plan_far_below_a_new_grade_feeds_more_initiator_than_the_hold():
    from target_gym.experts.mpc import plan_params
    from target_gym.pc_gym.unstable_cstr.oracle import make_unstable_cstr_mpc
    from target_gym.registry import get

    spec = get("unstable_cstr")
    env, p = spec.make_env(), spec.make_test_params()
    obs, s = env.reset_env(jax.random.PRNGKey(201), p)
    s = s.replace(target_T=s.target_T + 24.0)  # the other grade, 537 K
    hold = float(s.I_f - p.I_f_min) / float(p.I_f_max - p.I_f_min) * 2.0 - 1.0
    mpc = make_unstable_cstr_mpc(env, plan_params(spec, p))
    move = float(np.atleast_1d(mpc.step(obs, s))[0])
    assert move > hold + 0.05
