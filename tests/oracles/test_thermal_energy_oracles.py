"""The thermal and energy oracles plan the task's own score.

Contract (task request, charter J3: the ceiling is the best cost an oracle finds
with the true model, the true state and the future): for any plan, the cost the
oracle's planner charges it equals the cost the env charges when the plan is
replayed on it from the same state with the same future. Checked on tiny cases
built to make every priced term non-zero, at smoothing width 0, where the
planner's model is exact:

- boiler_drum: the imbalance at the price the reward states, GBP 80/MWh of
  steam's generation at 3.5 kg/kWh: 2 s / 3.5 / 1000 * 80 = GBP 0.0457 per
  kg/s off the plan past the meter's 0.047 kg/s;
- hvac: kelvin-hours outside the band at the work-loss price, 0.25 h *
  0.02 * 0.10 * 150 * 31.8 = EUR 2.385 per K per step, and the electricity.
  The reward carries no stored heat. The evaluation charges, once, what the
  store is short at the scored window's end against its start, at the dearest
  heat price, and credits nothing (owner, 2026-11-27, the RL research review's
  H2). A windowed plan pays each step's reward cost inside the window, and the
  shortfall once at its end, as a surrogate hinge that K8's replay leaves out:
  ``planned[end] = -r_end + max(store[first - 1] - store[end], 0)``;
- wind_turbine: lost production and pitch wear (the tower's fatigue is not
  planned, PHYSICS.md; the comparison leaves it out on both sides);
- battery: the plan is the baselines, and the oracle's cost of them is what
  the scoring run (``benchmark.run_policy``) charges them; its search finds
  no plan a fine grid beats.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.benchmark import episode_keys, episodes_of, run_policy, task_info
from target_gym.oracles.controller import enable_x64, float64, hinge_costs
from target_gym.registry import REGISTRY

pytestmark = pytest.mark.medium


def plan_and_replay(task, model, data_of, moves, start=lambda s: s, **over):
    """(planned, replayed, env terms) of ``moves`` from the seed-100 reset.
    Both sides run under x64, so a ceiling's disturbance path is read under
    x64 too (``as_called``): the replay's draws are x64's, and the check is
    the model's exactness on its data. That the path is the float32 scored
    run's is ``test_ceiling_weather_is_the_float32_episodes_under_x64``."""
    spec = REGISTRY[task]
    env = spec.make_env()
    p = spec.make_test_params(**over)
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    keys = steps[:, 0]
    with enable_x64():
        p64 = float64(p)
        st = start(float64(env.reset_env(resets[0], p)[1]))
        tm = model(env, p64)
        d = {"task": float64(data_of(env, p64, st, keys)), "widths": jnp.zeros(5)}
        x, planned = tm.state_x(st), 0.0
        for t, u in enumerate(moves):
            x, c, y = tm.step(d, x, jnp.asarray(u, jnp.float64), t)[:3]
            planned += float(c + hinge_costs(tm.hinges, jnp.asarray(y)))
        s, replayed, terms = st, 0.0, {}
        for t, u in enumerate(moves):
            u = jnp.asarray(u, jnp.float64)
            a = u if tm.action is None else tm.action(s, u)
            _, s, r, _, info = env.step_env(keys[t], s, a, p64)
            assert not bool(info["tripped"])
            replayed -= float(r)
            for k, v in env.reward_terms(s, p64).items():
                terms[k] = terms.get(k, 0.0) + float(v)
    return planned, replayed, terms


def as_called(fn, *args):
    """Runs ``fn`` in the caller's mode: the exact path for an x64 replay."""
    return fn(*args)


#: The wind planner leaves the overspeed supervisor's blend out by design: it
#: keeps the supervisor's level under ``SUPERVISOR_LEVEL``, where the blend moves
#: no command by more than that share of the way to feather (oracle.py). The
#: level is a sigmoid, never exactly 0, so on the shipped plant a replay sits
#: 1.8e-9 to 1.3e-4 off the plan. The exact checks below run with the supervisor
#: off, where the model is the plant's, and
#: ``test_wind_plan_keeps_the_supervisor_under_the_level_its_model_assumes``
#: checks the condition on the shipped plant (owner, 2026-12-07).
NO_SUPERVISOR = {"supervisor": 0.0}


def test_boiler_plan_costs_what_the_env_charges():
    from target_gym.boiler_drum.oracle import boiler_model, ceiling_data

    # Pressure 3 bar off nominal: the valve passes 3/p_nom more than the plan.
    planned, replayed, terms = plan_and_replay(
        "boiler_drum",
        boiler_model,
        ceiling_data,
        [[1.0, -1.0], [0.5, 0.0], [-1.0, 1.0], [0.0, 0.3]],
        start=lambda s: s.replace(pressure=s.pressure + 3.0),
    )
    assert terms["imbalance"] > 0.0
    np.testing.assert_allclose(planned, replayed, rtol=1e-9)


def test_boiler_hinge_is_priced_per_kg_of_steam_at_the_imbalance_price():
    from target_gym.boiler_drum.oracle import boiler_model

    spec = REGISTRY["boiler_drum"]
    (hinge,) = boiler_model(spec.make_env(), spec.make_test_params()).hinges
    assert hinge.absolute and hinge.tol == pytest.approx(0.047)
    assert hinge.weight == pytest.approx(2.0 / 3.5 / 1000.0 * 80.0)


def test_hvac_plan_costs_what_the_env_charges():
    from target_gym.hvac.oracle import ceiling_data, hvac_model

    # A cold building at 09:00, occupied: the room under the band. Full
    # supply, then water below the core (no heat), then in between.
    planned, replayed, terms = plan_and_replay(
        "hvac",
        hvac_model,
        partial(ceiling_data, run_as=as_called),
        [[1.0], [-1.0], [-0.2], [0.4]],
        start=lambda s: s.replace(time=36, T_mass=s.T_mass - 4.0, T_core=19.5),
    )
    assert terms["comfort"] > 0.0 and terms["electricity"] > 0.0
    np.testing.assert_allclose(planned, replayed, rtol=1e-9)


def _windowed(moves, start=36, start_store=None, **state):
    """Each step of ``moves`` from the seed-100 reset at step ``start`` with
    ``state`` set, the plan windowed on steps 38 and 39: what the plan pays,
    what of it K8's replay compares, the reward's cost of the env's step, and the
    env's value of the store after it."""
    from target_gym.hvac.oracle import ceiling_data, hvac_model

    spec = REGISTRY["hvac"]
    env, p = spec.make_env(), spec.make_test_params()
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    keys = steps[:, 0]
    with enable_x64():
        p64 = float64(p)
        st = float64(env.reset_env(resets[0], p)[1]).replace(time=start, **state)
        tm = hvac_model(env, p64, window=(38, 40), start_store=start_store)
        d = {
            "task": float64(ceiling_data(env, p64, st, keys, run_as=as_called)),
            "widths": jnp.zeros(5),
        }
        x, planned, compared = tm.state_x(st), [], []
        for t, u in enumerate(moves):
            x, c, y = tm.step(d, x, jnp.asarray(u, jnp.float64), t)[:3]
            y = jnp.asarray(y)
            planned.append(float(c + hinge_costs(tm.hinges, y)))
            compared.append(float(c + hinge_costs(tm.hinges, y, surrogates=False)))
        s, charged, store = st, [], []
        for t, u in enumerate(moves):
            _, s, r, _, _ = env.step_env(keys[t], s, jnp.asarray(u, jnp.float64), p64)
            charged.append(-float(r))
            store.append(float(env.stored_value(s, p64)))
    return planned, compared, charged, store


def test_hvac_ceiling_plans_on_the_scored_window_alone():
    """Owner, 2026-11-25 (review finding 1): the ceiling plans on what the task
    scores, the steps of its scored window, and nothing before or after; a store
    left fuller earns nothing (2026-11-27, H2). A window of steps 38 and 39 from a
    plan at step 36, full supply into a cold slab: the plan pays the reward's
    cost on its third and fourth steps only."""
    planned, _, charged, store = _windowed([[1.0]] * 5, T_core=19.5)
    assert store[3] > store[1]  # the store ends the window fuller
    assert planned[:2] == [0.0, 0.0] and planned[4] == 0.0
    np.testing.assert_allclose(planned[2:4], charged[2:4], rtol=1e-9)


def test_hvac_plan_pays_the_stores_shortfall_once_at_the_windows_end():
    """The evaluation's edge charge (2026-11-27, H2): the store's value at the
    dearest heat price after step 37 less its value after step 39, the window's
    last, when that is positive, paid on that step; K8's replay compares the
    reward's cost alone. The supply shut on a warm slab drains the store."""
    planned, compared, charged, store = _windowed([[-1.0]] * 5, T_core=30.0)
    shortfall = store[1] - store[3]
    # The store ends the window emptier, by EUR 0.008 (0.37 MJ) over its 30 min:
    # the morning's gains cover most of the building's loss.
    assert shortfall > 1e-3
    np.testing.assert_allclose(planned[2], charged[2], rtol=1e-9)
    np.testing.assert_allclose(planned[3], charged[3] + shortfall, rtol=1e-9)
    np.testing.assert_allclose(compared[2:4], charged[2:4], rtol=1e-9)


@pytest.mark.parametrize("window_start", [10.0, 90.0])
def test_hvac_plan_started_inside_the_window_pays_against_the_windows_start(
    window_start,
):
    """A receding plan solved inside the window charges its end against the
    store's value at the window's start, which the oracle read as it passed: a
    plan from step 39, the window's last, pays the store's drop from that value
    (EUR 90 is above the slab's EUR 65 at 30 C, EUR 10 below it)."""
    planned, _, charged, store = _windowed(
        [[-1.0]], start=39, start_store=lambda: window_start, T_core=30.0
    )
    short = max(window_start - store[0], 0.0)
    np.testing.assert_allclose(planned[0], charged[0] + short, rtol=1e-9)


def test_hvac_plan_inside_the_window_needs_the_windows_start():
    with pytest.raises(ValueError, match="window"):
        _windowed([[-1.0]], start=39, T_core=30.0)


def test_hvac_receding_oracle_reads_the_store_as_it_passes_the_windows_start():
    """The receding oracle, run on a six-step episode windowed on steps 2 and 3:
    past the window's start it plans against the store's value there, every solve
    converges, and no replay trips. Its replay does not match its plan to
    rounding: the slab heat is smoothed at its measured width (0.38 K since
    9d311189), and K8 reports that gap without bounding it, so it is not asserted
    here (owner, picker 2026-11-29, "Drop the 1e-6 line"). The exact replay, at
    width 0, is ``test_the_exact_rewrites_replay_on_the_env[hvac-False]``."""
    from target_gym.experts.mpc import plan_params
    from target_gym.hvac.oracle import WindowOracle

    spec = REGISTRY["hvac"]
    env = spec.make_env()
    p = spec.make_test_params(max_steps_in_episode=6)
    oracle = WindowOracle(env, plan_params(spec, p), "hvac", window=(2, 4))
    obs, s = env.reset_env(jax.random.PRNGKey(100), p)
    states = []
    for t in range(6):
        states.append(s)
        u = jnp.atleast_1d(jnp.asarray(oracle.step(obs, s), jnp.float32))
        obs, s, _, _, _ = env.step_env(jax.random.PRNGKey(t), s, u, p)
    with enable_x64():
        planned_from = oracle.model.state_x(float64(states[3]))
        at_start = env.stored_value(float64(states[2]), oracle.params)
    assert float(planned_from[2]) == pytest.approx(float(at_start), rel=1e-12)
    report = oracle.solver_report()
    assert report["solver_failures"] == 0 and report["solver_capped"] == 0
    assert report["solver_replay_trips"] == 0


def test_hvac_oracles_plan_on_the_tasks_scored_window():
    """The registry's oracle (the ceiling and the receding line) is windowed on
    the task's evaluation: a step in the burn-in costs the plan nothing."""
    from target_gym.hvac.oracle import make_hvac_mpc

    spec = REGISTRY["hvac"]
    env, p = spec.make_env(), spec.make_test_params()
    tm = make_hvac_mpc(env, p).model
    st = env.reset_env(jax.random.PRNGKey(0), p)[1].replace(T_core=19.5)
    d = {"task": (st.time, st.weather_dev, None), "widths": jnp.zeros(5)}
    _, c, y = tm.step(d, tm.state_x(st), jnp.ones(1), 0)[:3]
    assert float(c) == 0.0
    assert float(hinge_costs(tm.hinges, jnp.asarray(y))) == 0.0


#: An occupied 15-minute step of the member's work, EUR: 0.25 h x 0.10 people/m^2
#: x 150 m^2 x EUR 31.8 an hour = 119.25.
STEP_WORK = 0.25 * 0.10 * 150.0 * 31.8
#: The room's lost work past each band edge, as shares of an hour's work per
#: kelvin to the k, from the curve's printed coefficients (Seppanen, Fisk and Lei
#: 2006, Fig. 2: P = 0.1647524 T - 0.0058274 T^2 + 0.0000623 T^3 - 0.4685328),
#: expanded by hand in the distance d past the edge.
#: Below 21 C, P(21) - P(21 - d) = P'(21) d - P''(21)/2 d^2 + c3 d^3:
#:   P'(21) = 0.1647524 - 0.2447508 + 0.0824229 = 0.0024245,
#:   -P''(21)/2 = 0.0058274 - 3 x 0.0000623 x 21 = 0.0019025, c3 = 0.0000623.
#: Above 26 C, P(26) - P(26 + d) = -P'(26) d - P''(26)/2 d^2 - c3 d^3:
#:   -P'(26) = -(0.1647524 - 0.3030248 + 0.1263444) = 0.011928,
#:   -P''(26)/2 = 0.0058274 - 3 x 0.0000623 x 26 = 0.000968; the cubic's -c3 is
#:   negative and a hinge cannot carry it (PR 333), so the rows stop at d^2.
BELOW_EDGE = (0.0024245, 0.0019025, 0.0000623)
ABOVE_EDGE = (0.011928, 0.000968)


def test_hvac_comfort_hinges_are_priced_at_the_work_loss():
    """The owner's published curve (2026-11-28, PR 333): the room's lost work past
    each band edge as the curve's terms in the distance past it, three below and
    two above, at an occupied step's work; the floor's kelvin-hours at 2 % of it
    (``comfort_price``, EUR 2.385 a step); then the store's shortfall, in euros at
    one euro each, which the env never charges (a surrogate)."""
    from target_gym.hvac.oracle import hvac_model

    spec = REGISTRY["hvac"]
    hinges = hvac_model(spec.make_env(), spec.make_test_params()).hinges
    shares = BELOW_EDGE + ABOVE_EDGE
    floor = 0.25 * 0.02 * 0.10 * 150.0 * 31.8
    # Decimal products in float64: a few ulps apart at most.
    assert [h.weight for h in hinges] == pytest.approx(
        [STEP_WORK * w for w in shares] + [floor, 1.0], rel=1e-9
    )
    assert [h.power for h in hinges] == [1, 2, 3, 1, 2, 1, 1]
    assert [h.surrogate for h in hinges] == [False] * 6 + [True]


def test_wind_plan_costs_what_the_env_charges_bar_the_tower():
    """With the supervisor off: the planner leaves its blend out by design, so
    the replay is exact only without it (``NO_SUPERVISOR``, owner, 2026-12-07)."""
    from target_gym.energy.wind_turbine.oracle import ceiling_data, wind_model

    planned, replayed, terms = plan_and_replay(
        "wind_turbine",
        wind_model,
        partial(ceiling_data, run_as=as_called),
        [[1.0, -1.0], [0.5, -1.0], [-1.0, 0.2], [0.0, 1.0], [0.3, 0.0]],
        **NO_SUPERVISOR,
    )
    assert terms["lost"] > 0.0 and terms["pitch"] > 0.0
    np.testing.assert_allclose(planned, replayed - terms["tower"], rtol=1e-9)


def test_wind_receding_plan_charges_the_episodes_own_curtailment():
    """The oracle is the problem definition, so its receding model reads the
    de-rate the episode carries (``state.derate_level``, its start and its end),
    not its own params' (owner, 2026-11-23). The shipped oracle plans on the
    registered task's params, which have no de-rate; the episode here is
    de-rated to 0.9 from 1 s (step 4), with no turbulence and no tower term so
    the mean path is the wind. Torque falls at its rate limit, so power drops
    under both ratings and lost production is priced on every step: the plan
    then charges what the env charges, to float64 rounding. Read at the params'
    rating of 1.0, it charges 0.1 of rated power more per step once the de-rate
    starts. The supervisor is off: the planner leaves its blend out by design,
    so the replay is exact only without it (``NO_SUPERVISOR``, owner,
    2026-12-07)."""
    from target_gym.energy.wind_turbine.oracle import wind_model

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    still = dict(turbulence_iref=0.0, tower_share=0.0, **NO_SUPERVISOR)
    run = spec.make_test_params(derate_to=0.9, derate_window=(1.0, 1.0), **still)
    moves = [[0.0, -1.0]] * 10  # torque stays above 0, inside the move rows
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    with enable_x64():
        st = float64(env.reset_env(resets[0], run)[1])
        tm = wind_model(env, float64(spec.make_test_params(**still)))
        d = {"task": tm.data(st), "widths": jnp.zeros(5)}
        x, planned = tm.state_x(st), 0.0
        for t, u in enumerate(moves):
            x, c, y = tm.step(d, x, jnp.asarray(u, jnp.float64), t)[:3]
            planned += float(c + hinge_costs(tm.hinges, jnp.asarray(y)))
        p64, s, replayed = float64(run), st, 0.0
        for t, u in enumerate(moves):
            a = tm.action(s, jnp.asarray(u, jnp.float64))
            _, s, r, _, info = env.step_env(steps[t, 0], s, a, p64)
            assert not bool(info["tripped"])
            replayed -= float(r)
    np.testing.assert_allclose(planned, replayed, rtol=1e-9)


def test_wind_plan_pays_for_power_the_converter_will_not_deliver():
    """The converter holds power at the set point (owner, 2026-11-23), so the
    env charges nothing above it: it is never delivered. The model keeps its
    torque free and pays for power above the set point instead, a surrogate
    priced at ten times the energy price (ours: an exact penalty needs only to
    exceed what shedding power can buy, and at one times it the review's
    ceiling stayed within 0.04 % of the set point), so that a plan stays where
    model and env agree. Three steps of full torque rise from the reset, which
    sits on the set point: the env's power stays on it, the model's passes it,
    and the plan pays 10 x 39 $/MWh, ten times the energy price (owner's pick,
    2026-11-30), for every MWh of the excess."""
    from target_gym.energy.wind_turbine.env import electrical_power
    from target_gym.energy.wind_turbine.oracle import ceiling_data, wind_model

    spec = REGISTRY["wind_turbine"]
    env, p = spec.make_env(), spec.make_test_params()
    moves = [[0.0, 1.0]] * 3
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    keys = steps[:, 0]
    with enable_x64():
        p64 = float64(p)
        st = float64(env.reset_env(resets[0], p)[1])
        tm = wind_model(env, p64)
        d = {"task": float64(ceiling_data(env, p64, st, keys, run_as=as_called)),
             "widths": jnp.zeros(5)}  # fmt: skip
        x, s_env, excess, paid = tm.state_x(st), st, 0.0, 0.0
        for t, u in enumerate(moves):
            u = jnp.asarray(u, jnp.float64)
            x, c, y, power = tm.step(d, x, u, t)[:4]
            with_it = float(hinge_costs(tm.hinges, jnp.asarray(y)))
            without = float(hinge_costs(tm.hinges, jnp.asarray(y), surrogates=False))
            paid += with_it - without
            _, s_env, _, _, _ = env.step_env(keys[t], s_env, tm.action(s_env, u), p64)
            set_point = float(s_env.target_power)
            excess += max(float(power[0]) - set_point, 0.0)
            delivered = float(electrical_power(s_env.omega, s_env.torque, p64))
            assert delivered <= set_point * (1.0 + 1e-9)
    assert excess > 1.0e5  # W: the model's torque did pass the limit
    mwh = excess * float(p.delta_t) / 3600.0 / 1.0e6
    assert paid == pytest.approx(10.0 * 39.0 * mwh, rel=1e-9)


def _wind_plant_run(env, p, state, keys, moves):
    """The float32 plant's own run of ``moves`` as the recorder replays a plan:
    each move from the pitch and torque the plant is at (``wind_model``'s
    action). (Torque, power, set point) after every step."""
    from target_gym.energy.wind_turbine.oracle import wind_model

    act = wind_model(env, p, rest=False).action
    s, out = state, []
    for t, u in enumerate(np.asarray(moves, np.float32)):
        _, s, _, _, _ = env.step_env(keys[t], s, act(s, jnp.asarray(u)), p)
        out.append([float(s.torque), float(s.power), float(s.target_power)])
    return np.array(out).T


def test_wind_trimmed_plan_runs_on_the_plant_without_the_converter_clipping():
    """The env runs a ceiling's plan open loop, each move from the torque the
    plant is at. Where the plant ends a step over the set point the converter
    clips its torque, the moves that follow start from the clipped torque, and
    the rotor is braked less than planned from then on. The solver's model
    reads Cp and Ct smoothed (K2), so a plan resting on the set point there
    ends 0.8 to 11 kW of 5 MW over it on the plant's exact tables (the plans
    measured, 2026-11-24): those 3.8 kW and more over tripped the plant (normal
    seed 102 on every re-solve, near_rated seed 101).

    The owner chose (2026-11-24): the plan's torque is trimmed on the exact
    tables to the set point less 0.001 % of it (``trim_plan``). Off the cap the
    float32 plant follows a float64 plan (measured on that seed over 2400
    steps: no step clipped, speed 1.2e-5 of rated apart).

    Forty steps from the reset, which sits on the set point, inside S1's torque
    limit as a solver's plan is (47.4 kN m, 4.3 kN m over the reset's). The plan
    raises the torque 375 N m a step for ten steps (0.1 of the 3.75 kN m reach,
    S1's 15 kN m/s over 0.25 s) to 3.75 kN m over, holds it, dips 4.5 kN m in
    four steps, comes back and holds, with the pitch moving a little both ways.
    On over half the steps it asks for more than the converter delivers (the
    rotor slows under the load, so the cap's torque rises toward the plan's).

    - Untrimmed, the plant clips: its torque ends over 1 kN m under the plan's.
    - Trimmed, the pitch moves are the plan's, and the plant ends every step on
      the torque the trimmed plan says, within 0.5 N m (float32 against
      float64: 43 kN m at 6e-8 a step, forty steps): the converter clipped
      nothing.
    - Where the plan asked for more than the cap, the plant delivers within
      0.002 % of the set point: the trim takes off no more than it has to."""
    from target_gym.energy.wind_turbine.oracle import (
        ceiling_data,
        trim_plan,
        wind_model,
    )

    spec = REGISTRY["wind_turbine"]
    env, p = spec.make_env(), spec.make_test_params()
    moves = np.array(
        [[0.05, 0.1]] * 10
        + [[-0.05, 0.0]] * 10
        + [[0.0, -0.3]] * 4
        + [[0.0, 0.3]] * 4
        + [[0.02, 0.0]] * 12
    )
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    keys = steps[:, 0]
    st = env.reset_env(resets[0], p)[1]
    data = ceiling_data(env, p, st, keys)
    with enable_x64():
        p64 = float64(p)
        x0 = wind_model(env, p64, rest=False).state_x(float64(st))
        trimmed = np.asarray(trim_plan(env, p64, float64(data), x0, jnp.asarray(moves)))
    reach = 15000.0 * 0.25  # N m of torque a step at S1's rate limit
    asked = float(st.torque) + np.cumsum(moves[:, 1]) * reach
    planned = float(st.torque) + np.cumsum(trimmed[:, 1]) * reach

    clipped, _, _ = _wind_plant_run(env, p, st, keys, moves)
    assert np.max(asked - clipped) > 1000.0

    torque, power, set_point = _wind_plant_run(env, p, st, keys, trimmed)
    np.testing.assert_allclose(trimmed[:, 0], moves[:, 0], atol=1e-12)
    np.testing.assert_allclose(torque, planned, atol=0.5)
    more = asked - planned > 1.0
    assert more.sum() > 20
    assert np.all(power[more] >= set_point[more] * (1.0 - 2.0e-5))


def test_wind_trim_leaves_a_plan_under_the_cap_as_it_is():
    """A plan that never asks for more than the set point is not the trim's
    business: from the reset with the torque 20 % under the set point's, forty
    small moves stay under it, and come back unchanged."""
    from target_gym.energy.wind_turbine.oracle import (
        ceiling_data,
        trim_plan,
        wind_model,
    )

    spec = REGISTRY["wind_turbine"]
    env, p = spec.make_env(), spec.make_test_params()
    moves = np.random.default_rng(0).uniform(-1.0, 1.0, (40, 2)) * [1.0, 0.2]
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    keys = steps[:, 0]
    st = env.reset_env(resets[0], p)[1]
    st = st.replace(torque=0.8 * st.torque)
    data = ceiling_data(env, p, st, keys)
    _, power, set_point = _wind_plant_run(env, p, st, keys, moves)
    assert np.all(power < 0.95 * set_point)
    with enable_x64():
        p64 = float64(p)
        x0 = wind_model(env, p64, rest=False).state_x(float64(st))
        trimmed = np.asarray(trim_plan(env, p64, float64(data), x0, jnp.asarray(moves)))
    np.testing.assert_allclose(trimmed, moves, atol=1e-9)


def test_wind_plan_on_its_own_rainflow_rows_costs_what_the_env_charges():
    """The outer loop's contract (Loew and Bottasso 2022, online rainflow): with
    the tower's rows frozen at the plan's own turning points, the planned
    fatigue is the env's rainflow count (ASTM E1049, owner 2026-11-23), so the
    whole score, tower included, is what the env charges. Rainflow pairs up the
    record's turning points; each pair's range is charged at its two ends, about
    their midpoint where both are in the plan, which is exact at the plan the
    rows were counted on (oracle.rainflow_rows).

    Since the converter holds power at the set point (owner, 2026-11-23), the
    model and the env agree only under that limit, so the moves start with the
    torque 20 % under it and move it a fifth as fast as the pitch; the run
    checks that it stays under. The supervisor is off: the planner leaves its
    blend out by design, so the replay is exact only without it
    (``NO_SUPERVISOR``, owner, 2026-12-07)."""
    from target_gym.energy.wind_turbine.env import tower_base_moment
    from target_gym.energy.wind_turbine.oracle import (
        ceiling_data,
        rainflow_rows,
        wind_model,
    )

    moves = np.random.default_rng(0).uniform(-1.0, 1.0, (40, 2)) * [1.0, 0.2]

    def start(s):
        return s.replace(torque=0.8 * s.torque)

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    p = spec.make_test_params(**NO_SUPERVISOR)
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, len(moves))
    with enable_x64():
        p64 = float64(p)
        st = start(float64(env.reset_env(resets[0], p)[1]))
        tm = wind_model(env, p64)
        task = float64(ceiling_data(env, p64, st, steps[:, 0], run_as=as_called))
        d = {"task": task, "widths": jnp.zeros(5)}
        x, moments, above = tm.state_x(st), [], []
        for t, u in enumerate(moves):
            x, _, y = tm.step(d, x, jnp.asarray(u), t)[:3]
            moments.append(float(tower_base_moment(x[3], p64)))
            above.append(float(y[4]))  # W over the set point
    assert max(above) < 0.0  # under the converter's limit throughout
    frozen = rainflow_rows(
        np.asarray(st.moment_stack, float),
        int(st.moment_depth),
        float(st.moment),
        np.asarray(moments),
        float(p.fatigue_exponent),
    )
    assert (frozen[1] > 0).sum() >= 4  # the moves swing the tower

    def data_of(env, p, st, keys):
        return (*ceiling_data(env, p, st, keys, run_as=as_called), frozen)

    planned, replayed, terms = plan_and_replay(
        "wind_turbine", wind_model, data_of, moves.tolist(), start=start,
        **NO_SUPERVISOR,
    )  # fmt: skip
    assert terms["tower"] > 0.0 and terms["lost"] > 0.0
    np.testing.assert_allclose(planned, replayed, rtol=1e-9)


def test_wind_ceiling_plans_on_the_episodes_wind_even_where_a_held_run_trips():
    """From 1 % under the overspeed level the reset's pitch and torque held
    overspeed the rotor, and a trip redraws the turbulence. The wind does not
    depend on the rotor, so the ceiling's must be the one a feathering run from
    the reset's own speed, which does not trip, sees."""
    from target_gym.energy.wind_turbine.env import omega_rated
    from target_gym.energy.wind_turbine.oracle import ceiling_data

    spec = REGISTRY["wind_turbine"]
    env, p = spec.make_env(), spec.make_test_params()
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, 40)
    st = env.reset_env(resets[0], p)[1]
    # At fine pitch in this seed's 19 m/s the rotor runs away.
    fast = st.replace(
        omega=jnp.float32(1.19 * float(omega_rated(p))), pitch=jnp.float32(0.0)
    )
    path = np.asarray(ceiling_data(env, p, fast, steps[:, 0])[-1])

    def run(action):
        def f(s, k):
            _, s1, _, _, info = env.step_env(k, s, action(s), p)
            return s1, (s1.v_wind, info["tripped"])

        return f

    held = env.initial_action(fast, p)
    assert bool(jnp.any(jax.lax.scan(run(lambda s: held), fast, steps[:, 0])[1][1]))
    feather = run(lambda s: jnp.array([1.0, 1.0]))
    wind, tripped = jax.lax.scan(feather, st, steps[:, 0])[1]
    assert not bool(jnp.any(tripped))
    np.testing.assert_array_equal(path[:, 0], np.asarray(wind))


class Schedule:
    """Plays a fixed raw action per step."""

    name = "schedule"

    def __init__(self, actions):
        self.actions = np.asarray(actions, np.float32)

    def reset(self, key, obs, task):
        return 0

    def act(self, carry, obs, t):
        return self.actions[t][None], carry


def test_battery_ceiling_is_the_scored_cost_of_its_plan_and_beats_a_fine_grid():
    from target_gym.energy.battery import oracle as O

    # A 40 s block of 10 s periods, gate closure 10 s ahead: two periods to
    # declare, both in a price spike.
    spec = REGISTRY["battery"]
    env = spec.make_env()
    p = spec.make_test_params(
        max_steps_in_episode=40, period_seconds=10.0, gate_closure_seconds=10.0,
        price_event_range=(300.0, 300.0), price_event_first=(2, 2),
    )  # fmt: skip
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, 40)
    st = env.reset_env(resets[0], p)[1]
    res = O.ceiling_search(env, p, st, steps[:, 0])
    assert res["periods"] == [2, 3] and res["converged"]
    B, periods = jnp.asarray(res["baselines_raw"]), jnp.asarray(res["periods"])
    actions = [float(O.raw_action(B, periods, t, p)[0]) for t in range(40)]
    rollout = run_policy(
        Schedule(actions), env, p, task_info("battery", env, p, 1), seeds=[100]
    )
    (episode,) = episodes_of(rollout)
    np.testing.assert_allclose(episode.cost.sum(), res["cost"], rtol=1e-5)
    axis = np.linspace(-1.0, 1.0, 41)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    f = O.evaluator(env, p, st, steps[:, 0], periods, batch=len(grid))
    assert res["cost"] <= f(grid)[0].min() + 1e-6


def test_boiler_receding_oracle_holds_the_steam_under_water_at_or_above_zero():
    """The env holds the steam under the water surface at 0 (``compute_next
    _state``), so a plan that drives it below 0 mispredicts the level; the
    ceiling holds it as a limit, and the registry's receding slot must too."""
    from target_gym.boiler_drum.oracle import boiler_model, make_boiler_drum_mpc
    from target_gym.experts.mpc import plan_params

    spec = REGISTRY["boiler_drum"]
    env = spec.make_env()
    p = plan_params(spec, spec.make_test_params())
    receding = make_boiler_drum_mpc(env, p).model
    with enable_x64():
        ceiling = boiler_model(env, float64(p), ceiling=True)
    floors = [(q.lo, q.hi, q.price) for q in receding.limits]
    assert floors == [(q.lo, q.hi, q.price) for q in ceiling.limits]


@pytest.mark.parametrize("task", ["wind_turbine", "hvac"])
def test_ceiling_weather_is_the_float32_episodes_under_x64(task):
    """The ceiling plans on the episode's weather, which the scored run draws
    in float32. ``jax.random.normal`` draws other values under x64, so the
    path must not depend on whether the caller has x64 on."""
    import importlib

    module = (
        "target_gym.energy.wind_turbine.oracle"
        if task == "wind_turbine"
        else ("target_gym.hvac.oracle")
    )
    ceiling_data = importlib.import_module(module).ceiling_data
    spec = REGISTRY[task]
    env, p = spec.make_env(), spec.make_test_params()
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, 30)
    st = env.reset_env(resets[0], p)[1]
    scored = np.asarray(ceiling_data(env, p, st, steps[:, 0])[-1])
    with enable_x64():
        planned = np.asarray(
            ceiling_data(env, float64(p), float64(st), steps[:, 0])[-1]
        )
    assert np.any(scored != scored[0])  # the weather moves on this seed
    np.testing.assert_allclose(planned, scored, rtol=1e-5, atol=1e-6)


def test_boiler_oracle_backs_the_trip_levels_off_by_the_level_reading():
    """K11 backs a limit off by the planner's smoothing error, by the noise it
    cannot foresee, and by the plant's precision. The boiler's planner smooths
    nothing (no width sites) and its plant draws nothing after the reset, but
    a plan riding a trip level exactly is tripped by the float32 plant, which
    ends about 1e-6 m off the float64 plan; the inclusive trip timer then runs.
    Like the ceiling, the receding slot plans one sigma of the level's reading
    inside both trip levels, and nothing off the floor of the steam under the
    water, which the env clips."""
    from target_gym import records

    env = REGISTRY["boiler_drum"].make_env()
    (sigma,) = [r.sigma for r in env.readings if r.field == "level"]
    row = records.load_row("oracle_widths", "boiler_drum")
    assert row["sites"] == {}
    assert row["limit_backoffs"] == pytest.approx([sigma, 0.0])


# --- Wind: the overspeed level backed off over the pitch's window (K11h, protocol
# Amendment 6, owner 2026-11-23) ------------------------------------------------
# The receding plan forecasts the turbulence decaying, so K11h backs the overspeed
# level off by 2 s_j |d omega_j / d v| over j = 1 to the window: the run-up of a
# wind deviation the plan does not see, held from the solve with the move held,
# s_j = sigma sqrt(1 - a^2j) its spread over j steps (IEC 61400-1 [S13]: sigma =
# Iref (0.75 V + 5.6); a = exp(-dt / T), T = Kaimal L_u / V). The window is the
# time the pitch rate limit needs to take back a 2-sigma gust, over the registered
# mean winds, 13 to 25 m/s, where the pitch regulates: 6 steps (1.5 s).

WIND_GRID = np.arange(13.0, 25.01, 1.0)


def _wind_reset(spec, p, v):
    """The float64 operating point the reset establishes at mean wind ``v``,
    with no turbulence: rated speed, its pitch and torque."""
    env = spec.make_env()
    still = p.replace(v_mean_range=(float(v), float(v)), turbulence_iref=0.0)
    return env, float64(still), float64(env.reset_env(jax.random.PRNGKey(0), still)[1])


def test_wind_pitch_window_is_the_rate_limits_time_to_take_back_a_2_sigma_gust():
    """dbeta = 2 sigma (dtau/dv) / |dtau/dbeta| at each operating point; the
    window is the largest dbeta / pitch_rate_max over 13 to 25 m/s, in whole
    0.25 s steps: about 1.28 s at 13 m/s, so 6 steps."""
    from target_gym.energy.wind_turbine.env import aerodynamic_torque
    from target_gym.energy.wind_turbine.oracle import HOLD_WINDOW

    spec = REGISTRY["wind_turbine"]
    p = spec.make_test_params()
    seconds = []
    with enable_x64():
        for v in WIND_GRID:
            _, p64, st = _wind_reset(spec, p, v)

            def tau(wind, pitch, st=st, p64=p64):
                return aerodynamic_torque(st.omega, wind, pitch, p64)[0]

            dv = float(jax.grad(tau, 0)(float(v), st.pitch))
            dbeta = float(jax.grad(tau, 1)(float(v), st.pitch))
            sigma = float(p.turbulence_iref) * (0.75 * v + 5.6)
            seconds.append(2.0 * sigma * dv / abs(dbeta) / float(p.pitch_rate_max))
    assert max(seconds) == pytest.approx(1.28, abs=0.01)
    assert HOLD_WINDOW == int(np.ceil(max(seconds) / float(p.delta_t))) == 6


def _hold_backoff(spec, p, grid, window):
    """K11h's term from the float64 env, by backward differences on the mean
    wind: the worst over the grid and j <= window of 2 s_j |d omega_j / d v|.
    The converter holds power at the set point the reset sits on: a fall in the
    wind leaves its clip idle, where the plan's model and the plant share their
    dynamics, and a rise meets it within 1e-3 m/s at 25 m/s, so a central
    difference would straddle the kink."""
    worst, h = 0.0, 1e-3
    with enable_x64():
        for v in grid:
            env, p64, st = _wind_reset(spec, p, v)
            held = env.initial_action(st, p64)

            def omegas(dv, st=st, p64=p64, held=held, env=env):
                s, out = st.replace(v_mean=st.v_mean + dv), []
                for t in range(window):
                    s = env.step_env(jax.random.PRNGKey(t), s, held, p64)[1]
                    out.append(float(s.omega))
                return np.array(out)

            gain = np.abs(omegas(0.0) - omegas(-h)) / h
            sigma = float(p.turbulence_iref) * (0.75 * v + 5.6)
            T = float(p.kaimal_factor) * float(p.turbulence_lambda1) / v
            a = np.exp(-float(p.delta_t) / T)
            s_j = sigma * np.sqrt(1.0 - a ** (2 * np.arange(1, window + 1)))
            worst = max(worst, float(np.max(2.0 * s_j * gain)))
    return worst


def _speed_bound(model, st):
    """The rotor speed under which ``model``'s one limit holds a plan, read from
    the row's output on a step from ``st``. With the supervisor off the row is
    the speed less a constant, so the bound is the speed less the row's value,
    plus the row's ``hi``."""
    (limit,) = model.limits
    d = {"task": model.data(st), "widths": jnp.zeros(5)}
    x1, _, y = model.step(d, model.state_x(st), jnp.zeros(2), 0)[:3]
    return float(x1[0] - y[len(model.hinges)] + limit.hi)


@pytest.mark.parametrize("scenario", [{}, {"turbulence_iref": 0.16}])
def test_wind_oracle_backs_the_overspeed_level_off_by_a_held_gust_over_the_window(
    scenario,
):
    """The planned overspeed bound (the limit less the solver's back-off) is the
    overspeed level less K11's smoothing gap and K11h's term, from the params the
    oracle is built on: the registered task, and gusty_class_a's Iref of 0.16,
    which backs it off further. Backward differences of 1e-3 m/s, on the side
    where the converter's clip is idle, against the exact derivative: 1e-3
    relative. The bound is read with the supervisor off, where the limit's row
    is the speed past the overspeed level less the hold, alone
    (``NO_SUPERVISOR``, owner, 2026-12-07)."""
    from target_gym.api import make_oracle
    from target_gym.energy.wind_turbine.env import omega_rated
    from target_gym.oracles.controller import widths_row

    spec = REGISTRY["wind_turbine"]
    p = spec.make_test_params(**scenario, **NO_SUPERVISOR)
    oracle = make_oracle("wind_turbine", p)  # the planner's copy has no turbulence
    row = widths_row("wind_turbine")
    with enable_x64():
        st = float64(spec.make_env().reset_env(jax.random.PRNGKey(0), p)[1])
        planned = _speed_bound(oracle.model, st) - row["limit_backoffs"][0]
    level = float(p.overspeed_factor) * float(omega_rated(float64(p)))
    term = _hold_backoff(spec, p, WIND_GRID, 6)
    assert level - planned == pytest.approx(row["limit_gaps"][0] + term, rel=1e-3)
    assert term > 0.09


def test_wind_ceiling_keeps_the_overspeed_level_itself():
    """K11h is the receding plan's: the ceiling knows the wind ahead, so its
    model's limit is the overspeed level (it backs off by its own
    ``ceiling_backoffs``). Read with the supervisor off, where the limit's row is
    the speed past the overspeed level alone (``NO_SUPERVISOR``, owner,
    2026-12-07)."""
    from target_gym.energy.wind_turbine.env import omega_rated
    from target_gym.energy.wind_turbine.oracle import wind_model

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    p = spec.make_test_params(**NO_SUPERVISOR)
    with enable_x64():
        p64 = float64(p)
        st = float64(env.reset_env(jax.random.PRNGKey(0), p)[1])
        bound = _speed_bound(wind_model(env, p64, rest=False), st)
    level = float(p64.overspeed_factor) * float(omega_rated(p64))
    # float32 params read in float64 (rated speed's 1e-7), far under K11h's 0.1.
    assert bound == pytest.approx(level, rel=1e-6)


#: The level a wind plan holds the overspeed supervisor's margin term under:
#: 1e-3 (``SUPERVISOR_LEVEL``, owner, 2026-12-07). Written out here, not read
#: from the oracle, so that a change of the constant shows.
PLANNED_LEVEL = 1.0e-3


def test_wind_limit_row_is_zero_where_the_supervisor_margin_reaches_the_level():
    """The limit's row holds the supervisor's margin h (``env.supervisor_margin``)
    under the h at which its level sigmoid(h / eps) is 1e-3, eps
    ``supervisor_width`` times rated (oracle.py, the limit;
    ``env.supervisor_level``). In a still 25 m/s wind at the reset's pitch and
    0.9 of its torque, the start speed between rated and the trip speed where the
    row's output on a step crosses zero is found. The plant's step from there,
    with the supervisor off (``NO_SUPERVISOR``) and the power under the set
    point, where the converter is idle (oracle.py, the converter's power limit),
    so that the model is the plant's, reaches a speed and acceleration whose
    margin's level is 1e-3. A level of 0.5 moves the zero to where the level is
    0.5; without the supervisor's part the row has no zero under the trip speed.
    The model is the plant's to float64 rounding there, and the root is found to
    1e-12 rad/s, a level error of about 2e-13: 1e-6 relative is loose."""
    from scipy.optimize import brentq

    from target_gym.energy.wind_turbine.env import (
        omega_rated,
        rotor_acceleration,
        supervisor_margin,
    )
    from target_gym.energy.wind_turbine.oracle import wind_model
    from target_gym.experts.mpc import plan_params

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    quiet = plan_params(spec, spec.make_test_params())  # no action noise
    with enable_x64():
        _, p64, st = _wind_reset(spec, quiet, 25.0)
        st = st.replace(torque=0.9 * st.torque)
        model = wind_model(env, p64)
        d, u = {"task": model.data(st), "widths": jnp.zeros(5)}, jnp.zeros(2)

        def row(omega):
            s = st.replace(omega=jnp.float64(omega))
            return float(model.step(d, model.state_x(s), u, 0)[2][len(model.hinges)])

        rated = float(omega_rated(p64))
        start = st.replace(
            omega=jnp.float64(
                brentq(row, rated, float(p64.overspeed_factor) * rated, xtol=1e-12)
            )
        )
        plant, key = p64.replace(**NO_SUPERVISOR), jax.random.PRNGKey(0)
        s1 = env.step_env(key, start, model.action(start, u), plant)[1]
        megawatts, rating = (float(v) for v in env.get_obs(s1, plant)[3:5])
        h = supervisor_margin(s1.omega, rotor_acceleration(s1, plant), plant)
        level = float(jax.nn.sigmoid(h / (float(p64.supervisor_width) * rated)))
    assert megawatts < rating
    assert level == pytest.approx(PLANNED_LEVEL, rel=1e-6)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="issue 377: the supervisor row leaves out the gust look-ahead "
    "(env.run_on), which takes the level to 0.015 here; a strict xfail until "
    "the oracle is fixed (owner, 2026-12-08)",
)
def test_wind_plan_keeps_the_supervisor_under_the_level_its_model_assumes():
    """The planner leaves the overspeed supervisor's blend out (oracle.py, the
    limit): its model is the plant's while the supervisor's level s
    (``env.supervisor_level``) stays under ``SUPERVISOR_LEVEL``, 1e-3, on every
    visited state. The receding oracle, through its public step, runs on the
    shipped plant, supervisor on (owner, 2026-12-07), in the scored
    extreme_gust scenario at 25 m/s: the extreme operating gust from 1 s, past
    its peak. s stays under 1e-3 on every step, and nothing trips.

    It does not yet: the row holds the margin term alone, and the look-ahead
    takes s to 0.015 here (issue 377). Once the oracle holds s, raising the
    level to 0.5 or dropping the row's supervisor part turns this red: they
    took s to 0.38 and 0.74 at Iref 0.16 (2026-12-08)."""
    from target_gym.api import make_oracle
    from target_gym.energy.wind_turbine.env import supervisor_level

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    run = spec.make_test_params(
        gust=1.0, gust_window=(1.0, 1.0), v_mean_range=(25.0, 25.0),
        max_steps_in_episode=60,
    )  # fmt: skip
    oracle = make_oracle("wind_turbine", run)
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, 48)  # 12 s of keys
    levels, trips = [], 0
    with enable_x64():
        p64 = float64(run)
        s = float64(env.reset_env(resets[0], run)[1])
        for t in range(32):  # the gust's peak is near step 26
            a = oracle.step(env.get_obs(s, p64), s)
            _, s, _, _, info = env.step_env(steps[t, 0], s, jnp.asarray(a), p64)
            trips += int(bool(info["tripped"]))
            levels.append(float(supervisor_level(s, p64)))
    assert trips == 0
    assert max(levels) < PLANNED_LEVEL


def test_wind_receding_plan_sees_the_extreme_gust_the_env_applies():
    """The extreme operating gust is in the problem: its start is in the data and
    its size is the env's (``state.gust_size``, or in a window the size the
    scenario's turbulence gives at the mean wind, env.py ``gust``). The
    planner's copy of the params has no turbulence (``plan_params``), which gave
    the plan a gust of size 0. Gust from 1 s; each step, the plan's departure
    from its mean path (the hub's turbulence decaying through the rotor's
    filter) is the env's gust departure, the rotor's wind less the mean and the
    turbulence the rotor sees, to float64 rounding."""
    from target_gym.api import make_oracle
    from target_gym.energy.wind_turbine.env import rotor_blend
    from target_gym.energy.wind_turbine.oracle import (
        filter_lags,
        rotor_ahead,
        wind_step,
    )

    spec = REGISTRY["wind_turbine"]
    env = spec.make_env()
    run = spec.make_test_params(gust=1.0, gust_window=(1.0, 1.0))
    oracle = make_oracle("wind_turbine", run)
    m = oracle.model
    resets, steps = episode_keys(jax.random.PRNGKey(100), 1, 40)
    with enable_x64():
        p64 = float64(run)
        st = float64(env.reset_env(resets[0], run)[1])
        task, x, s = m.data(st), m.state_x(st), st
        lags = filter_lags(st)
        planned, applied = [], []
        for t in range(40):
            v_plan = wind_step(
                env, oracle.params, x[:6], jnp.zeros(2), t, task, jnp.zeros(5)
            )[1]
            mean_path = rotor_ahead(st.v_turb, lags, t + 1, st.v_mean, p64)
            planned.append(float(v_plan - st.v_mean - mean_path))
            s = env.step_env(steps[t, 0], s, env.initial_action(s, p64), p64)[1]
            seen = rotor_blend(s.v_lag_fast, s.v_lag_slow, s.v_turb, s.v_mean, p64)
            applied.append(float(s.v_wind - s.v_mean - seen))
    assert max(abs(a) for a in applied) > 1.0  # the gust is on, metres a second
    np.testing.assert_allclose(planned, applied, atol=1e-9)


def test_the_ceiling_script_plans_hvac_on_its_scored_window():
    """The recorded ceiling builds the plan's model itself, so it windows it on
    the task's scored steps as the registry's oracle does: days 4 to 10."""
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    record_ceilings = importlib.import_module("record_ceilings")
    assert record_ceilings.model_kwargs("hvac") == {"window": (3 * 96, 10 * 96)}
    assert record_ceilings.model_kwargs("wind_turbine") == {"rest": False}
