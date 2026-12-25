"""The oracles on the shared solver (``oracles.controller``): the five process
tasks of C1, pH neutralisation (rebuilt for its job score), and the six industrial
and energy tasks of C2.

Contract, from docs/proposals/oracle-smoothing-protocol.md (sections 2, 3)
and the owner decisions in oracle-audit.md:

- exactness: on a plan that meets the constraints, the planner's model with
  its exact rewrites (T1 to T3) and the env agree, so K8's replay of the
  planned moves on ``step_env`` matches the plan to float64 rounding;
- K5: a smoothed site's width keeps its one-step effect on the tracked
  output within half that output's resolution at the expert's states;
- T3: every planned state keeps inside a hard limit the objective pushes
  against, when the trip cost exceeds what a violation could gain;
- a failed solve applies the previous plan's next move;
- no oracle reads expert code (its imports, followed);
- T1r (Amendment 1): a command past an actuator's travel over the step moves
  it as a command at that travel does, so bounding moves there is exact;
- G10 (solver spec): the tie-break's worst case over an episode, every move
  of every solve at full size, is what half a resolution costs in one step,
  in floors (Amendment 4): 0.25 where the reward is in floors of p = 2;
- K3: the kiln's soft max never overstates the max, and is within w ln n of it.
"""

import ast
import functools
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import records
from target_gym.benchmark import episode_keys
from target_gym.cement_kiln.oracle import soft_max
from target_gym.compressor_surge.env import live_target
from target_gym.energy.wind_turbine.env import omega_rated, power_limit_torque
from target_gym.experts.mpc import plan_params
from target_gym.oracles.controller import enable_x64, float64
from target_gym.registry import REGISTRY
from target_gym.runners.runners import pid_policy

# cstr left this group with its planner (version 8, owner, 2026-11-24).
FOUR = ("first_order", "four_tank", "unstable_cstr", "compressor_surge")
PH = ("ph_neutralization",)
DIST = ("distillation",)
#: Exactness is the rewrites', so what a planner leaves out of its plan by
#: design is held still here: a disturbance it holds over the plan (the
#: autoclave's feed wander; the compressor consumers' noise, whose mean path it
#: plans on; the pH
#: influent's upsets and swings, held at the solve's strength and flow), and
#: a score term it does not price (the turbine tower's fatigue, which reads
#: the history's turning points; the compressor's header zone, an indicator
#: the plan prices as a smooth hinge). The turbine's overspeed supervisor is off
#: too: the planner leaves its blend out by design, keeping its level under
#: ``SUPERVISOR_LEVEL`` (wind oracle.py), and the level, a sigmoid, moves the
#: plant 1.8e-9 off the plan even at the reset. That the plan keeps it under
#: that level on the shipped plant is checked in test_thermal_energy_oracles.py
#: (owner, 2026-12-07).
QUIET = {
    "unstable_cstr": {"feed_T_wander": 0.0},
    "wind_turbine": {"tower_share": 0.0, "supervisor": 0.0},
    "compressor_surge": {"demand_sigma": 0.0, "zone_price": 0.0},
    "ph_neutralization": {"window_upsets": 0.0},
    "distillation": {"feed_step": 0.0, "zF_step": 0.0},
}
#: An event already in force at the solve, as the state carries it (certainty
#: equivalence): four_tank's extra outlet in tank 4, opened before the reset.
#: Fields set on the reset before the replay, per task. hvac's oracle plans on
#: its scored window, steps 288 to 960, so ten stages from the reset's step 0
#: would cost both sides nothing: they start inside it (owner, 2026-11-26).
START = {"hvac": {"time": 300}}
# The turbine's reset delivers its rating, on the converter's limit, which the
# planner leaves to a price on power over the set point (a surrogate, the
# oracle's docstring), so a plan from there that raises the torque does not
# meet the constraints: at the reset the replay is 7.4e-4 apart, the env's
# torque on the limit 4 of the 10 steps. 5 % under it the ten stages stay 3.6 %
# under, and 3 % under they replay to 1.5e-16 (2026-11-29).
_WIND = REGISTRY["wind_turbine"].make_test_params()
_WIND_UNDER = float(
    power_limit_torque(omega_rated(_WIND), 0.95 * _WIND.rating * _WIND.P_rated, _WIND)
)
START["wind_turbine"] = {"torque": _WIND_UNDER, "torque_cmd": _WIND_UNDER}

IN_FORCE = {
    "four_tank": ({}, {"leak_start": -5, "leak_tank": 1}),
    # Both feed steps of [D1, Fig. 18] on since before the reset, rate down 20 %
    # and composition down 0.1, neither returning: the signs under which the
    # held moves keep both products in their zones over the ten stages (rate up
    # takes the bottoms off spec in 6 steps), so the replay charges no off-spec.
    "distillation": (
        {},
        {
            "feed_step_at": -1, "feed_size": 0.2, "feed_sign": -1.0,
            "zF_step_at": -1, "zF_size": 0.1, "zF_sign": -1.0,
        },
    ),
}  # fmt: skip
C2 = (
    "hvac",
    "boiler_drum",
    "wind_turbine",
    "cement_kiln",
)  # fmt: skip  (battery holds a stand-in, labelled non-compliant, for 0.8.0)
#: The reactor's oracle is its own whole-day planner on the shared solver's
#: ``Shooting`` (reactor/oracle.py, 2026-11-16), not a ``TaskModel`` under the
#: shared ``Oracle``, so the model checks below do not apply to it; its own tests
#: are in tests/reactor/test_reactor_oracle.py. It still reads no expert code.
OWN_PLANNER = ("reactor",)
# ``plane`` and ``plane_energy`` score bands since Amendment 2, and their
# oracle waits on a rebuild (plane/PHYSICS.md); plane_sine still flies the 2D
# plant on the old cost.
AIRCRAFT = ("plane_sine",)
ON_SOLVER = FOUR + PH + DIST + C2 + AIRCRAFT
SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "target_gym"


def _oracle(name, **overrides):
    """The env, the planner's params and the registered oracle on them."""
    spec = REGISTRY[name]
    params = plan_params(spec, spec.make_test_params(**overrides))
    return spec.make_env(), params, spec.make_mpc(spec.make_env(), params)


def _inside_hvacs_window(env, params, st):
    """hvac's registered planner (``hvac_model`` on the scored window) for a plan
    from ``st``. A plan from inside the window needs the store's value at the
    window's start (owner, 2026-11-27, H2), which the receding oracle reads as the
    run passes it (``start_store``); one built at ``st`` is given ``st``'s own
    value. The replay compares the reward's cost alone, and that value enters only
    the shortfall, a surrogate, so any finite value replays alike."""
    from target_gym.hvac.oracle import hvac_model, scored_window
    from target_gym.oracles.controller import Oracle

    value = float(env.stored_value(st, float64(params)))
    window = scored_window()
    return Oracle(
        env,
        params,
        "hvac",
        lambda e, p: hvac_model(e, p, window=window, start_store=lambda: value),
    )


@pytest.mark.medium
def test_the_kiln_solves_seed_zeros_reset():
    """Seed 0's first solve never succeeded on the explicit step, whose hot
    cells gave the plan a Hessian of 1e18 (oracle-solver.md, section 17, and
    the amendment that closes it). With calcination stepped stably it is a
    plain solve: converged, inside the cap, with no retry."""
    env, params, oracle = _oracle("cement_kiln")
    key = episode_keys(jax.random.PRNGKey(0), 1, 700)[0][0]
    obs, state = env.reset_env(key, params)
    oracle.step(obs, state)
    report = oracle.solver_report()
    assert report["solver_failures"] == 0
    assert report["solver_capped"] == 0
    assert report["solver_retries"] == 0


@pytest.mark.medium
def test_the_four_tank_rig_solves_its_reset_though_it_has_no_trip():
    """The rig has no trip, so its trip costs nothing (failure_cost 0), yet an
    empty or overflowing tank still bounds every level. At rest at the P+
    operating point the first solve is a plain one: converged, inside the
    cap, with no retry."""
    env, params, oracle = _oracle("four_tank")
    assert float(params.failure_cost) == 0.0
    key = episode_keys(jax.random.PRNGKey(0), 1, 3300)[0][0]
    obs, state = env.reset_env(key, params)
    oracle.step(obs, state)
    report = oracle.solver_report()
    assert report["solver_failures"] == 0
    assert report["solver_capped"] == 0
    assert report["solver_retries"] == 0


@pytest.mark.medium
def test_the_column_solves_its_reset_to_the_solvers_tolerance():
    """The column's first solve from training seed 100's reset, a cold start
    through K7's rungs: converged, inside the cap, with no retry or failure,
    and its plan replays on the env (K8) within float64 rounding. The window's
    feed steps are held off: the plan holds the feed of the solve (certainty
    equivalence), and a step later in its horizon is the plant's, not a
    rewrite's, gap."""
    env, params, oracle = _oracle("distillation", **QUIET["distillation"])
    key = episode_keys(jax.random.PRNGKey(100), 1, 400)[0][0]
    obs, state = env.reset_env(key, params)
    oracle.step(obs, state)
    report = oracle.solver_report()
    assert report["solver_failures"] == 0
    assert report["solver_capped"] == 0
    assert report["solver_retries"] == 0
    assert report["solver_max_error"] <= 1e-8
    # The distillate's range is the plant's (its clip, env.py's ``flows``): a
    # plan past it draws a negative bottoms that the model would count as
    # light key recovered. Every planned move keeps D inside it, so K8's
    # replay meets no crossed guard and matches the plan. The flows are read
    # in float64, the plan's and the replay's precision: in float32 (JAX's
    # default outside x64) L and V near 3 round by 2.4e-7, past the solver's
    # 2e-8 back-off, so a plan on D's bound would read as crossing it.
    q = oracle.params
    with enable_x64():
        moves = np.asarray(oracle.shooting.moves(oracle._plan), dtype=np.float64)
    L_min, L_max, V_min, V_max = (
        float(v) for v in (q.L_min, q.L_max, q.V_min, q.V_max)
    )
    L = L_min + 0.5 * (moves[:, 0] + 1.0) * (L_max - L_min)
    V = V_min + 0.5 * (moves[:, 1] + 1.0) * (V_max - V_min)
    assert np.all((V - L >= float(q.D_min)) & (V - L <= float(q.D_max)))
    assert report["solver_guard_flags"] == 0
    assert report["solver_max_replay_gap"] <= 1e-6


@pytest.mark.medium
@pytest.mark.parametrize(
    "name, in_force",
    [(n, False) for n in ON_SOLVER] + [(n, True) for n in IN_FORCE],
)
def test_the_exact_rewrites_replay_on_the_env(name, in_force):
    """Ten stages from training seed 100's reset, under the moves that hold
    the actuators (raw 0 where the reset holds none in the box) plus a
    0.05 sine. The two runs differ only in the order of a few float64
    operations a step (2.2e-16 each), so the relative reward gap and the
    output gap, in resolutions, sit many decades under 1e-10 and 1e-6 unless
    a rewrite is not exact. The compressor's sites run exact (width 0). With
    an event in force at the solve, the plan and the env both hold it. A task
    in ``START`` starts where its plan charges something."""
    overrides, fields = IN_FORCE[name] if in_force else ({}, {})
    fields = {**START.get(name, {}), **fields}
    env, params, oracle = _oracle(name, **QUIET.get(name, {}), **overrides)
    with enable_x64():
        _, state = env.reset_env(jax.random.PRNGKey(100), params)
        state = state.replace(
            **{k: jnp.asarray(v, getattr(state, k).dtype) for k, v in fields.items()}
        )
        st = float64(state)
        if name == "hvac":  # START puts it inside its scored window
            oracle = _inside_hvacs_window(env, params, st)
        m = oracle.model
        hold = jnp.where(jnp.abs(m.hold(st)) < 1.0, m.hold(st), 0.0)
        wave = 0.05 * jnp.sin(0.7 * jnp.arange(oracle.P))[:, None]
        moves = jnp.clip(hold + wave, -1.0, 1.0)
        d = {"task": m.data(st), "end": 10 * oracle.tc}
        d["widths"] = jnp.zeros_like(jnp.asarray(oracle.widths))
        cert = oracle._certify(d, st, m.state_x(st), moves, 10)
    assert not bool(cert["replay_trip"]), "the plan must meet the constraints"
    assert float(cert["replay_gap"]) <= 1e-10
    assert float(cert["output_gap"]) <= 1e-6


@pytest.mark.medium
def test_the_kilns_plan_charges_the_off_spec_clinker_the_env_charges():
    """v1's score charges the clinker made on each step the discharge's free
    lime ends over the day's limit, at ``off_spec_value`` a tonne
    (cement_kiln/env.py, ``compute_reward_terms``), and a window can start over
    it. So the plan's cost charges it as the env does: from seed 100's reset
    with the limit two assay resolutions under the discharge's lime, ten stages
    holding the actuators stay over it, and K8's replay matches the plan to
    float64 rounding."""
    env, params, oracle = _oracle("cement_kiln")
    with enable_x64():
        _, state = env.reset_env(jax.random.PRNGKey(100), params)
        limit = state.lime[-1] - 2.0 * params.precision_floor
        state = state.replace(target_lime=limit.astype(state.target_lime.dtype))
        st = float64(state)
        m = oracle.model
        hold = jnp.where(jnp.abs(m.hold(st)) < 1.0, m.hold(st), 0.0)
        moves = jnp.broadcast_to(hold, (oracle.P, 2))
        d = {"task": m.data(st), "end": 10 * oracle.tc}
        d["widths"] = jnp.zeros_like(jnp.asarray(oracle.widths))
        cert = oracle._certify(d, st, m.state_x(st), moves, 10)
    assert float(st.lime[-1]) > float(st.target_lime)
    assert not bool(cert["replay_trip"])
    assert float(cert["replay_gap"]) <= 1e-10


@pytest.mark.medium
@pytest.mark.parametrize("start", [283, 300, 955])
def test_hvacs_replay_charges_what_the_evaluation_charges(start):
    """Owner, 2026-11-25 (the hvac review's P1, as amended): hvac's oracle plans
    on its scored window, steps 288 to 960, and charges the heat each step draws
    from the store, while the reward carries no stored heat and the evaluation
    charges the store's loss once at the window's edges. The replay (K8) must
    charge each env step what the evaluation does: its cost and the store's
    value it drew down inside the window, nothing outside. Ten stages from 283
    straddle the window's start, from 300 lie inside it, from 955 straddle its
    end; the plan and the replay then differ only by float64 rounding."""
    spec = REGISTRY["hvac"]
    env, params = spec.make_env(), plan_params(spec, spec.make_test_params())
    with enable_x64():
        _, state = env.reset_env(jax.random.PRNGKey(100), params)
        st = float64(state.replace(time=jnp.asarray(start, state.time.dtype)))
        oracle = _inside_hvacs_window(env, params, st)
        m = oracle.model
        hold = jnp.where(jnp.abs(m.hold(st)) < 1.0, m.hold(st), 0.0)
        wave = 0.05 * jnp.sin(0.7 * jnp.arange(oracle.P))[:, None]
        moves = jnp.clip(hold + wave, -1.0, 1.0)
        d = {"task": m.data(st), "end": 10 * oracle.tc}
        d["widths"] = jnp.zeros_like(jnp.asarray(oracle.widths))
        cert = oracle._certify(d, st, m.state_x(st), moves, 10)
    assert float(cert["reward_plan"]) != 0.0, "the stages must reach the window"
    assert float(cert["replay_gap"]) <= 1e-10


def _expert_probes(name, seed=100, every=10):
    """A subset of K5's probes: the expert's states on one training seed."""
    spec = REGISTRY[name]
    env, params, policy = spec.make_env(), spec.make_test_params(), pid_policy(spec)
    T = int(params.max_steps_in_episode)
    k_reset, k_steps = episode_keys(jax.random.PRNGKey(seed), 1, T)
    obs, state = env.reset_env(k_reset[0], params)
    step, out = jax.jit(env.step_env), []
    for t in range(T):
        u = np.clip(np.atleast_1d(np.asarray(policy(np.asarray(obs)), float)), -1, 1)
        if t % every == 0:
            out.append((state, u))
        obs, state, *_ = step(k_steps[t, 0], state, jnp.asarray(u), params)
    return out


@pytest.mark.medium
def test_the_compressor_widths_meet_the_k5_bound():
    """Each site's width is a rung s / 10^k of its scale and meets K5's
    bound at the expert's states on training seed 100, a subset of its
    probes: w ln 2 (CM's softplus gap) times the sum over the step's ten
    evaluations of |d dp / d delta| is at most half the transmitter's
    resolution (GUM), in kPa. The slopes are forward-mode derivatives of the
    exact step, independent of the width tool's code."""
    from target_gym.compressor_surge.oracle import compressor_step

    env, _, oracle = _oracle("compressor_surge")
    sites = records.load_row("oracle_widths", "compressor_surge")["sites"]
    p, m = oracle.params, oracle.model
    visited = _expert_probes("compressor_surge")  # the expert runs as shipped
    with enable_x64():
        probes = [(float64(s), jnp.asarray(u, jnp.float64)) for s, u in visited]

        @functools.partial(jax.jit, static_argnums=2)
        def slope(state, u, i):
            def dp(delta):
                deltas = jnp.zeros((2, delta.size)).at[i].set(delta)
                x1 = compressor_step(
                    env, p, m.state_x(state), u, 0, m.data(state), (0.0, 0.0), deltas
                )[0]
                return x1[1] / 1e3  # kPa

            return jnp.sum(jnp.abs(jax.jacfwd(dp)(jnp.zeros(10))))

        for i, site in enumerate(sorted(sites)):
            w, s = sites[site]["width"], sites[site]["scale"]
            assert math.log10(s / w) == pytest.approx(round(math.log10(s / w)))
            worst = max(float(slope(st, u, i)) for st, u in probes)
            assert w * math.log(2.0) * worst <= p.precision_floor / 2, site


@pytest.mark.medium
def test_a_plan_keeps_every_state_inside_a_hard_limit_it_pushes_against():
    """first_order with its trip at x_max = 1.0 and targets above it, ten
    steps. A unit of x past the limit saves at most 2 e / e_floor^2, about
    2 x 0.5 / 3.6e-5 = 2.8e4 a step, 2.8e5 over the horizon, under the trip
    cost of 2e8 a unit: no slack is worth taking. So every planned state is
    at most x_max (plus IPOPT's bound relaxation, 1e-8 relative), and the
    plan rides the limit (within 1e-3)."""
    env, params, oracle = _oracle(
        "first_order", x_max=1.0, target_x_range=(1.4, 1.5), max_steps_in_episode=10
    )
    _, state = env.reset_env(jax.random.PRNGKey(100), params)
    oracle.step(None, state)
    planned = np.asarray(oracle.shooting.states(oracle._plan))[:10, 0]
    assert not oracle.certificates[-1]["failed"]
    assert planned.max() <= 1.0 + 1e-7
    assert planned.max() >= 1.0 - 1e-3


@pytest.mark.medium
def test_a_failed_solve_applies_the_previous_plans_next_move():
    """A solve from a state with no finite value fails; the move applied is
    the one the last plan had planned next, never anything else."""
    env, params, oracle = _oracle("first_order")
    _, state = env.reset_env(jax.random.PRNGKey(100), params)
    oracle.step(None, state)
    planned = np.asarray(oracle.shooting.moves(oracle._plan))[:, 0]
    broken = state.replace(x=jnp.nan, time=state.time + 1)
    applied = oracle.step(None, broken)
    assert oracle.certificates[-1]["failed"]
    assert applied == float(np.clip(planned[1], -1.0, 1.0))


@pytest.mark.medium
def test_a_warm_solve_that_fails_is_solved_again_cold():
    """A warm start can jam where a cold solve succeeds (G11, solver spec), so
    the oracle retries cold before it gives up on the solve. A broken step
    leaves a plan with no finite value, the next warm solve from it fails,
    and the move is then a fresh oracle's at that state. The superseded solve
    counts as a retry, not as a failure."""
    env, params, oracle = _oracle("first_order")
    _, state = env.reset_env(jax.random.PRNGKey(100), params)
    broken = state.replace(x=jnp.nan)
    oracle.step(None, broken)
    good = state.replace(time=state.time + 1)
    applied = oracle.step(None, good)
    fresh = _oracle("first_order")[2].step(None, good)
    assert applied == pytest.approx(fresh, abs=1e-9)
    report = oracle.solver_report()
    assert report["solver_retries"] == 1
    assert report["solver_failures"] == 1  # the broken step's own cold solve


@pytest.mark.medium
def test_a_moves_action_is_what_the_env_and_the_replay_are_sent():
    """A model's ``action`` maps a planned move to what the env gets (a rate to
    its command, ``oracles.rates``). Halved here, so the step sends half the
    planned move, and K8's replay, which runs the env on the same map, parts from
    a plan that assumed the whole of it. first_order's first move is order 1, so
    its replay misses by far more than 1e-6."""
    env, params, oracle = _oracle("first_order")
    oracle.model = oracle.model._replace(action=lambda state, u: 0.5 * u)
    _, state = env.reset_env(jax.random.PRNGKey(100), params)
    applied = oracle.step(None, state)
    planned = np.asarray(oracle.shooting.moves(oracle._plan))[0, 0]
    assert applied == pytest.approx(0.5 * float(np.clip(planned, -1.0, 1.0)))
    assert oracle.certificates[-1]["output_gap"] > 1e-6


def _imports(path: pathlib.Path) -> set[pathlib.Path]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        for name in names:
            rel = (
                pathlib.Path(*name.split(".")[1:])
                if name.startswith("target_gym.")
                else None
            )
            for f in (
                ((SRC / rel).with_suffix(".py"), SRC / rel / "__init__.py")
                if rel
                else ()
            ):
                if f.is_file():
                    found.add(f)
    return found


@pytest.mark.parametrize("name", ON_SOLVER + OWN_PLANNER)
def test_the_oracle_reads_no_expert_code(name):
    """Every module the oracle imports, followed to the end, is outside
    experts/ and no experts*.py, and the spec declares no expert reads."""
    spec = REGISTRY[name]
    todo = [
        SRC
        / pathlib.Path(*type(spec.make_env()).__module__.split(".")[1:-1])
        / "oracle.py"
    ]
    seen: set[pathlib.Path] = set()
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo.extend(_imports(path))
    expert = sorted(str(p.relative_to(SRC)) for p in seen if p.parent.name == "experts" or p.name.startswith("experts"))  # fmt: skip
    assert expert == []
    assert spec.oracle_reads == () and spec.oracle_gains_keys == ()


@pytest.mark.parametrize("actuator, sign", [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)])
def test_a_command_past_the_compressors_reach_moves_it_as_one_at_the_reach(
    actuator, sign
):
    """The drive (0) or the valve (1), up or down, from the reset: over one
    step the env moves it by at most its rate times the step, so a command
    at the opposite end of its range lands on the same next state as one at
    the reach. Float32 env: equal to 1e-6 relative."""
    spec = REGISTRY["compressor_surge"]
    env, p = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, p)
    lo, hi, pos, up, down = (
        (p.N_min, p.N_max, float(state.N_ramp), p.drive_rate, p.drive_rate)
        if actuator == 0
        else (0.0, 1.0, float(state.x), p.valve_open_rate, p.valve_close_rate)
    )
    at = pos + sign * p.delta_t * (up if sign > 0 else down)

    def raw(command):
        hold = [float(state.N_ramp), float(state.x)]
        hold[actuator] = command
        ranges = [(p.N_min, p.N_max), (0.0, 1.0)]
        return jnp.asarray(
            [2.0 * (c - a) / (b - a) - 1.0 for c, (a, b) in zip(hold, ranges)]
        )

    reached = env.step_env(key, state, raw(at), p)[1]
    past = env.step_env(key, state, raw(hi if sign > 0 else lo), p)[1]
    for field in ("N_ramp", "x", "N", "dp", "m_c", "phi_min"):
        np.testing.assert_allclose(
            getattr(past, field), getattr(reached, field), rtol=1e-6, err_msg=field
        )


@pytest.mark.parametrize("stratum", [0, 9])
def test_the_compressors_planned_surge_limit_is_the_references_control_line(stratum):
    """The planner holds the line the reference holds: the vendors' control
    line, 10 % of surge flow at speed right of the map's surge line ([C6];
    ``CONTROL_MARGIN`` of the reference's row), read on the map as the
    reference reads it, never the machine's hidden true line (owner,
    2026-11-28, from the v1 task pages: planned on the true line, the MPC
    tripped 19 of 20 approach episodes). The plan bounds the step's soft
    minimum of Phi, which on a steady step is Phi less T ln(substeps), T the
    plant's ``soft_min_temperature``, so its bound is the line less that: a
    plant resting on the line meets it, as the reference's does. One step from
    the reset under the held move, on a machine from the lowest and one from
    the highest tenth of shifts: the plan's surge margin, its output less the
    limit's bound, is the env's phi_min less 2W (1 + 0.10) - T ln(10) after the
    same step, whatever the shift. Float32 env against the float64 model on a
    margin of order 0.1: 1e-5."""
    from target_gym.reference.rows.compressor_surge import CONTROL_MARGIN

    env, params, oracle = _oracle("compressor_surge", machine_stratum=stratum)
    m, (limit,) = oracle.model, oracle.model.limits
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    hold = m.hold(state)
    after = env.step_env(key, state, hold, params)[1]
    with enable_x64():
        s = float64(state)
        d = {"task": m.data(s), "widths": jnp.asarray(oracle.widths)}
        y = m.step(d, m.state_x(s), jnp.asarray(hold, jnp.float64), 0)[2]
    planned = float(y[0]) - limit.lo
    assert abs(float(state.line_shift)) > 0.03  # a machine well off its map
    line = 2.0 * params.W * (1.0 + CONTROL_MARGIN)
    allowance = params.soft_min_temperature * math.log(10)  # rk4_10 substeps
    assert planned == pytest.approx(float(after.phi_min) - (line - allowance), abs=1e-5)


@pytest.mark.medium
def test_the_compressors_mpc_holds_the_control_line_where_the_true_line_is_cheaper():
    """Behaviour of the same limit (owner, 2026-11-28). The consumers nearly
    shut (opening 0.3), so the recycle is open at the reset and closing it pays,
    on a machine whose true line sits 4 to 5 % left of its map (the lowest
    tenth of shifts): a planner free to run to that line closes the recycle
    toward it. Held to the reference's control line, the plant's Phi stays at
    or right of 2W (1 + 0.10) through 1 s from the reset (10 solves): the
    step's soft minimum of Phi, which is below every substep's, never under
    the line by more than its steady allowance, T ln(10) = 2.3e-3 (0.46 % of
    margin), and float32 rounding, 1e-5. The machine's own line is 4 to 5 %
    left of the map's, so a plan on it would fall about 15 % of margin under
    this; on the true line it crossed this one on the third step. The
    consumers' noise is off, so the plant is the plan's model (K8)."""
    from target_gym.reference.rows.compressor_surge import CONTROL_MARGIN

    quiet = {"demand_sigma": 0.0, "demand_range": (0.3, 0.3), "machine_stratum": 0}
    spec = REGISTRY["compressor_surge"]
    env, run = spec.make_env(), spec.make_test_params(**quiet)
    _, _, oracle = _oracle("compressor_surge", **quiet)
    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, run)
    assert float(state.line_shift) < -0.04
    line = 2.0 * float(run.W) * (1.0 + CONTROL_MARGIN)
    line -= float(run.soft_min_temperature) * math.log(10)  # rk4_10 substeps
    step, phis, valve = jax.jit(env.step_env), [], [float(state.x)]
    for _ in range(10):
        obs, state = step(key, state, oracle.step(obs, state), run)[:2]
        phis.append(float(state.phi_min))
        valve.append(float(state.x))
    assert valve[0] > 0.05  # the recycle was open: closing it would pay
    assert min(phis) >= line - 1e-5, min(phis) / (2.0 * float(run.W)) - 1.0


@pytest.mark.parametrize("ramp_s", [1.0, 15.0])
def test_the_compressors_plan_follows_the_episodes_own_demand_ramp(ramp_s):
    """The oracle is the problem definition, so its model reads the demand
    ramp the episode's schedule carries (``state.demand_ramp``: 1 s on
    fast_approach, 15 s on slow_approach), not its own params' 5 s (owner,
    2026-11-23). The shipped oracle plans on the registered task's params. From
    the start of the second demand block, with the consumers' noise off and the
    move held, its header pressure follows the env's over 80 steps (8 s, inside
    the ramp) to well under the transmitter's 0.0275 kPa; a plan read at 5 s is
    off by over 1 kPa there."""
    spec = REGISTRY["compressor_surge"]
    quiet = QUIET["compressor_surge"]
    env, run = spec.make_env(), spec.make_test_params(demand_ramp_s=ramp_s, **quiet)
    _, _, oracle = _oracle("compressor_surge", **quiet)
    m, key = oracle.model, jax.random.PRNGKey(0)
    _, state = env.reset_env(key, run)
    hold, step = m.hold(state), jax.jit(env.step_env)
    for _ in range(run.demand_block_steps):
        state = step(key, state, hold, run)[1]
    with enable_x64():
        s = float64(state)
        d = {"task": m.data(s), "widths": jnp.asarray(oracle.widths)}
        x, planned = m.state_x(s), []
        for t in range(80):
            x = m.step(d, x, jnp.asarray(hold, jnp.float64), t)[0]
            planned.append(float(x[1]))
    actual = []
    for _ in range(80):
        state = step(key, state, hold, run)[1]
        actual.append(float(state.dp))
    worst = np.max(np.abs(np.subtract(planned, actual))) / 1e3  # kPa
    assert worst < 0.1 * run.precision_floor


def test_the_compressors_planned_zone_cost_has_no_kink_at_the_setpoint():
    """Every reward kink the plan keeps is smoothed (the smoothing protocol's
    K2 and T2): the oracle holds the header at its setpoint, so a corner in
    the planned cost there stalls the solver. From the reset, which sits at
    the setpoint (asserted within half a pascal), the stage cost's slope in
    the header pressure is taken over [-2h, -h] and [h, 2h] with h = 1 Pa;
    any corner at the setpoint lies between them. A smooth cost's slopes
    differ by its curvature over 3h, under 1e-4 per Pa here (the zone's
    softplus at 1.2 band widths: 0.1/kPa x 0.18 / 1 kPa x 3 Pa, about 5e-5);
    the corner of abs inside the hinge differs by about 2 x 0.1 x
    sigmoid(-1.2), 0.046 per Pa."""
    env, params, oracle = _oracle("compressor_surge")
    m = oracle.model
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    with enable_x64():
        s = float64(state)
        d = {"task": m.data(s), "widths": jnp.asarray(oracle.widths)}
        x, hold = m.state_x(s), m.hold(s)

        def cost(dp):
            x1, c, *_ = m.step(d, x.at[1].set(x[1] + dp), hold, 0)
            return float(c), float(x1[1])

        h = 1.0
        after = cost(0.0)[1]
        cm2, cm1, cp1, cp2 = (cost(k * h)[0] for k in (-2, -1, 1, 2))
    setpoint = float(live_target(state, params))
    assert abs(after - setpoint) < 0.5
    assert abs((cp2 - cp1) / h - (cm1 - cm2) / h) < 1e-4


def test_the_compressors_plan_charges_almost_no_zone_inside_the_band():
    """The env charges nothing for the zone while the header is inside its
    band (env.py, ``zone``). The plan's smoothed hinge may overstate that,
    but at the setpoint, a full band width (1.2 kPa) from either edge, the
    charge stays under 1 % of a step outside the zone (zone_price x delta_t
    = 100): under 1. The stage cost from the reset, which sits at the
    setpoint, is compared with the same model's cost when the band is so
    wide that no hinge can charge; the difference is the zone's charge."""

    def stage_cost(**overrides):
        env, params, oracle = _oracle("compressor_surge", **overrides)
        m = oracle.model
        _, state = env.reset_env(jax.random.PRNGKey(0), params)
        with enable_x64():
            s = float64(state)
            d = {"task": m.data(s), "widths": jnp.asarray(oracle.widths)}
            return float(m.step(d, m.state_x(s), m.hold(s), 0)[1]), params

    cost, params = stage_cost()
    no_zone, _ = stage_cost(header_band=1e9)
    assert cost - no_zone < 0.01 * float(params.zone_price * params.delta_t)


def test_the_compressors_plan_backs_its_zone_edge_off_the_band():
    """K11 on the zone (the owner's call of 2026-11-11): the plan holds the
    header inside the band by the back-off b in the widths file, the
    planner's worst one-step error on it. So the plan prices the header at
    band - b as a softplus hinge prices its own corner: at least w log 2
    times the slope (K2's gap), zone_price x delta_t x (w / 1 kPa) x log 2.
    A plan edged at the band itself charges softplus(-b / w) < log 2 there.
    The header is put at band - b below the setpoint by shifting the
    reset's pressure, found by secant to within a pascal (asserted)."""
    from target_gym.compressor_surge.oracle import ZONE_WIDTH

    b = records.load_row("oracle_widths", "compressor_surge")["zone"]["backoff_kpa"]
    assert b > 0.0

    band = float(_oracle("compressor_surge")[1].header_band)

    def charge(**overrides):
        env, params, oracle = _oracle("compressor_surge", **overrides)
        m = oracle.model
        _, state = env.reset_env(jax.random.PRNGKey(0), params)
        edge = float(live_target(state, params)) - band + b * 1000.0
        with enable_x64():
            s = float64(state)
            d = {"task": m.data(s), "widths": jnp.asarray(oracle.widths)}
            x, hold = m.state_x(s), m.hold(s)

            def at(shift):
                x1, c, *_ = m.step(d, x.at[1].add(shift), hold, 0)
                return float(x1[1]), float(c)

            (a, pa), (b_, pb) = (0.0, at(0.0)[0]), (-1000.0, at(-1000.0)[0])
            for _ in range(6):  # secant to the edge
                a, pa, b_ = b_, pb, b_ - (pb - edge) * (b_ - a) / (pb - pa)
                pb = at(b_)[0]
            after, c = at(b_)
        assert abs(after - edge) < 1.0
        return c, params

    c, params = charge()
    no_zone, _ = charge(header_band=1e9)
    hinge_corner = params.zone_price * params.delta_t * ZONE_WIDTH / 1000.0
    assert c - no_zone >= float(hinge_corner) * math.log(2.0) * (1 - 1e-6)


@pytest.mark.parametrize(
    "name, budget",
    [(name, 0.25) for name in FOUR + AIRCRAFT if name != "unstable_cstr"]
    + [(name, 0.25) for name in ("boiler_drum", "cement_kiln")]
    + [
        # In kg of polymer (owner, 2026-12-06): what the plan's expected off-grade
        # step rises when the zone is half its 1 K resolution off, within its 1 K
        # band: 0.958974359 kg (8 x 2500 x 160 x 28.05 / 93.6e6) times
        # Phi(-0.5) + Phi(-1.5) - 2 Phi(-1) = 0.3085375387 + 0.0668072013
        # - 0.3173105078 = 0.0580342322.
        ("unstable_cstr", 0.958974359 * 0.0580342322),
        # In the score's dollars: half the 1.7 kW resolution for one 0.25 s
        # step at the energy price, 39 $/MWh (owner, 2026-11-30).
        ("wind_turbine", 850.0e-6 * 0.25 / 3600.0 * 39.0),
        # In euros: the work an occupied 0.25 h step loses with the room half
        # the 0.1 K resolution below the band's low edge, 21 C, where the heated
        # room sits. The hour's work is 15 people x EUR 31.8 = EUR 477, and the
        # share lost is the published curve's fall (LBNL-60946; owner,
        # 2026-11-28), P(T) = 0.1647524 T - 0.0058274 T^2 + 0.0000623 T^3
        # - 0.4685328, over that half step: P(21) - P(20.95) = 0.1647524 x 0.05
        # - 0.0058274 x (441 - 438.9025) + 0.0000623 x (9261 - 9195.007375)
        # = 0.0001259890375, in 40-digit decimals.
        ("hvac", 477.0 * 0.25 * 0.0001259890375),
        # The reagent a step's hold needs for 0.005 pH more at the operator's set
        # point, pH 6.45 (owner, 2026-11-25; 6.5 from #232, 7 before), on the
        # nominal streams (PHParams: q1 16.6, q2 0.55 mL/s; Wa1 3e-3, Wb1 0;
        # Wa2 -3e-2, Wb2 3e-2; Wa3 -3.05e-3, Wb3 5e-5 M; pK 6.35, 10.25). At a
        # fixed pH the charge balance (PHYSICS.md section 1) is linear in the
        # flows, so the steady base flow is closed form, with
        # f = (1 + 2*10^(pH-pK2)) / (1 + 10^(pK1-pH) + 10^(pH-pK2)) and
        # h = 10^(pH-14) - 10^(-pH):
        #   q3 = -(q1*(Wa1 + Wb1*f) + q2*(Wa2 + Wb2*f) + (q1 + q2)*h)
        #        / (Wa3 + Wb3*f + h).
        # In 40-digit decimals: q3(6.455) - q3(6.45) = 14.0750315745
        # - 14.0588188099 = 0.0162127646 mL/s, over 5 s, in litres. (The same
        # formula gives 0.0159565404 at 6.5, what Brent's method gave there.)
        ("ph_neutralization", 0.0162127646 * 5.0 / 1000.0),
        # In kmol of boilup: half the bottoms analyser's 4e-4 of light key lost
        # for one minute at the nominal bottoms, 0.5 kmol/min, at 100 kmol of
        # boilup a kmol: 100 x 0.5 x 2e-4 x 1 = 0.01.
        ("distillation", 0.01),
    ],
)
def test_the_tie_break_costs_half_a_resolution_step_over_an_episode(name, budget):
    _, _, mpc = _oracle(name)
    assert mpc.shooting.model.tie * mpc.model.nu * mpc.n_ep == pytest.approx(budget)


# G12's count, by hand from each reward: the outputs it prices at a steady
# state. The running cost counts, because it prices a level. Wind's does not:
# it prices the pitch command's gap, which a steady state closes.
PRICED = {
    "first_order": 1, "four_tank": 2, "unstable_cstr": 1,
    "compressor_surge": 2,  # header pressure, recycle power
    "hvac": 2,  # comfort, energy
    "boiler_drum": 1,  # steam off the plan; the level is limited, not priced
    "wind_turbine": 1,  # power
    "cement_kiln": 2,  # free lime, fuel
    "plane": 2, "plane_sine": 2, "plane_energy": 2,  # altitude, speed
    "ph_neutralization": 1,  # reagent; both valves' sum at a steady state
    "distillation": 2,  # boilup, light key lost
}  # fmt: skip


@pytest.mark.parametrize("name", ON_SOLVER)
def test_a_plant_has_a_resting_target_exactly_when_it_has_a_spare_move(name):
    model = _oracle(name)[2].model
    assert (model.rest is not None) == (model.nu > PRICED[name])


@pytest.mark.parametrize("width", [0.0, 2.0, 28.0])
def test_the_kilns_soft_max_never_overstates_the_max(width):
    """K3: three cells 1700, 1705 and 1500 K; from below, within w ln 3."""
    values = jnp.array([1700.0, 1705.0, 1500.0])
    assert float(soft_max(values, width)) <= 1705.0 + 1e-3
    assert float(soft_max(values, width)) >= 1705.0 - width * math.log(3.0) - 1e-3
