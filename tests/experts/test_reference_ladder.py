"""The ladder script on real plants.

Contract, from docs/proposals/task-charter.md J1 and J4: every rung a task lacks has a
written reason, and the bump tests read the plant. ``first_order`` is a lag whose
datasheet is K = 1 per unit of input and tau = 0.5 s, with the raw action spanning
2 units, so 2 per raw action (env.py). A loop is tuned at every operating point its
row names and kept as tuned where the plant is most sensitive, so adding a less
sensitive point changes nothing, and adding a more sensitive one tunes as if the plant
sat there alone.

Each task's row lives in its own module, ``target_gym.reference.rows``. A rung's cost
on a seed is the task's ``J``: each scenario's mean cost per step, weighted by its share
of operating time. A loop on a zone holds the setpoint ``k = 2`` standard deviations
inside the zone's cheap edge, never past its centre, the deviation measured with the
loop at the centre on the bump-test seeds.

A zone whose exit the score prices as a violation is placed otherwise (J1, owner,
2026-11-23): the row names the reward terms charged for leaving it, and the loop holds
the first setpoint of ``ladder.zone_grid``, from the cheap edge, at which the pi rung
leaves the zone on none of its placement seeds (110 to 119, apart from every line's:
outside review M5) in any scenario. Where the plant's
reset depends on the setpoint, each candidate's episodes start on it, and so do the
kept one's from then on. A seed of a scenario that leaves from every candidate does
not constrain the placement and is reported as unheld; when none can be held from
any candidate, the centre is kept and every one is reported. Each rung is placed on
its own (owner, the same day): it gets its own first candidate that never leaves,
and the ladder keeps the cheapest rung that trips no seed and leaves its zone on none
of the seeds it can hold; ``row.placed``, ``row.scans``, ``row.unheld`` and the start
in ``row.score`` are the pi rung's until a rung is kept, then the kept one's. On
``first_order`` the
band is the tracking term's own: with ``e_tol`` 0.5 around a target pinned at 1.0, it
charges x outside 0.5 to 1.5 and nothing else is charged.

A valve position loop is bump-tested with
the row's loops closed (Reyes-Lua, Zotica and Skogestad, IFAC ADCHEM 2018, Fig. 6):
``closed_loops`` runs each loop's PI from its MV at rest, holding its CV where the
test found it, and leaves the tested MV alone.
"""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.medium


@pytest.fixture(scope="module")
def ladder():
    spec = importlib.util.spec_from_file_location(
        "reference_ladder", ROOT / "scripts" / "reference_ladder.py"
    )
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["reference_ladder"] = module
    spec.loader.exec_module(module)
    return module


def test_every_rung_or_point_a_task_lacks_has_a_reason(ladder):
    for name, make in ladder.ROWS.items():
        row = make()
        present = {
            "pi": bool(row.loops),
            "feedforward": row.balance is not None,
            "cascade": bool(row.cascades),
            "decoupler": row.decouple,
            "override": bool(row.limits),
            # A tuned loop is tested at each point the episode visits, or says why
            # it has one.
            "points": bool(row.points) or not row.loops,
        }
        missing = {rung for rung, there in present.items() if not there}
        assert missing <= set(row.why), (
            f"{name}: no reason for {missing - set(row.why)}"
        )


def test_bump_test_reads_the_first_order_datasheet(ladder):
    from target_gym.identification import Instrument, Plant
    from target_gym.registry import REGISTRY

    spec = REGISTRY["first_order"]
    env = spec.make_env()
    row = ladder.ROWS["first_order"]()
    params = spec.make_test_params(
        sensor_noise_scale=1.0, max_steps_in_episode=row.steps
    )
    plant = Plant(
        spec,
        params,
        [ladder.wrap(row.loops[0].read)],
        [(None, None)],
        controller=ladder.manual(row.rest),
    )
    model = ladder.read_loop(
        plant,
        "x",
        0,
        0,
        0.1,
        60,
        Instrument.of(env, params, "x"),
        plant.room(0),
        "fopdt",
    )
    # 5 %: the noise band is about a thirtieth of the step's response.
    assert model["k"] == pytest.approx(2.0, rel=0.05)
    assert model["tau"] == pytest.approx(0.5, rel=0.05)


def test_the_kept_rung_of_the_fixture_trips_nothing(ladder):
    result = ladder.climb("first_order")
    assert result["kept"] in result["rungs"]
    assert result["rungs"][result["kept"]]["trips"] == 0


def first_actions(ladder, row):
    """The pi rung's actions on two fixed observations, for comparing tunings."""
    import numpy as np

    ctrl = ladder.build("first_order", row)["pi"]
    memory, out = ctrl.init_state, []
    for obs in ([1.0, 1.0], [0.95, 1.0]):  # small errors: no clipping
        obs = np.asarray(obs + [0.0] * 8, np.float32)
        action, memory = ctrl.step(ctrl.params, memory, obs, np)
        out.append(float(np.asarray(action)[0]))
    return out


@pytest.mark.parametrize(
    "points, alone",
    [
        # K 1.5 is more sensitive than the datasheet's 1: tune as if only there.
        (({"K": 1.5},), {"K": 1.5}),
        # K 0.5 is less: the datasheet's point keeps the tune.
        (({"K": 0.5},), {}),
    ],
)
def test_tuning_follows_the_most_sensitive_operating_point(ladder, points, alone):
    import dataclasses

    base = ladder.ROWS["first_order"]()
    many = dataclasses.replace(base, points=points)
    single = dataclasses.replace(base, test={**base.test, **alone})
    assert first_actions(ladder, many) == pytest.approx(first_actions(ladder, single))


def test_each_row_lives_in_its_own_file(ladder):
    rows = ROOT / "src" / "target_gym" / "reference" / "rows"
    files = {p.stem for p in rows.glob("*.py") if not p.stem.startswith("_")}
    assert set(ladder.ROWS) == files


def test_a_rungs_cost_weighs_each_scenario_by_its_share(ladder):
    # Weights 3 and 1 are shares 0.75 and 0.25, so a seed's cost run on both
    # scenarios is 0.75 times its cost on the first alone plus 0.25 times its cost
    # on the second alone, each a mean per step.
    import dataclasses

    import numpy as np

    from target_gym.registry import REGISTRY
    from target_gym.scenarios import Scenario

    base = REGISTRY["first_order"]
    normal = Scenario("normal", {}, weight=3.0)
    strong = Scenario("strong", {"K": 2.0}, weight=1.0)

    def on(*suite):
        return dataclasses.replace(base, scenarios=lambda: suite)

    row = ladder.ROWS["first_order"]()
    ctrl = ladder.build("first_order", row)["pi"]
    both = ladder.run_rung("first_order", row, "pi", ctrl, spec=on(normal, strong))
    first = ladder.run_rung("first_order", row, "pi", ctrl, spec=on(normal))
    second = ladder.run_rung("first_order", row, "pi", ctrl, spec=on(strong))
    expected = 0.75 * np.array(first["costs"]) + 0.25 * np.array(second["costs"])
    np.testing.assert_allclose(both["costs"], expected, rtol=1e-6)
    assert set(both["scenarios"]) == {"normal", "strong"}


def test_a_scenarios_cost_is_per_step_whatever_its_length(ladder):
    # A plant with no gain, starting at 0, stays at 0 whatever the loop does, so
    # each step costs the same and a 150-step episode costs per step what a 75-step
    # one does. An episode's total would double.
    import dataclasses

    import numpy as np

    from target_gym.registry import REGISTRY
    from target_gym.scenarios import Scenario

    still = {"K": 0.0, "initial_x_range": (0.0, 0.0)}
    short = Scenario("short", {**still, "max_steps_in_episode": 75})
    long = Scenario("long", {**still, "max_steps_in_episode": 150})
    spec = dataclasses.replace(REGISTRY["first_order"], scenarios=lambda: (short, long))
    row = ladder.ROWS["first_order"]()
    ctrl = ladder.build("first_order", row)["pi"]
    out = ladder.run_rung("first_order", row, "pi", ctrl, spec=spec)["scenarios"]
    np.testing.assert_allclose(out["short"]["costs"], out["long"]["costs"], rtol=1e-3)


def test_a_zone_loop_holds_two_sigma_inside_its_cheap_edge(ladder):
    # Zone 0.5 to 1.5 on x, cheap side high: the setpoint is 1.5 - 2 sigma, and
    # never below the centre 1.0. The pi rung then holds x there, whatever target
    # the observation carries.
    import dataclasses

    import numpy as np

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(base.loops[0], zone=(0.5, 1.5, "high"))
    row = dataclasses.replace(base, loops=(x,), balance=None)
    rungs = ladder.build("first_order", row)
    sigma, setpoint = row.placed["x on u"]
    assert sigma > 0
    assert setpoint == pytest.approx(max(1.5 - 2.0 * sigma, 1.0))
    held = ladder.cv_traces("first_order", row, rungs["pi"], 0)
    second_half = np.concatenate([t[len(t) // 2 :] for t in held])
    assert np.mean(second_half) == pytest.approx(setpoint, abs=sigma)
    # sigma is x's own spread under the loop: on this linear plant the loop holds x
    # with the same spread at the setpoint as at the centre (20 %: ten seeds).
    assert np.std(second_half, ddof=1) == pytest.approx(sigma, rel=0.2)


#: ``first_order`` scored with a priced band: the target pinned at 1.0, the tracking
#: term free within 0.5 of it, the episode starting on the target.
BAND = {"target_x_range": (1.0, 1.0), "e_tol": 0.5, "start_on_target": 1.0}


class Constant:
    """A policy holding one raw action on every episode."""

    name, oracle = "constant", False

    def __init__(self, raw):
        self.raw = raw

    def reset(self, key, obs, task):
        return None

    def act(self, carry, obs, t):
        import numpy as np

        return np.full((len(obs), 1), self.raw), carry


@pytest.mark.parametrize(
    "raw, leaving",
    # The datasheet's gain is 2 per raw action: 0.5 rests x on 1.0, inside the band
    # on every seed; 0.9 takes it to 1.8, outside on every seed.
    [(0.5, 0), (0.9, 10)],
)
def test_a_seed_leaves_a_zone_when_its_exit_term_is_charged(ladder, raw, leaving):
    import dataclasses

    row = dataclasses.replace(ladder.ROWS["first_order"](), score=BAND)
    left = ladder.zone_exits("first_order", row, Constant(raw), ("tracking",))
    # Each is named by its scenario and seed: this plant's one window, the
    # ladder's seeds 100 to 109.
    assert left == tuple(("normal", seed) for seed in range(100, 100 + leaving))


def test_a_zone_priced_on_exit_holds_the_first_grid_point_that_never_leaves(ladder):
    import dataclasses

    from target_gym.experts.ladder import zone_grid

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(
        base.loops[0], zone=(0.5, 1.5, "high"), exit_terms=("tracking",)
    )
    row = dataclasses.replace(base, loops=(x,), balance=None, score=BAND)
    rungs = ladder.build("first_order", row)
    _, setpoint = row.placed["x on u"]
    scan = row.scans["x on u"]
    grid = zone_grid(0.5, 1.5, "high")
    # The candidates run from the cheap edge, in order, and stop at the kept one.
    assert list(scan) == pytest.approx(grid[: len(scan)])
    assert setpoint == pytest.approx(grid[len(scan) - 1])
    assert all(list(scan.values())[:-1])  # every earlier candidate left somewhere
    assert row.unheld["x on u"] == {}  # every seed is held at the kept one
    # Kept: the pi rung is never charged for leaving. The band's term is the only
    # cost of this plant short of a trip, so every seed costs nothing.
    kept = ladder.run_rung("first_order", row, "pi", rungs["pi"])
    assert kept["trips"] == 0
    assert kept["costs"] == pytest.approx([0.0] * 10, abs=0.0)


def test_a_zone_no_seed_can_be_held_in_keeps_its_centre_and_reports_every_seed(
    ladder,
):
    # The loop's zone is 0.5 to 1.5, but the score's band is put at 2.0 to 3.0 (the
    # target pinned at 2.5): every candidate holds x outside it, so every seed is
    # charged from every candidate. The rule has nothing to decide with: the centre
    # is kept, the whole grid was run, and every seed is reported as unheld.
    import dataclasses

    from target_gym.experts.ladder import zone_grid

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(
        base.loops[0], zone=(0.5, 1.5, "high"), exit_terms=("tracking",)
    )
    away = {**BAND, "target_x_range": (2.5, 2.5)}
    row = dataclasses.replace(base, loops=(x,), balance=None, score=away)
    ladder.build("first_order", row)
    _, setpoint = row.placed["x on u"]
    assert setpoint == pytest.approx(1.0)
    assert list(row.scans["x on u"]) == pytest.approx(zone_grid(0.5, 1.5, "high"))
    # Placed on its own seeds, apart from the lines' (outside review M5).
    assert row.unheld["x on u"] == {"normal": list(ladder.PLACEMENT_SEEDS)}


def test_each_rung_holds_its_own_setpoint_and_a_loose_one_does_not_set_the_others(
    ladder,
):
    # Two rungs on the priced band 0.5 to 1.5. The feedforward's "balance" here asks
    # three times the actuator's top: the valve sits on its stop (2.0 units at a
    # gain of 1, the datasheet's), x rests at 2.0 and leaves the band on every seed
    # from every candidate. The pi rung, around the plant's own rest, holds as it
    # did alone. Each is placed for itself, and the ladder keeps the pi rung.
    import dataclasses

    from target_gym.experts.ladder import zone_grid

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(
        base.loops[0], zone=(0.5, 1.5, "high"), exit_terms=("tracking",)
    )
    alone = dataclasses.replace(base, loops=(x,), balance=None, score=BAND)
    ladder.build("first_order", alone)
    alone_setpoint = alone.placed["x on u"][1]

    def stuck(o, xp):
        return xp.reshape(xp.asarray(3.0, dtype=xp.float32), (1,))

    row = dataclasses.replace(base, loops=(x,), balance=stuck, score=BAND)
    rungs = ladder.build("first_order", row)
    pi, forward = (row.placements[k]["x on u"] for k in ("pi", "feedforward"))
    grid = zone_grid(0.5, 1.5, "high")
    # The pi rung: where it sat alone, nothing unheld.
    assert pi["setpoint"] == pytest.approx(alone_setpoint)
    assert pi["unheld"] == {} and pi["holds"]
    # The feedforward: the whole grid run, the centre kept, every seed unheld.
    assert list(forward["exits"]) == pytest.approx(grid)
    assert forward["setpoint"] == pytest.approx(1.0)
    assert forward["unheld"] == {"normal": list(ladder.PLACEMENT_SEEDS)}
    # Kept: the pi rung, which costs nothing; the other pays on every seed.
    results = {k: ladder.run_rung("first_order", row, k, c) for k, c in rungs.items()}
    assert min(results["feedforward"]["costs"]) > 0.0
    assert ladder.keep_rung(row, results) == "pi"
    assert row.placed["x on u"][1] == pytest.approx(pi["setpoint"])


def test_a_zones_sigma_is_read_on_the_scored_normal_day(ladder):
    # A row may quiet its bump tests (here, no sensor noise). The zone's spread is
    # still the normal day's, so it matches the spread of a row whose tests are
    # noisy (20 %: ten seeds), and is not the near-zero of a quiet test.
    import dataclasses

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(base.loops[0], zone=(0.5, 1.5, "high"))
    noisy = dataclasses.replace(base, loops=(x,), balance=None)
    quiet = dataclasses.replace(noisy, test={"sensor_noise_scale": 0.0})
    ladder.build("first_order", noisy)
    ladder.build("first_order", quiet)
    assert quiet.placed["x on u"][0] > 0.0
    assert quiet.placed["x on u"][0] == pytest.approx(
        noisy.placed["x on u"][0], rel=0.2
    )


def test_a_paired_bump_cancels_what_both_runs_share(ladder):
    # Read against the same seed's unstepped run, a step of nothing reads nothing,
    # sensor noise included, and the datasheet's lag reads to within 1 %: K = 2
    # per raw action, tau = 0.5 s.
    import numpy as np

    from target_gym.identification import Instrument, Plant
    from target_gym.registry import REGISTRY

    spec = REGISTRY["first_order"]
    env = spec.make_env()
    row = ladder.ROWS["first_order"]()
    params = spec.make_test_params(
        sensor_noise_scale=1.0, max_steps_in_episode=row.steps
    )
    plant = Plant(
        spec,
        params,
        [ladder.wrap(row.loops[0].read)],
        [(None, None)],
        controller=ladder.manual(row.rest),
        paired=True,
    )
    inst = Instrument.of(env, params, "x")
    assert np.all(plant.bump(0, 0, 0, 0.0, 60, inst).dy == 0.0)
    model = ladder.read_loop(plant, "x", 0, 0, 0.1, 60, inst, plant.room(0), "fopdt")
    assert model["k"] == pytest.approx(2.0, rel=0.01)
    assert model["tau"] == pytest.approx(0.5, rel=0.01)


def test_j2_holds_each_episodes_reset_action_as_a_null(ladder):
    # Charter J2: a reference must beat doing nothing, and on a plant that starts at
    # rest (rule 17) doing nothing is holding the actuator where the reset put it.
    # On cstr's normal day with no sensor noise and the feed's drift held still
    # (cstr-v6 moves it), that hold keeps the reactor on its setpoint; the reset's
    # own action is the plant's, not the null's.
    import jax
    import numpy as np

    from target_gym import scenarios
    from target_gym.benchmark import episode_keys, run_policy, task_info
    from target_gym.registry import REGISTRY

    assert "hold reset" in [n.name for n in ladder.null_set("cstr")]
    spec = REGISTRY["cstr"]
    env = spec.make_env()
    (normal,) = [s for s in scenarios.suite(spec) if s.name == "normal"]
    lo, hi = spec.make_test_params().feed_T_range
    still = (0.5 * (lo + hi),) * 2
    params = scenarios.params_for(
        spec, normal, sensor_noise_scale=0.0, feed_T_range=still
    )
    seeds = (100, 101)
    (hold,) = [n for n in ladder.null_set("cstr") if n.name == "hold reset"]
    hold.bind(env, params, seeds)
    task = task_info("cstr", env, params, len(seeds))
    out = run_policy(hold, env, params, task, seeds=seeds, n_steps=40)
    for i, s in enumerate(seeds):
        key = episode_keys(jax.random.PRNGKey(s), 1, 1)[0][0]
        held = np.asarray(env.reset_env(key, params)[1].actuator_held, float)
        np.testing.assert_allclose(out["action"][i], np.tile(held, (40, 1)))
    np.testing.assert_allclose(out["value"], out["target"], atol=1e-3)


def test_a_zones_sigma_is_the_spread_where_its_loop_holds(ladder):
    # Charter J1: the setpoint sits k standard deviations of the controlled variable
    # inside the cheap edge. On a nonlinear plant that spread depends on where the
    # loop holds, so it is the spread at the placed setpoint, not at the centre: on
    # pH, the pi rung's discharge spread at its setpoint matches the sigma it was
    # placed with (20 %: ten seeds). Stage 1 follows the discharge's setpoint.
    # pH's own row is placed by the exit rule now; here its discharge loop is put
    # back on the 2 sigma rule, which other zones keep.
    import dataclasses

    import numpy as np

    row = ladder.ROWS["ph_neutralization"]()
    stage_1, discharge = row.loops
    two_sigma = dataclasses.replace(discharge, exit_terms=(), established=None)
    row.loops = (stage_1, two_sigma)
    rungs = ladder.build("ph_neutralization", row)
    sigma, setpoint = row.placed["pH on trim"]
    held = ladder.cv_traces("ph_neutralization", row, rungs["pi"], 1)
    second_half = np.concatenate([t[len(t) // 2 :] for t in held])
    assert np.std(second_half, ddof=1) == pytest.approx(sigma, rel=0.2)


def test_cstrs_rungs_take_over_a_resting_reactor_without_moving_it(ladder):
    """Charter B5: a scenario starts in established operation. cstr's reset stands
    on the steady state of the day's feed temperature, which no reading shows, so
    its row starts bumpless: on a still feed with the noise off the reactor stays
    on its setpoint, within a fifth of the score's 0.1 K. The same loop without the
    start hold moves it: version 8's row has no balance (``row.balance`` is None),
    so without the hold both valves start from mid-range, not where the reset left
    them. The claim is about the start, so the gains are any stable ones; the loop
    is the row's own, temperature (obs 0) on the water (MV 0) against the setpoint
    (obs 4), with the feed (MV 1) left on its start."""
    import jax
    import numpy as np

    from target_gym.experts.ladder import Pi, Rung, ladder_controller
    from target_gym.registry import REGISTRY

    spec = REGISTRY["cstr"]
    env = spec.make_env()
    row = ladder.ROWS["cstr"]()
    assert row.bumpless
    assert row.balance is None
    p = spec.make_test_params(sensor_noise_scale=0.0, feed_T_period=0.0)
    rung = Rung("pi", (Pi(0, -0.1, 15.0),), np.array([[1.0], [0.0]]))
    plant = jax.jit(env.step_env)

    def worst(start):
        ctrl = ladder_controller(
            rung,
            lambda o, xp: xp.stack([o[0]]),
            lambda o, xp: xp.stack([o[4]]),
            lambda o, xp: xp.zeros(2),
            float(p.delta_t),
            start,
        )
        law = jax.jit(lambda m, o: ctrl.step(ctrl.params, m, o))
        off = 0.0
        for seed in (0, 1, 2):  # three days, each with its own feed temperature
            obs, s = env.reset_env(jax.random.PRNGKey(seed), p)
            memory = ctrl.init_state
            for k in range(240):
                action, memory = law(memory, obs)
                obs, s, *_ = plant(jax.random.PRNGKey(k), s, action, p)
                off = max(off, abs(float(s.T) - float(p.T_setpoint)))
        return off

    assert worst(row.rest) < 0.02
    assert worst(None) > 0.1


def test_closed_loops_hold_each_cv_at_rest_and_leave_the_tested_mv_alone(ladder):
    import numpy as np

    from target_gym.experts.ladder import Pi

    actuate = ladder.closed_loops([Pi(0, 2.0, 4.0)], [0], 1.0)
    # At rest: MV 0 at 0.3, the CV at 1.0, which becomes its set point.
    u, memory = actuate([0.3, 0.5], [1.0], None)
    np.testing.assert_allclose(u, [0.3, 0.5])
    # MV 1 stepped to 0.7 and the CV at 1.1: Kc 2, Ti 4, dt 1 on an error of -0.1
    # is 2 * (-0.1 - 0.1 / 4) = -0.25 from the 0.3 at rest.
    u, memory = actuate([0.3, 0.7], [1.1], memory)
    np.testing.assert_allclose(u, [0.05, 0.7])


def test_unstable_cstrs_bump_tests_read_a_quiet_plant(ladder):
    # A plant's bump tests run in a quiet period: the slow wander of the monomer
    # feed's temperature (unstable_cstr-v6) is off while the row steps the
    # initiator, so the loop it tunes is the one it would tune on a plant with no
    # wander at all. Checked at the nominal point only, to keep the test short.
    import dataclasses

    import jax
    import numpy as np

    from target_gym.registry import REGISTRY

    class NoWander:
        """unstable_cstr with the wander off in its scored parameters."""

        def __init__(self, spec):
            self._spec = spec

        def __getattr__(self, name):
            return getattr(self._spec, name)

        def make_test_params(self, **overrides):
            return self._spec.make_test_params(**{"feed_T_wander": 0.0, **overrides})

    spec = REGISTRY["unstable_cstr"]
    row = dataclasses.replace(ladder.ROWS["unstable_cstr"](), points=())
    scored = ladder.build("unstable_cstr", row, spec)["pi"]
    quiet = ladder.build("unstable_cstr", row, NoWander(spec))["pi"]
    obs = np.asarray(
        spec.make_env().reset_env(jax.random.PRNGKey(0), spec.make_test_params())[0]
    )

    def actions(ctrl):
        # The loop's moves on its reading 1 K then 2 K above the setpoint.
        memory, out = ctrl.init_state, []
        for dT in (1.0, 2.0):
            o = obs.copy()
            o[0] = o[2] + dT
            action, memory = ctrl.step(ctrl.params, memory, o, np)
            out.append(float(np.asarray(action)[0]))
        return out

    assert actions(scored) == pytest.approx(actions(quiet), rel=1e-6)


def _column_a_rest(yD, xB):
    """``(L, V, B)`` of Column A at rest with products ``yD`` and ``xB`` on its design
    feed: D2's balances, solved here in float64 NumPy. 41 stages, feed on 21, alpha
    1.5, F = 1 kmol/min saturated liquid at zF = 0.5, constant molar overflow. The
    balances are homogeneous in the flows, so another feed rate scales all three."""
    import numpy as np
    from scipy.optimize import fsolve

    n, feed, alpha, F, zF = 41, 21, 1.5, 1.0, 0.5
    D = F * (zF - xB) / (yD - xB)  # the two overall balances
    B = F - D

    def balances(x, L):
        V = L + D
        y = alpha * x / (1 + (alpha - 1) * x)
        r = np.empty(n)
        r[0] = (L + F) * x[1] - V * y[0] - B * x[0]
        for i in range(1, n - 1):
            stage = i + 1
            above = L if stage >= feed else L + F
            here = L if stage > feed else L + F
            r[i] = above * x[i + 1] + V * y[i - 1] - here * x[i] - V * y[i]
            r[i] += F * zF * (stage == feed)
        r[n - 1] = V * y[n - 2] - (L + D) * x[n - 1]
        return r

    def top_error(L):
        x = fsolve(balances, np.linspace(0.01, 0.99, n), args=(L[0],), xtol=1e-13)
        return [x[-1] - yD]

    L = fsolve(top_error, [2.706], xtol=1e-12)[0]
    return L, L + D, B


def _bottoms_setpoint(ladder, p, feed):
    """The setpoint the distillation row's bottoms loop holds at feed rate ``feed``,
    read off the row as ``build`` reads it."""
    import numpy as np

    bottoms = ladder.ROWS["distillation"]().loops[1]
    if bottoms.zone:
        sigma = float(p.e_floor_bottom)
        return ladder.zone_setpoint(*bottoms.zone[:2], sigma, bottoms.zone[2])
    obs = np.zeros(8)
    obs[7] = feed
    return float(bottoms.target(obs, np))


def test_distillations_bottoms_rest_where_the_score_is_cheapest(ladder):
    # Charter J1 backs a zone's setpoint off its economic edge. The column's score
    # (PHYSICS.md section 7) gives the bottoms' zone none: purer bottoms cost boilup,
    # less pure bottoms lose light key at 100 kmol of boilup a kmol, and with energy
    # this cheap the best point is inside the zone, the bottoms over-purified [D8,
    # p. 2966]. So on the design feed the reference rests the bottoms there: at rest
    # one analyser sigma (4e-4) to either side the column costs more, and the
    # setpoint keeps the two sigma of rule 22 from the spec. The distillate is held
    # two sigma inside its spec, its economic edge.
    from target_gym.registry import REGISTRY

    p = REGISTRY["distillation"].make_test_params()
    sigma = float(p.e_floor_bottom)
    setpoint = _bottoms_setpoint(ladder, p, float(p.F))

    def cost(xB):
        _, V, B = _column_a_rest(float(p.yD_spec) + 2 * sigma, xB)
        return p.boilup_price * V + p.recovery_price * B * xB

    assert setpoint <= float(p.xB_spec) - 2 * sigma
    assert cost(setpoint - sigma) > cost(setpoint)
    assert cost(setpoint + sigma) > cost(setpoint)


@pytest.mark.parametrize("step", [-1.0, 0.0, 1.0])
def test_distillations_bottoms_setpoint_fits_the_flow_box(ladder, step):
    # A setpoint the plant cannot hold is not a rest point. The feed is metered and
    # steps 20 % up or down [D1, Fig. 18]; at each sourced feed rate, on the design
    # feed composition, the reflux and boilup that hold the reference's two setpoints
    # at rest lie inside the flow box, so both loops keep their authority.
    from target_gym.registry import REGISTRY

    p = REGISTRY["distillation"].make_test_params()
    feed = float(p.F) * (1.0 + step * float(p.feed_step))
    yD = float(p.yD_spec) + 2 * float(p.e_floor_top)
    L, V, _ = _column_a_rest(yD, _bottoms_setpoint(ladder, p, feed))

    assert float(p.L_min) < L * feed / float(p.F) < float(p.L_max)
    assert float(p.V_min) < V * feed / float(p.F) < float(p.V_max)


def test_distillations_feedforward_is_the_same_on_a_row_rebuilt_from_its_law(ladder):
    # A frozen rung is rebuilt on a fresh row from its law (target_gym.reference
    # .frozen) and must run as the ladder's kept rung. The law keeps a two-sigma
    # zone's setpoint for the loop, but not the build's ``row.placed``, so the row's
    # feedforward may not read a two-sigma placement from it: built (``placed``
    # filled as the build fills it) and rebuilt (empty), it gives the same flows.
    import numpy as np

    from target_gym.registry import REGISTRY

    p = REGISTRY["distillation"].make_test_params()
    built, rebuilt = ladder.ROWS["distillation"](), ladder.ROWS["distillation"]()
    sigma = 4.09e-4  # the scatter the build measured on 2026-11-28
    built.placed["yD on L"] = (sigma, float(p.yD_spec) + 2 * sigma)
    obs = np.zeros(8, np.float32)
    for feed in (0.8, 1.0, 1.2):
        obs[7] = feed
        np.testing.assert_array_equal(
            np.asarray(built.balance(obs, np)), np.asarray(rebuilt.balance(obs, np))
        )


# The evaluation window (owner, 2026-11-24; tests/test_scenarios.py has the contract):
# a rung's cost and a zone's exits read only the steps a task's evaluation scores.


class Pulse:
    """A raw action of 0.9 for the first ``steps`` steps, then 0.5: x leaves the
    band around 1.0 (2 per raw action, so 1.8) and comes back to rest on 1.0."""

    name, oracle = "pulse", False

    def __init__(self, steps):
        self.steps = steps

    def reset(self, key, obs, task):
        return None

    def act(self, carry, obs, t):
        import numpy as np

        return np.full((len(obs), 1), 0.9 if t < self.steps else 0.5), carry


def _windowed(unscored, scored):
    import dataclasses

    from target_gym import evaluation
    from target_gym.registry import REGISTRY

    return dataclasses.replace(
        REGISTRY["first_order"],
        evaluation=lambda: evaluation.Evaluation(
            unscored_steps=unscored, scored_steps=scored
        ),
    )


def test_a_rungs_cost_is_the_mean_over_the_scored_window_alone(ladder):
    import dataclasses

    import numpy as np

    from target_gym import scenarios
    from target_gym.benchmark import episodes_of, run_policy, task_info

    row = dataclasses.replace(ladder.ROWS["first_order"](), score=BAND)
    spec = _windowed(60, 60)  # steps 60 to 119 of 150
    got = ladder.run_suite("first_order", row, Pulse(20), spec=spec)
    # The same episodes run straight through the benchmark: the window's mean.
    env = spec.make_env()
    (normal,) = scenarios.suite(spec)
    params = scenarios.params_for(
        spec, normal, **{"sensor_noise_scale": ladder.NOISE, **row.score}
    )
    task = task_info("first_order", env, params, len(ladder.SEEDS))
    eps = episodes_of(run_policy(Pulse(20), env, params, task, seeds=ladder.SEEDS))
    expected = [float(e.cost[60:120].mean()) for e in eps]
    np.testing.assert_allclose(got["costs"], expected, rtol=1e-6)
    whole = [float(e.cost.mean()) for e in eps]
    assert not np.allclose(expected, whole)


def test_a_zone_left_only_before_the_scored_window_is_not_left(ladder):
    import dataclasses

    row = dataclasses.replace(ladder.ROWS["first_order"](), score=BAND)
    # Out of the band for the first 20 steps on every seed, back within ten time
    # constants' worth of steps (tau is 10 steps), so a window from step 60 sees
    # none of it, and a window from the reset sees all of it.
    late = ladder.zone_exits(
        "first_order", row, Pulse(20), ("tracking",), spec=_windowed(60, 90)
    )
    early = ladder.zone_exits(
        "first_order", row, Pulse(20), ("tracking",), spec=_windowed(0, 150)
    )
    assert late == ()
    assert early == tuple(("normal", s) for s in range(100, 110))


# A scheduled rung (owner, 2026-11-25, the hvac review's P2): a practitioner's law
# that is not a loop of PIs, built from its zone loop's set point and placed by the
# same exit rule as the PI rungs: the first grid point, from the cheap edge, at
# which it leaves the zone on none of the seeds.


def test_a_scheduled_rung_is_placed_by_the_exit_rule_and_can_be_kept(ladder):
    import dataclasses

    from target_gym.experts.ladder import zone_grid
    from target_gym.experts.pid import Controller

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(
        base.loops[0], zone=(0.5, 1.5, "high"), exit_terms=("tracking",)
    )

    def held(setpoint):
        # x settles at twice the raw action (the Pulse note above): hold x there.
        return Controller(
            None, 0.0, lambda _p, s, obs, xp: (xp.full((1,), setpoint / 2.0), s)
        )

    row = dataclasses.replace(
        base, loops=(x,), balance=None, score=BAND, schedules={"held": held}
    )
    rungs = ladder.build("first_order", row)
    grid = zone_grid(0.5, 1.5, "high")
    # Every candidate in the zone holds x inside it, so the first is kept.
    assert row.placements["held"]["x on u"]["setpoint"] == pytest.approx(grid[0])
    results = {k: ladder.run_rung("first_order", row, k, c) for k, c in rungs.items()}
    assert "held" in results
    assert ladder.keep_rung(row, results) in results


def _hour_obs(hour, T_air=21.0, T_core=22.0, forecast=5.0):
    import numpy as np

    a = 2.0 * np.pi * hour / 24.0
    obs = np.zeros(12, np.float32)
    obs[[0, 3, 6, 7, 8, 9]] = [T_air, T_core, np.sin(a), np.cos(a), 23.5, forecast]
    return obs


def _night_supply(controller, state, **obs):
    import numpy as np

    from target_gym.hvac.env import HVACParams

    lo, hi = HVACParams().T_supply_min, HVACParams().T_supply_max
    raw, state = controller.step(controller.params, state, _hour_obs(3.0, **obs), np)
    return lo + 0.5 * (float(raw[0]) + 1.0) * (hi - lo), state


def _a_day(controller, state, T_air):
    """One day of quarter hours from 07:00, the room at ``T_air`` throughout."""
    import numpy as np

    for k in range(96):
        hour = (7.0 + k / 4.0) % 24.0
        if hour == 3.0:
            break
        _, state = controller.step(
            controller.params, state, _hour_obs(hour, T_air=T_air), np
        )
    return state


def test_the_night_rung_runs_no_water_by_day(ladder):
    import numpy as np

    night = ladder.ROWS["hvac"]().schedules["night charging"](21.0)
    raw, _ = night.step(night.params, night.init_state, _hour_obs(12.0), np)
    assert float(raw[0]) == -1.0  # the valve's lowest, which gives no heat


def test_the_night_rung_charges_on_the_core_it_reads(ladder):
    """At night the water runs a fixed lift above the core [14]: a core 1 K
    warmer gets water 1 K warmer."""
    night = ladder.ROWS["hvac"]().schedules["night charging"](21.0)
    cool, _ = _night_supply(night, night.init_state, T_core=22.0)
    warm, _ = _night_supply(night, night.init_state, T_core=23.0)
    assert warm - cool == pytest.approx(1.0, abs=1e-3)


def test_the_night_rung_trims_the_next_charge_on_the_days_room(ladder):
    """Day-to-day room correction [9, p. 3], 1 K of curve per K of room for a
    floor [11, p. 2], charged in the 7 night hours [14] for the day's 24: a day
    1 K under the set point lifts the next night's water 24 / 7 K."""
    night = ladder.ROWS["hvac"]().schedules["night charging"](21.0)
    on, _ = _night_supply(night, _a_day(night, night.init_state, 21.0))
    under, _ = _night_supply(night, _a_day(night, night.init_state, 20.0))
    assert under - on == pytest.approx(24.0 / 7.0, abs=1e-3)


def test_the_night_rungs_trim_stops_at_five_kelvin(ladder):
    """Room feedback is limited to about 5 K [9, part 2]: after a week 3 K
    under, the trim is 5 K, so the water is 5 x 24 / 7 K over a day on set."""
    night = ladder.ROWS["hvac"]().schedules["night charging"](21.0)
    on, _ = _night_supply(night, _a_day(night, night.init_state, 21.0))
    state = night.init_state
    for _ in range(7):
        state = _a_day(night, state, 18.0)
        _, state = _night_supply(night, state)
    capped, _ = _night_supply(night, state)
    assert capped - on == pytest.approx(5.0 * 24.0 / 7.0, abs=1e-3)


# A frozen reference (target_gym.reference; outside review C1 and M5, owner's
# picker 2026-11-27). Contract: a zone priced as a violation is placed on seeds
# no line is read on (J3's evaluation seeds, J4's scoring seeds, the validation
# block, J2's hash seeds), and the reference's exits are counted
# on J2's hash seeds, out of sample. A rung's law, frozen through JSON and rebuilt
# on a fresh row with no bump test, costs seed by seed what the ladder's rung
# cost; ``--freeze`` writes only a law that does.


def _priced_first_order(ladder):
    """``first_order`` with its loop on the band ``BAND`` prices as a violation."""
    import dataclasses

    base = ladder.ROWS["first_order"]()
    x = dataclasses.replace(
        base.loops[0], zone=(0.5, 1.5, "high"), exit_terms=("tracking",)
    )
    return dataclasses.replace(base, loops=(x,), score=BAND)


def test_the_ladder_places_a_zone_on_seeds_no_line_runs_on(ladder):
    from target_gym import charter, evaluation
    from target_gym.registry import REGISTRY

    row = _priced_first_order(ladder)
    ladder.build("first_order", row)
    scanned = {
        seed
        for scan in row.scans.values()
        for by_scenario in scan.values()
        for seeds in by_scenario.values()
        for seed in seeds
    }
    assert scanned, "no candidate left the zone, so the scan names no seed"
    assert scanned <= set(ladder.PLACEMENT_SEEDS)
    # The scoring seeds, and the validation block agents choose checkpoints on.
    lines = set(charter.ANCHOR_SEEDS) | set(charter.VALIDATION_SEEDS)
    for spec in REGISTRY.values():
        ev = evaluation.of(spec)
        lines |= set(ev.seeds) | set(ev.extra_seeds)
    assert not set(ladder.PLACEMENT_SEEDS) & lines
    assert max(ladder.PLACEMENT_SEEDS) < charter.J2_SEED_FLOOR


@pytest.mark.parametrize(
    "raw, left",
    # As above: 0.5 rests x on 1.0, inside the band on every seed; 0.9 takes it to
    # 1.8, outside on every seed.
    [(0.5, {}), (0.9, {"normal": [1001, 1002, 1003]})],
)
def test_the_exits_report_names_the_seeds_leaving_a_priced_zone(ladder, raw, left):
    row = _priced_first_order(ladder)
    seeds = {"normal": (1001, 1002, 1003)}
    report = ladder.exits_report("first_order", row, Constant(raw), seeds)
    assert report == {
        "terms": ["tracking"],
        "seeds": {"normal": [1001, 1002, 1003]},
        "left": left,
        "episodes": 3,
    }


def test_a_row_with_no_zone_priced_as_a_violation_reports_no_exits(ladder):
    row = ladder.ROWS["first_order"]()
    assert (
        ladder.exits_report("first_order", row, Constant(0.5), {"normal": (1,)}) is None
    )


def test_every_rung_rebuilt_from_its_frozen_law_runs_as_the_ladder_built_it(ladder):
    import json

    from target_gym import charter, reference

    row = _priced_first_order(ladder)
    rungs = ladder.build("first_order", row)
    assert set(row.frozen) == set(rungs)
    for label, controller in rungs.items():
        law = json.loads(json.dumps(row.frozen[label]))
        again = reference.assemble(_priced_first_order(ladder), law)
        fresh = ladder.Row(0, None, score=ladder.frozen_params(row, label))
        seeds = charter.ANCHOR_SEEDS
        ours = ladder.Reference(label, controller)
        theirs = ladder.Reference(label, again)
        want = ladder.run_suite("first_order", row, ours, seeds=seeds)
        got = ladder.run_suite("first_order", fresh, theirs, seeds=seeds)
        assert got["scenarios"] == want["scenarios"], label


def test_freeze_writes_the_kept_rung_with_its_provenance_and_scoring_costs(
    ladder, tmp_path
):
    from target_gym import charter, reference
    from target_gym.provenance import environment_fingerprint
    from target_gym.registry import REGISTRY

    where = ladder.freeze("first_order", tmp_path)
    frozen = reference.load("first_order", tmp_path)
    assert where == reference.path("first_order", tmp_path)
    assert frozen["kind"] == "ladder" and frozen["rung"] in ("pi", "feedforward")
    assert frozen["stamp"] == environment_fingerprint(REGISTRY["first_order"])
    now = charter.current("first_order")["fingerprints"]["reference"]
    assert frozen["fingerprint"] == now
    assert frozen["anchor"]["seeds"] == list(charter.ANCHOR_SEEDS)
    assert frozen["exits"] is None  # no zone priced as a violation
    controller, again = reference.build("first_order", tmp_path)
    assert again == frozen
    run = ladder.run_suite(
        "first_order",
        ladder.Row(0, None, score=reference.changes(frozen)),
        ladder.Reference(frozen["rung"], controller),
        seeds=charter.ANCHOR_SEEDS,
    )
    costs = {s: v["costs"] for s, v in run["scenarios"].items()}
    assert costs == frozen["anchor"]["scenarios"]


def test_a_frozen_zone_names_its_placement_and_its_exits_out_of_sample(
    ladder, tmp_path
):
    # The priced band (M5): placed on the placement seeds, every one of them held,
    # and counted again on J2's hash seeds for the commit, every scenario's own.
    from target_gym import charter, reference, scenarios
    from target_gym.registry import REGISTRY

    ladder.freeze("first_order", tmp_path, lambda: _priced_first_order(ladder))
    frozen = reference.load("first_order", tmp_path)
    placed = frozen["placement"]["x on u"]
    assert frozen["placed_on"] == list(ladder.PLACEMENT_SEEDS)
    assert placed["setpoint"] == frozen["law"]["setpoints"]["x on u"]
    assert placed["holds"] and placed["unheld"] == {}
    assert placed["left"][f"{placed['setpoint']:.6g}"] == 0
    weights = scenarios.weights(REGISTRY["first_order"])
    seeds = charter.j2_seeds(frozen["commit"], weights)
    assert frozen["exits"]["seeds"] == {s: list(v) for s, v in seeds.items()}
    assert frozen["exits"]["episodes"] == sum(len(v) for v in seeds.values())
