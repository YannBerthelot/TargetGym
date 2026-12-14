"""A re-plan against the plan in force (2026-12-08), written before the code.

Contract (the owner's ruling of 2026-12-08 on the seed-202 trace, notes
glass-seed202-trace-2026-12-08.md): handed the rest of the plan in force (``rival``,
its valve and levers per step), ``solve`` scores it on the same state, by the same bill
and the same rows as its own plan. The new plan stands unless the plan in force loses
no glass and costs no more. When the new plan itself loses glass, the plan in force
goes on, as before (test_glass_oracle's cold-bath test). On pull_up seed 202 the old
rule kept a plan for 52 h whose replay already showed the fining under the mark,
because each new plan missed a limit row by about 1e-3.
"""

import jax
import numpy as np
import pytest

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import oracle as O
from target_gym.glass_furnace import physical as P
from target_gym.registry import REGISTRY

SPEC = REGISTRY["glass_furnace"]
# Each test compiles the 2D plant's rollout, and the solves its Jacobian.
pytestmark = pytest.mark.medium
KEPT = "the plan in force kept"
SPREAD = np.full(1, 0.002)  # a priced mark, as the planners without foresight have


def _episode(**kw):
    env = SPEC.make_env()
    p = SPEC.make_test_params(max_steps_in_episode=180, **kw)
    reset, keys = O.episode_keys(5, 180)
    _, state = env.reset_env(reset, p)
    return env, p, state, keys


def _lowest_fining(env, p, state, keys, valve, levers):
    """The fining share's lowest over a plan played through ``env.step_env`` and its
    last step held ``TAIL_HOURS`` past it on the walks' mean path, as a solve weighs
    it: the fining answers the valve over its dead time (11.8 h), so a lowered plan
    shows its loss in the tail."""
    step = jax.jit(env.step_env)

    def act(t, n):
        lv = (None, None, None) if levers is None else levers[min(t, n - 1)]
        u = valve[min(t, n - 1)]
        return E.to_action(u, p, boost=lv[0] or 0.0, tilt=lv[1], cullet=lv[2])

    low, n = np.inf, len(keys)
    for t in range(n):
        _, state, _, _, _ = step(keys[t], state, act(t, n), p)
        low = min(low, float(P.sensors(state.plant, p.grid, p.plant)["fining"]))
    tail = p.replace(walk_sd=(0.0,) * len(E.WALKS))
    n_tail = int(round(O.TAIL_HOURS * 3600.0 / float(p.delta_t)))
    for k in jax.random.split(jax.random.PRNGKey(0), n_tail):
        _, state, _, _, _ = step(k, state, act(n - 1, n), tail)
        low = min(low, float(P.sensors(state.plant, p.grid, p.plant)["fining"]))
    return low


@pytest.mark.parametrize("levers", [False, True])
def test_a_plan_in_force_that_goes_under_the_mark_gives_way(levers):
    # Six hours on 2 h knots. The plan in force holds the valve at its minimum: played
    # and held past the episode, its fining goes under the mark (the premise). The
    # fining moves over days, so from the design state (0.586) the valve's minimum
    # reaches only 0.52 in those 30 h: the mark is set at 0.55 here (ours). The new
    # plan keeps it, so it stands.
    env, p, state, keys = _episode(fining_pass=0.55)
    best = O.solve(env, p, state, keys, 60, fining_spread=SPREAD, levers=levers)
    lowered = np.full_like(np.asarray(best.valve), float(p.fuel_min))
    path = np.asarray(best.levers) if levers else None
    assert _lowest_fining(env, p, state, keys, lowered, path) < p.fining_pass
    plan = O.solve(
        env, p, state, keys, 60, fining_spread=SPREAD, levers=levers,
        rival=(lowered, path),
    )  # fmt: skip
    assert plan.how != KEPT and plan.lost_steps == 0
    kept = np.asarray(plan.levers) if levers else None
    assert _lowest_fining(env, p, state, keys, plan.valve, kept) >= p.fining_pass


def test_a_plan_in_force_that_keeps_the_glass_for_less_goes_on():
    # The new solve is left no iteration from a start 0.03 kg/s over the solve's own
    # plan: it keeps the glass at a dearer bill (the premise). The plan in force is
    # the solve's own plan, so it goes on, played and costed as it was made.
    env, p, state, keys = _episode()
    best = O.solve(env, p, state, keys, 60, fining_spread=SPREAD)
    dear = O.solve(
        env, p, state, keys, 60, fining_spread=SPREAD, start=best.knots + 0.03,
        max_iter=0,
    )  # fmt: skip
    assert dear.lost_steps == 0 and dear.cost > best.cost
    plan = O.solve(
        env, p, state, keys, 60, fining_spread=SPREAD, start=best.knots + 0.03,
        max_iter=0, rival=(best.valve, None),
    )  # fmt: skip
    assert plan.how == KEPT
    np.testing.assert_array_equal(plan.valve, best.valve)
    assert plan.cost == pytest.approx(best.cost, rel=1e-6)
    assert plan.lost_steps == 0
