"""The MPC slot for the overhead crane, on the shared solver, and the
observation-only MPC of v1 item 5.

The planner problem, run by ``target_gym.oracles.controller.Oracle``:

- model: the env's own plant (``env.advance``: the drive's speed loop and the
  pendulum, RK4), the drive's ramp planned by rate (``oracles.rates``): each
  move is the reference's slope, in [-1, 1] of the ramp, so no clip binds;
- objective: the score charges a step of crane time while the load is not
  landed, an indicator with no gradient. The plan pays a surrogate in its
  place, which K8's replay leaves out: the trolley's distance from the spot
  past a quarter of the band, the swing's squared amplitude past a quarter of
  the band's, and the trolley's speed past half the speed band, each priced
  one step of crane time per band. Summed over a move it is about the time the
  load spends off the spot, so the plan lands the load as soon as it can and
  keeps it there;
- limits: the hook's offset within the trip distance and the trolley within
  its end stops, elastic at the trip's cost per centimetre.
"""

from __future__ import annotations

import jax.numpy as jnp

from target_gym.oracles.controller import Oracle, TaskModel
from target_gym.oracles.rates import RateLimit
from target_gym.oracles.shooting import Hinge, Limit
from target_gym.overhead_crane.env import advance, plant, step_price
from target_gym.reward import trip_cost


def crane_model(env, p) -> TaskModel:
    rate = RateLimit.of(env, p)
    price, trip = float(step_price(p)), float(trip_cost(p))
    band, speed_band = float(p.band), float(p.speed_band)

    def step(d, x, u, t):
        target, L = d["task"]
        held = rate.reached(x[5:], u)
        y = advance(x[:5], p.v_max * x[5], p.v_max * held[0], L, p)
        hook = L * jnp.sin(y[3])
        swing = (hook**2 + (L * jnp.cos(y[3]) * y[4]) ** 2 * L / p.g)
        out = jnp.stack([y[0] - target, swing, y[1], hook, y[0]])
        cost = jnp.zeros((), x.dtype)
        return jnp.concatenate([y, held]), cost, out, (y[0] + hook)[None], ()

    return TaskModel(
        nx=6, nu=1, step=step,
        state_x=lambda s: jnp.concatenate([plant(s), s.actuator_held]),
        data=lambda s: (s.target, s.L),
        hold=lambda s: jnp.zeros(1, s.actuator_held.dtype),
        action=lambda s, u: rate.command(s.actuator_held, u),
        move_rows=lambda x, u, steps: rate.rows(x[5:], u, steps),
        tracked=lambda s: jnp.stack([s.x + s.L * jnp.sin(s.theta)]),
        resolution=(0.012,),  # the laser's [S08]
        hinges=(
            Hinge(weight=price / band, absolute=True, tol=band / 4, surrogate=True),
            Hinge(weight=price / band**2, tol=(band / 4) ** 2, surrogate=True),
            Hinge(
                weight=price / speed_band, absolute=True, tol=speed_band / 2,
                surrogate=True,
            ),
        ),
        limits=(
            Limit(-float(p.trip_distance), float(p.trip_distance), trip / 0.01),
            Limit(float(p.rail[0]), float(p.rail[1]), trip / 0.01),
        ),
        tie_budget=0.1 * price,
    )  # fmt: skip


def make_overhead_crane_mpc(env, params) -> Oracle:
    """Registry factory: the shared solver's oracle on ``crane_model``."""
    return Oracle(env, params, "overhead_crane", crane_model)


#: What the observation-only MPC's estimator tracks: the plant's five states.
#: The rope and the target are read exactly (``known``); the drive's reference
#: follows from the actions, which the filter's model steps.
OBSERVED_FIELDS = ("x", "v", "a", "theta", "omega")
#: The position laser, the drive's speed and the camera's angle.
OBSERVED_CHANNELS = (0, 1, 3)


def _known(state, obs):
    return state.replace(L=obs[2], target=obs[4])


def observation_only_mpc(env, params, plan):
    """The MPC on the true model that reads the observation only (v1 item 5):
    the shared solver fed the shared estimator's belief. ``params`` is the
    scenario's configuration, noise included; ``plan`` the planner's, noise
    zeroed, on which it plans and the estimator predicts. A host policy:
    ``policy.reset()``, then ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    estimator = Estimator(
        env, params, OBSERVED_FIELDS, channels=OBSERVED_CHANNELS, model=plan,
        known=_known,
    )  # fmt: skip
    return ObservationOnly(make_overhead_crane_mpc(env, plan), estimator)
