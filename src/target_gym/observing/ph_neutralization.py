"""pH neutralisation's observation-only MPC (v1 item 5), outside the task's
package so that no part hashes it (target_gym.observing).

The registry's planner (oracle.ph_model) fed the shared estimator's belief,
with the 2026-12-05 room probe's hedge and warm-up and the filter's invariant
walk of 2026-12-06 (tests/pc_gym/ph_neutralization/test_ph_observing_mpc.py).
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.oracles.controller import Oracle, TaskModel
from target_gym.pc_gym.ph_neutralization.env import (
    PHParams,
    steady_base_flow,
    steady_state_invariants,
)
from target_gym.pc_gym.ph_neutralization.oracle import PH_UNIT, ph_model, planner_pH


class Hedge:
    """The observation-only planner's hedge, pH: how much further inside the
    permit's low edge it keeps the discharge, set before each solve from the
    belief (``hedged``). A host value the solve reads as data, so a new hedge
    compiles nothing."""

    value: float = 0.0


def hedged_model(env, p, hedge: Hedge) -> TaskModel:
    """The registry's planner problem (ph_model) with the permit's limit
    reading the discharge hedge.value pH lower, so the plan keeps it that
    much further inside the low edge (and that much less inside the high edge,
    which the plan never nears); nothing else changes. The hedge rides in the
    step's data, after the registry's."""
    base = ph_model(env, p)

    def step(d, x, u, t):
        x1, cost, y, read, guards = base.step(d, x, u, t)
        return x1, cost, y - d["task"][-1] / PH_UNIT, read, guards

    def data(s):
        return (*base.data(s), jnp.asarray(hedge.value))

    return base._replace(step=step, data=data)


#: What the observation-only MPC's estimator tracks: both stages' invariants, the
#: buffer flow, the probes' true values and their history (the readings are late
#: and lagged), and the influent's acid strength.
OBSERVED_FIELDS = (
    "Wa", "Wb", "Wa_s1", "Wb_s1", "q2", "pH", "pH_s1", "sensor_history",
    "upset_levels[0]",
)  # fmt: skip
#: The discharge's and stage 1's probes (``env.get_obs``).
OBSERVED_CHANNELS = (0, 4)
#: A step beyond any episode: the belief's schedules never move.
_NEVER = 10**6
#: A walk a step on each invariant, about 5 % of their prior spread (Wa 1.9e-4,
#: Wb 3.4e-4): an allowance for the Gaussian filter's own error on fields the plant
#: leaves noise-free. Without it the filter trusted its model over the probes in
#: transients (a pH error of 0.15 at a stated 0.004); with it and the cubature
#: update the error stays within its stated spread (the shared estimator's
#: ``test_on_ph_a_valve_step_keeps_the_error_within_the_stated_spread``, 2026-11-28).
#: The size is the design plant's (``PHParams()``); a scenario walks by the same
#: allowance in pH (``invariant_walk``).
INVARIANT_ALLOWANCE = 1e-5


def titration_slope(params) -> float:
    """The discharge pH's slope in Wa (pH per M) at ``params``' operating point:
    the reset's set point at the nominal buffer, held by the steady base flow."""
    p = params
    q3 = steady_base_flow(p.setpoint_pH, p.q2_nominal, p)
    Wa, Wb = steady_state_invariants(q3, p.q2_nominal, p)
    return abs(float(jax.grad(planner_pH)(Wa, Wb, p)))


def invariant_walk(params) -> float:
    """The invariants' walk a step on ``params``: ``INVARIANT_ALLOWANCE`` on the
    design plant, and the same allowance in pH on any other, so in M it scales by
    the ratio of the titration's slopes. With the buffer gone the curve is about
    20 times steeper at the operating point, and 1e-5 M a step held the stated
    spread at 0.13 to 0.57 pH where the error was 0.01 to 0.08 (2026-12-06 room
    probe, buffer loss): a hedge of two spreads then pushed the plan up 1 pH."""
    return INVARIANT_ALLOWANCE * titration_slope(PHParams()) / titration_slope(params)


def observed(params) -> dict:
    """The estimator's options for pH (``estimation.Estimator``), at the
    scenario's ``params``: ``known`` writes the metered influent (obs 6) into the
    belief and holds every schedule the reset drew still, so the acid strength is
    the walking ``upset_levels[0]``; ``random_walk`` gives that walk the variance
    the scenario's upsets add over an episode, two of them, each uniform within
    ``acid_upset_size``, spread over its steps, and the four invariants the
    allowance for the filter's own error, the same in pH on every scenario
    (``invariant_walk``)."""
    p = params

    def known(state, obs):
        flow = obs[6] / p.q1
        return state.replace(
            flow_levels=jnp.full_like(state.flow_levels, flow),
            flow_times=jnp.full_like(state.flow_times, _NEVER),
            upset_times=jnp.full_like(state.upset_times, _NEVER),
        )

    steps = float(p.max_steps_in_episode)
    walk = math.sqrt(2.0 * float(p.acid_upset_size) ** 2 / 3.0 / steps)
    allowance = dict.fromkeys(("Wa", "Wb", "Wa_s1", "Wb_s1"), invariant_walk(p))
    return {"known": known, "random_walk": {"upset_levels[0]": walk, **allowance}}


#: The hedge's size in the belief's stated spreads (``observation_only_mpc``):
#: one-sided, about 2 % of plans' starts below their stated edge if the
#: spread were exact; the filter is overconfident early in a transient
#: (``INVARIANT_ALLOWANCE``), so 2 is a floor, not a margin.
HEDGE_Z = 2.0


class hedged:
    """``estimator`` (the shared ``Estimator``'s port: ``reset``, ``update``,
    ``std``) that sets ``hedge`` to ``z`` times the discharge pH's stated
    spread in each belief it returns, before the planner reads it."""

    def __init__(self, estimator, hedge: Hedge, z: float):
        self.estimator, self.hedge, self.z = estimator, hedge, float(z)

    def _read(self, belief):
        self.hedge.value = self.z * float(self.estimator.std(belief)["pH"])
        return belief

    def reset(self, obs):
        return self._read(self.estimator.reset(obs))

    def update(self, belief, action, obs):
        return self._read(self.estimator.update(belief, action, obs))

    def std(self, belief):
        return self.estimator.std(belief)


#: Steps the observation-only MPC holds the valves after a reset, 5 min: the
#: filter's first corrections diverge on a buffer-loss day (the buffer's prior
#: reaches below zero, where the titration is not the plant's) and it settled
#: 0.2 pH high at a stated 0.01, while the planner shut both valves to spend the
#: start's capacity and the discharge fell to pH 5.5 (validation seed 300,
#: 2026-12-05). Held, the plant stays where its reset established it while the
#: filter settles on steady readings: fifteen of the probes' 20 s of dead time
#: and lag.
WARM_UP_STEPS = 60


class WarmUp:
    """``planner`` (``step(obs, state)``) not asked for the first ``steps``
    calls after a reset: the valves stay where the observation shows them
    (obs 1 and 5, percent of each valve's span)."""

    def __init__(self, planner, steps: int):
        self.planner, self.steps, self.calls = planner, int(steps), 0

    def reset(self):
        self.calls = 0
        if callable(getattr(self.planner, "reset", None)):
            self.planner.reset()

    def step(self, obs, state):
        self.calls += 1
        if self.calls <= self.steps:
            return np.array([float(obs[1]) / 50.0 - 1.0, float(obs[5]) / 50.0 - 1.0])
        return self.planner.step(obs, state)


def observation_only_mpc(
    env, params, plan, z: float = HEDGE_Z, warm_up: int = WARM_UP_STEPS
):
    """The MPC on the true model that reads the observation only (v1 item 5), the
    line ``scripts/record_v1.py`` records: the registry's planner (``ph_model``)
    fed the shared estimator's belief (``estimation.ObservationOnly``), read
    through the two probes.
    ``params`` is the scenario's configuration, noise included, whose noise the
    estimator reads; ``plan`` the planner's (its noise zeroed, ``plan_params``),
    on which it plans and the estimator predicts. The update is the cubature
    one: the pH solve is a bisection, whose JAX derivative is zero, and secants
    along each axis leave the titration curve in transients.
    The plan hedges on the belief (2026-12-05 room probe): it keeps the
    discharge ``z`` stated spreads of its pH further inside the permit's low
    edge (``Hedge``), on top of the noise's back-off (K11), which was sized for
    the full-state planner. Planned as if exact, the belief rode the edge it
    was not at: 7 of 30 scored episodes left the permit (2026-11-28). ``z`` 0
    is that planner. It first holds the valves for ``warm_up`` steps
    (``WarmUp``, ``WARM_UP_STEPS``). A host policy: ``policy.reset()``, then
    ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    estimator = Estimator(
        env, params, OBSERVED_FIELDS, channels=OBSERVED_CHANNELS, model=plan,
        linearize="cubature", **observed(params),
    )  # fmt: skip
    hedge = Hedge()
    planner = Oracle(
        env, plan, "ph_neutralization", functools.partial(hedged_model, hedge=hedge)
    )
    return ObservationOnly(WarmUp(planner, warm_up), hedged(estimator, hedge, z))
