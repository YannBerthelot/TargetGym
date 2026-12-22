"""The oracle (the MPC slot) for the LDPE autoclave, on the shared solver.

Kept apart from the expert (``experts.py``) so that each has a fingerprint of
its own (``provenance.oracle_fingerprint``). The planner problem (version 6,
charter Amendment 3), run by ``target_gym.oracles.controller.Oracle``:

- model: the env's own step (``env.advance``: the initiator exact per
  substep, RK4 on the monomer and temperature), the initiator's clip removed
  and the move bounded (T1), the scenario's event as the state carries it,
  held over the plan (a later event is not seen);
- objective: the score's off-grade production (version 4: a step's design
  production whenever the zone is more than ``T_band`` off its setpoint) in
  expectation over the zone read to the thermocouple's resolution (``e_floor``),
  so smooth (T2): design production x [Phi((e - band) / e_floor) + Phi((-e -
  band) / e_floor)], least at the setpoint, steepest at the band's edges, the
  score's step as the resolution shrinks; and, flat as that is a few kelvin
  out, a step's design production a kelvin beyond the band; surrogate hinges,
  which K8's replay leaves for the env's own step;
- limit: the trip temperature on every visited state, elastic at the trip cost
  per kelvin (T3).

Version 6 (2026-12-06): the objective follows the score to kg of polymer.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from target_gym.oracles.controller import Oracle, TaskModel, raw_of
from target_gym.oracles.shooting import Hinge, Limit
from target_gym.pc_gym.unstable_cstr.env import advance, design_production, events
from target_gym.reward import trip_cost


def off_grade(e, p):
    """The score's off-grade production a step (kg) at the zone ``e`` kelvin off
    its setpoint, in expectation over the zone read to ``e_floor``: smooth, the
    planner's objective (T2)."""
    band, spread = p.T_band, p.e_floor
    lost = norm.cdf((e - band) / spread) + norm.cdf((-e - band) / spread)
    return design_production(p) * p.delta_t * lost


def autoclave_model(env, p) -> TaskModel:
    step_kg = float(design_production(p) * p.delta_t)

    def step(d, x, u, t):
        target, T_f, f, scale = d["task"]
        I_f = p.I_f_min + 0.5 * (u[0] + 1.0) * (p.I_f_max - p.I_f_min)  # T1
        y = advance(x, I_f, p, (T_f, f, scale), env.integration_method)
        # The hinges' arguments, the off-grade share and the zone's distance from
        # its setpoint; then the trip's T.
        share = off_grade(y[2] - target, p) / step_kg
        return y, 0.0, jnp.stack([share, y[2] - target, y[2]]), y[2:3], ()

    def data(s):
        _, T_f, f, scale = events(s, p, s.time * p.delta_t)
        return (s.target_T, T_f, f, scale)

    return TaskModel(
        nx=3, nu=1, step=step,
        state_x=lambda s: jnp.stack([s.I, s.M, s.T]),
        data=data,
        hold=lambda s: raw_of(s.I_f, p.I_f_min, p.I_f_max)[None],
        tracked=lambda s: jnp.stack([s.T]),
        resolution=(float(p.precision_floor),),
        # The score's off-grade step has no gradient: the plan pays its
        # expectation (``off_grade``) in its place, and K8's replay the env's.
        # That expectation is flat a few kelvin off the band, so the plan also
        # pays a step's design production a kelvin beyond the band: the further
        # off, the longer back to grade (a grade change starts 24 K away).
        hinges=(
            Hinge(weight=step_kg, surrogate=True),
            Hinge(
                weight=step_kg / float(p.e_floor), absolute=True,
                tol=float(p.T_band), surrogate=True,
            ),
        ),
        limits=(Limit(hi=float(p.T_trip), price=float(trip_cost(p))),),
        # G10: what an error of half the resolution costs the plan in one step.
        tie_budget=float(off_grade(0.5 * p.e_floor, p) - off_grade(0.0, p)),
    )  # fmt: skip


def make_unstable_cstr_mpc(env, params) -> Oracle:
    """Registry factory: the shared solver's oracle on ``autoclave_model``."""
    return Oracle(env, params, "unstable_cstr", autoclave_model)


#: What the observation-only MPC's estimator tracks: the reactor (the initiator
#: and the monomer hidden, the temperature read late through its thermocouple)
#: and the scenario's event sizes it does not know, the feed's warming carrying
#: the wander too.
FILTERED = (
    "I", "M", "T", "sensor_history", "event_size[1]", "event_size[2]",
    "event_size[3]",
)  # fmt: skip
#: The scenarios' events, which neither the filter's model nor the plan carries:
#: the controller does not know which upset the day brings, or when.
EVENTS = ("setpoint_step", "feed_T_step", "efficiency_drop", "feed_flow_step")
#: Seconds for "long ago" and "never", in float32's range.
_LONG_AGO, _NEVER = -1.0e9, 1.0e9
#: The wander's period in the model, s: still over any plan (it moves the feed
#: 1e-5 K over an episode), and a step count the env's int32 clock still wraps
#: (``wander_second``); a period of 0 divides by zero at the reset.
_STILL = 1.0e9


def without_events(p):
    """``p`` with no scheduled event and the feed's wander held still: the filter
    estimates both (``FILTERED``), and a plan holds them."""
    return p.replace(**dict.fromkeys(EVENTS, 0.0), feed_T_wander_period=_STILL)


def observed(params) -> dict:
    """The estimator's options at the scenario's ``params``
    (``estimation.Estimator``): ``known`` writes the setpoint (obs 2) and the
    initiator feed as it ran (obs 1) into the belief, the event present and
    lasting at the size the belief holds; ``random_walk`` walks each event's
    size by the scenario's size over the episode (variance size^2 spread over
    its steps, none where the day has no such event). The feed's wander, held
    still in the model, is read as part of the feed's warming, whose walk adds
    a variance reaching the wander's amplitude squared over a quarter of its
    period: the wander is a coherent drift, and a walk sized to its rate a step
    (or its phase walked) left the filter's temperature 0.44 K off at a stated
    0.11 on a normal day (validation seed 300, filter alone along the
    reference's episode); this one, 0.17 K at a stated 0.18 (2026-12-05)."""
    p = params
    steps = float(p.max_steps_in_episode)
    span = float(p.I_f_max - p.I_f_min)

    def known(state, obs):
        size = state.event_size.at[0].set(obs[2] - p.T_setpoint - state.grade)
        return state.replace(
            I_f=p.I_f_min + obs[1] / 100.0 * span,
            target_T=obs[2],
            event_at=jnp.full_like(state.event_at, _LONG_AGO),
            event_until=jnp.full_like(state.event_until, _NEVER),
            event_size=size,
        )

    walk = {
        f"event_size[{i}]": abs(float(size)) / math.sqrt(steps)
        for i, size in (
            (1, p.feed_T_step),
            (2, p.efficiency_drop),
            (3, p.feed_flow_step),
        )
    }
    period = float(p.feed_T_wander_period)
    quarter = 0.25 * period / float(p.delta_t)
    top = float(p.feed_T_wander) / math.sqrt(quarter) if period else 0.0
    walk["event_size[1]"] = math.hypot(walk["event_size[1]"], top)
    return {"known": known, "random_walk": walk}


def warm_up_steps(params) -> int:
    """One residence time, in steps: what the filter is given to settle while
    the pump holds (``WarmUp``)."""
    p = params
    return round(float(p.V) * float(p.rho) / float(p.feed_mass) / float(p.delta_t))


class WarmUp:
    """``planner`` (``step(obs, state)``) not asked for the first ``steps``
    calls after a reset: the initiator pump stays where the observation shows it
    (obs 1, percent of its span). Each reset holds its own plant's steady feed,
    which the filter's mean reset does not know: planned from that mean, the
    first moves under-fed the reactor out of the band within 13 s (2026-12-06)."""

    def __init__(self, planner, steps: int):
        self.planner, self.steps, self.calls = planner, int(steps), 0

    def reset(self):
        self.calls = 0
        if callable(getattr(self.planner, "reset", None)):
            self.planner.reset()

    def step(self, obs, state):
        self.calls += 1
        if self.calls <= self.steps:
            return np.array([float(obs[1]) / 50.0 - 1.0])
        return self.planner.step(obs, state)


def observation_only_mpc(env, params, plan):
    """The MPC that reads the observation only (v1 item 5), the line
    ``scripts/record_v1.py`` records: the registry's planner
    (``autoclave_model``) on ``plan`` with no event, fed the shared estimator's
    belief (``estimation.ObservationOnly``) through the zone thermocouple
    (channel 0), late and noisy as it reads, after the pump has held for one
    residence time (``WarmUp``). ``params`` is the scenario's configuration,
    whose noise the filter reads. A host policy: ``policy.reset()``, then
    ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    model = without_events(plan)
    estimator = Estimator(
        env, without_events(params), FILTERED, model=model, channels=(0,),
        **observed(params),
    )  # fmt: skip
    planner = WarmUp(make_unstable_cstr_mpc(env, model), warm_up_steps(params))
    return ObservationOnly(planner, estimator)


#: The reward terms the ceiling's solver keeps (``pc_gym.foresight``): none,
#: the off-grade term and the trip being steps; they are its margins.
CEILING_TERMS = ()

#: The ceiling's stretches (``foresight.solve``'s ``window``): 160 steps
#: planned, twice the horizon P = 80 of ``data/oracle_horizons``, the first 20
#: kept. The autoclave is open-loop unstable, so float32 rounding grows along a
#: plan; over the whole 1800 s episode it swamps the plan's gradient.
CEILING_WINDOW = (160, 20)


def _x(s):
    return jnp.stack([s.I, s.M, s.T])


def _put(s, x):
    return s.replace(I=x[0], M=x[1], T=x[2])


#: The ceiling's replay (``foresight.TrackingPolicy``): its plan held on its
#: path by the reactor temperature, entry 2 of (I, M, T). The plant is open-
#: loop unstable, so the benchmark's batched float32 rounding, a bit off the
#: planner's, would otherwise grow along the plan.
CEILING_FEEDBACK = (_x, _put, 2)


def ceiling_margins(state, p):
    """The ceiling's margins (``pc_gym.foresight``), in tenths of a kelvin backed
    off one tenth: the band's two edges and the trip temperature. The price is a
    step's design production, what leaving the band costs (as cstr's)."""
    off = state.T - state.target_T
    edges = jnp.stack([p.T_band - off, p.T_band + off, p.T_trip - state.T])
    return edges / 0.1 - 1.0, design_production(p) * p.delta_t
