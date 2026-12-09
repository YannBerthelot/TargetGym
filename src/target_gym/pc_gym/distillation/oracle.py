"""The oracle (the MPC slot) for the distillation task, on the shared solver.

Kept apart from the expert (``experts.py``) so that each has a fingerprint of
its own (``provenance.oracle_fingerprint``). The planner problem, by the
smoothing protocol's inventory (docs/proposals/oracle-smoothing-protocol.md),
run by ``target_gym.oracles.controller.Oracle``:

- model: the env's own ``compute_velocity`` and integrator on all 41 stage
  compositions and the 39 tray flows, with the raw moves' clips removed and
  the moves bounded instead (T1); the feed's rate and composition as the
  state's schedule has them in force at the solve, held over the plan
  (certainty equivalence, as the four-tank holds its outlet): a feed step
  not yet come, or its return, is not in the plan;
- objective: the reward's smooth terms on the state reached, the boilup, the
  light key lost to the bottoms and the distillate's give-away (the purity
  over its spec, smooth through it), in kmol of boilup (T2);
- limits: each product inside its zone, ``yD >= yD_spec`` and ``xB <=
  xB_spec``, on every visited state, in the analysers' resolution, elastic at
  one kmol a step of that product off spec, the distillate at its downgrade
  and the bottoms at their second pass (T3). Inside them ``off_spec`` and
  ``reprocess`` charge nothing, so the plan pays only the smooth terms; K8's
  replay charges the rest if a plan leaves. And the distillate inside the
  range ``flows`` clips it to, D_min <= V - L <= D_max (T3, not a dropped
  guard): unclipped, a plan drew D = 1.39 kmol/min, a negative bottoms that
  the light-key term counted as a gain.
  Elastic at a step's worst cost per kmol/min, which no breach recovers;
- dropped guard (T4): the compositions' clip to [0, 1], which guards the
  integrator only; the bottoms' clip follows D's range.

No resting target: two moves and two priced outputs at a steady state (G12).
Its horizon is the protocol's on the current column
(``data/oracle_horizons/distillation.json``). No noise drives the column, so
its limits carry no K11 back-off (``data/oracle_widths/distillation.json``).
"""

import dataclasses

import jax.numpy as jnp
from jax.scipy.special import ndtr
from jax.tree_util import Partial as partial

from target_gym.integration import integrate_dynamics
from target_gym.oracles.controller import Oracle, TaskModel, raw_of
from target_gym.oracles.shooting import Hinge, Limit
from target_gym.pc_gym.distillation.env import N_STAGES, compute_velocity


def feed_in_force(s, p):
    """The feed's rate and composition the plant's next step runs on, as
    ``compute_next_state`` reads them off the state's schedule."""
    t_next = s.time + 1
    feed_on = (t_next > s.feed_step_at) & (t_next <= s.feed_until)
    zF_on = (t_next > s.zF_step_at) & (t_next <= s.zF_until)
    F = p.F * (1.0 + s.feed_size * s.feed_sign * feed_on)
    zF = p.zF_nominal + s.zF_size * s.zF_sign * zF_on
    return jnp.stack([F, zF])


def distillation_model(env, p, spread=None) -> TaskModel:
    """The planner problem. ``spread()``, if given, is read at each solve: the
    belief's standard deviation of each product, ``[top, bottom]`` in mole
    fraction, for the MPC that reads the observation only. Its plan then pays
    each product's off spec as the score charges it, the whole flow at the
    off-spec price, times the belief's chance that the product is off spec
    there (a surrogate hinge: the env charges a breach of any size, which has
    no gradient, and K8's replay leaves it out). None by default: the
    full-state oracle, which knows the state, on its limits alone."""
    # T1: no clip on D, so none on the bottoms either; the guards check both.
    free = p.replace(D_min=-jnp.inf, D_max=jnp.inf)
    # kmol of boilup per kmol off spec: the distillate sold a grade down, the
    # bottoms run through again (DistillationParams, "Score").
    top_price, bottom_price = p.downgrade_price, p.reprocess_price

    def data(s):
        sd = jnp.ones(2) if spread is None else jnp.asarray(spread())
        return jnp.concatenate([feed_in_force(s, p), sd.astype(s.x.dtype)])

    def step(d, x, u, t):
        F, zF, sd_top, sd_bottom = d["task"]
        L = p.L_min + 0.5 * (u[0] + 1.0) * (p.L_max - p.L_min)
        V = p.V_min + 0.5 * (u[1] + 1.0) * (p.V_max - p.V_min)
        x1, _ = integrate_dynamics(
            positions=x, delta_t=p.delta_t, method=env.integration_method,
            compute_velocity=partial(
                compute_velocity, action=(L, V), zF=zF, params=free, F=F
            ),
        )  # fmt: skip
        D = V - L
        B = F - D
        xB, yD = x1[0], x1[N_STAGES - 1]
        cost = (
            p.boilup_price * V + p.recovery_price * B * xB
            + p.recovery_price * D * (yD - p.yD_spec) / p.yD_spec
        ) * p.delta_t  # fmt: skip
        y = jnp.stack([yD / p.e_floor_top, xB / p.e_floor_bottom, D])
        if spread is not None:
            chance = jnp.stack(
                [D * ndtr((p.yD_spec - yD) / sd_top),
                 B * ndtr((xB - p.xB_spec) / sd_bottom)]
            )  # fmt: skip
            y = jnp.concatenate([chance, y])
        comps = x1[:N_STAGES]
        guards = jnp.concatenate([comps, 1.0 - comps])
        return x1, cost, y, jnp.stack([yD, xB]), guards

    price = float(bottom_price * p.delta_t)
    # A step's worst cost: full boilup, and the whole feed at its highest rate
    # both off spec and lost as light key. No breach of D's range gains more.
    F_max = p.F * (1.0 + p.feed_step)
    worst = (
        p.boilup_price * p.V_max
        + (p.downgrade_price + p.reprocess_price + p.recovery_price) * F_max
    ) * p.delta_t
    return TaskModel(
        nx=2 * N_STAGES - 2, nu=2, step=step,
        state_x=lambda s: jnp.concatenate([s.x, s.liquid]),
        data=data,
        hold=lambda s: jnp.stack(
            [raw_of(s.L, p.L_min, p.L_max), raw_of(s.V, p.V_min, p.V_max)]
        ),
        tracked=lambda s: jnp.stack([s.x[-1], s.x[0]]),
        resolution=(float(p.e_floor_top), float(p.e_floor_bottom)),
        hinges=(
            ()
            if spread is None
            else (
                Hinge(float(top_price * p.delta_t), surrogate=True),
                Hinge(float(bottom_price * p.delta_t), surrogate=True),
            )
        ),
        limits=(
            Limit(float(p.yD_spec / p.e_floor_top), jnp.inf, float(top_price * p.delta_t)),
            Limit(-jnp.inf, float(p.xB_spec / p.e_floor_bottom), price),
            Limit(float(p.D_min), float(p.D_max), float(worst)),
        ),
        # G10: half the bottoms analyser's resolution of light key lost for one
        # step at the nominal bottoms, F - D = 0.5 kmol/min, in kmol of boilup.
        tie_budget=float(
            p.recovery_price * 0.5 * p.F * 0.5 * p.e_floor_bottom * p.delta_t
        ),
    )  # fmt: skip


def make_distillation_mpc(env, params) -> Oracle:
    """Registry factory: the shared solver's oracle on ``distillation_model``."""
    return Oracle(env, params, "distillation", distillation_model)


#: The reward terms the ceiling's solver keeps (``pc_gym.foresight``): the
#: boilup, the light key lost and the distillate's give-away; ``off_spec`` and
#: ``reprocess`` are the margins.
CEILING_TERMS = ("boilup", "light_lost", "give_away")


def ceiling_margins(state, p):
    """The ceiling's margins (``pc_gym.foresight``): each product inside its
    zone, where ``off_spec`` charges nothing (``yD >= yD_spec``, ``xB <=
    xB_spec``), in the analyser's resolution (``e_floor_top``,
    ``e_floor_bottom``), backed off a hundredth of it; the price is the
    reprocessing of one kmol, which only weights the solver's penalty (the
    replayed cost is the env's): at the distillate's dearer downgrade the
    wall is too stiff for the float32 line search, which then stalls at its
    start."""
    top = (state.x[-1] - p.yD_spec) / p.e_floor_top
    bottom = (p.xB_spec - state.x[0]) / p.e_floor_bottom
    return jnp.stack([top, bottom]) - 0.01, p.reprocess_price * p.delta_t


# -- The MPC on the observation (v1 item 5) ------------------------------------

#: What the observation-only MPC's estimator tracks: the column's memory (all 41
#: compositions and the 39 tray flows, of which the analysers and the tray
#: thermocouple see three), the analysers' late readings, and the feed
#: composition, which no analyser reads (PHYSICS.md, observation table).
OBSERVED_FIELDS = ("x", "liquid", "sensor_history", "zF_size")
#: The two product analysers and the stage-15 tray temperature (``get_obs``).
OBSERVED_CHANNELS = (0, 1, 6)


def _feed_as_seen(state):
    """``state`` with its feed's schedule replaced by the feed in force now, on
    for good: the rate at ``feed_size`` over the nominal, the composition at
    ``zF_size`` over it, which the filter estimates. The episode's own steps,
    their minutes and signs, are what no controller knows."""
    now = jnp.asarray(-1, jnp.asarray(state.feed_step_at).dtype)
    never = jnp.asarray(2**30, jnp.asarray(state.feed_until).dtype)

    def zero(v):
        return jnp.zeros_like(jnp.asarray(v, jnp.float32))

    def one(v):
        return jnp.ones_like(jnp.asarray(v, jnp.float32))

    return state.replace(
        feed_step_at=now, feed_until=never, feed_sign=one(state.feed_sign),
        feed_size=zero(state.feed_size), zF_step_at=now, zF_until=never,
        zF_sign=one(state.zF_sign), zF_size=zero(state.zF_size),
    )  # fmt: skip


def _column_as_seen(env):
    """The column as its estimator models it (``_feed_as_seen``): its reset is
    the plant's, the design point at rest on the design feed, with the feed's
    schedule replaced; its step, observation and instruments are the plant's."""

    class ColumnAsSeen(type(env)):
        # The same instruments, each stage counted from the reboiler: the
        # estimator names a reading's element by a non-negative index.
        readings = tuple(
            (
                dataclasses.replace(r, index=r.index % N_STAGES)
                if getattr(r, "index", None) is not None
                else r
            )
            for r in type(env).readings
        )

        def reset_env(self, key, params=None):
            obs, state = super().reset_env(key, params)
            return obs, _feed_as_seen(state)

    seen = ColumnAsSeen.__new__(ColumnAsSeen)
    seen.__dict__.update(vars(env))
    return seen


def _known(params):
    """What the controller reads exactly: the feed rate, metered (FC 1 [D4, p.
    5], obs 7), each minute's with that minute's readings."""
    F0 = float(params.F)

    def known(state, obs):
        size = jnp.asarray(obs[7] / F0 - 1.0, jnp.asarray(state.feed_size).dtype)
        return state.replace(feed_size=size)

    return known


def composition_walk(params) -> float:
    """The feed composition's random walk, per step, that the filter allows: the
    sourced step [D1, Fig. 18], ``DistillationParams.zF_step``, once in an
    episode, spread over its steps. The same in every scenario, since no
    controller is told which one it runs in."""
    step = float(type(params)().zF_step)
    return step / float(params.max_steps_in_episode) ** 0.5


def _metered(Estimator, known):
    """The shared filter, stepping each minute on the feed the meter reports
    for it. The meter's reading comes with the minute's analyser readings, so
    the filter's model runs the minute on it, as the plant did, rather than on
    the minute before's: a feed-rate step then costs the belief nothing."""

    class Metered(Estimator):
        def update(self, belief, action, obs):
            seen = type(belief)(known(belief.state, obs), belief.cov)
            return super().update(seen, action, obs)

    return Metered


class Hedged:
    """The observation-only MPC: ``ObservationOnly`` on the column's planner,
    which pays each product's off spec on the belief's stated spread of it,
    read at every solve (``distillation_model``)."""

    def __init__(self, env, params, plan):
        from target_gym.estimation import Estimator, ObservationOnly

        self.estimator = _metered(Estimator, _known(params))(
            _column_as_seen(env), params, OBSERVED_FIELDS,
            channels=OBSERVED_CHANNELS, known=_known(params), model=plan,
            random_walk={"zF_size": composition_walk(params)},
        )  # fmt: skip
        self.oracle = Oracle(
            env, plan, "distillation",
            lambda e, p: distillation_model(e, p, spread=self.spread),
        )  # fmt: skip
        self._policy = ObservationOnly(self.oracle, self.estimator)

    @property
    def belief(self):
        return self._policy.belief

    def spread(self):
        """``[top, bottom]``: the belief's standard deviation of each product."""
        std = self.estimator.std(self.belief)["x"]
        return jnp.stack([std[-1], std[0]])

    def reset(self):
        self._policy.reset()

    def __call__(self, obs):
        return self._policy(obs)


def observation_only_mpc(env, params, plan):
    """The MPC on the true model that reads the observation only (v1 item 5),
    the line ``scripts/record_v1.py`` records: the column's planner fed the
    shared estimator's belief (``estimation.ObservationOnly``), paying each
    product's off spec at the score's price times the belief's chance of it
    (``Hedged``). The feed rate is the meter's; the feed composition is
    estimated from the tray temperature and the analysers. ``params`` is the
    scenario's configuration, noise included, whose noise the estimator reads;
    ``plan`` the planner's (its noise zeroed, ``plan_params``), on which it
    plans and the estimator predicts. A host policy: ``policy.reset()``, then
    ``policy(obs)``."""
    return Hedged(env, params, plan)
