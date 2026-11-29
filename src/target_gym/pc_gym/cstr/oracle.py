"""The ceiling's pieces for the CSTR task (``pc_gym.foresight``).

Kept apart from the expert (``experts.py``) so that each has a fingerprint of
its own (``provenance.oracle_fingerprint``). Version 8 ships no oracle on the
shared solver: the planner model of versions 5 to 7 moved one valve to track a
setpoint, one for two moves and the production score is not written, and
0.8.0 does not need it (owner, 2026-11-24; registry, ``baselines_note``).
"""

import math

import jax.numpy as jnp

#: The reward terms the ceiling's solver keeps (``pc_gym.foresight``): the
#: smooth one. The band and the trip are steps, so they are margins.
CEILING_TERMS = ("lost_production",)


def ceiling_margins(state, p):
    """The ceiling's margins (``pc_gym.foresight``), in tenths of a kelvin (the
    thermometry's resolution) backed off one tenth: the band's two edges and
    the interlock's temperature. The price is a step's product, what leaving
    the band costs: priced at the trip's cost, 960 times steeper, L-BFGS-B
    stalled against the wall (measured 2026-11-23)."""
    off = state.T - state.target_T
    edges = [p.T_band - off, p.T_band + off, p.T_trip - state.T]
    return jnp.stack([e / p.e_floor - 1.0 for e in edges]), 1.0


# -- The observation-only MPC (v1 item 5, as the owner read it on 2026-11-28) -----

#: What the filter estimates (``estimation.Estimator``): the reactant, which no
#: analyser reads [REALITY.md]; the two temperatures and their instruments'
#: history, the thermowell's lag and the jacket outlet's 2 min; the two hidden
#: upsets, the activity lost (``event_size[1]``) and the feed's rise in reactant
#: (``event_size[3]``), each held by the filter's model as a step that has already
#: happened (``_known``), so a scheduled upset is never foreseen; and the feed's
#: temperature, through its day's phase (``feed_phase``), which the model holds
#: still over a plan. Left out, its error lands on the activity: on S1's 40 % loss
#: the filter then held 48 % lost, eight of its stated spreads off.
FILTERED = (
    "C_a", "T", "T_j", "sensor_history", "event_size[1]", "event_size[3]",
    "feed_phase",
)  # fmt: skip
#: The scenarios' own events, which neither the filter's model nor the plan's
#: carries: the controller does not know which upset the day brings, or when.
EVENTS = ("setpoint_step", "k0_drop", "k0_decay", "feed_rise", "cooling_loss")
#: Minutes for "far in the past" and "never": an event that started long ago and
#: does not end, in float32's range at the episode's minutes.
_LONG_AGO, _NEVER = -1.0e9, 1.0e9


def random_walks(p) -> dict:
    """Each disturbance's random walk, a step: the mean rate of what moves it. The
    activity loses S1's 40 % over its 90 min decay [S1, Fig. 3; p. 6]; the feed's
    reactant rises 10 % (scenarios.py) at once, which the reactor shows over one
    residence time; the feed's temperature follows the room through its day [S1,
    Tables 3, 4], a turn of its phase in ``feed_T_period``, which the filter's model
    holds still (``without_events``)."""
    dt = float(p.delta_t)
    residence = float(p.V) / float(p.q)
    return {
        "event_size[1]": 0.4 * dt / 90.0,
        "event_size[3]": 0.1 * dt / residence,
        "feed_phase": 2.0 * math.pi * dt / float(p.feed_T_period),
    }


def _known(p):
    """What the controller reads exactly, written into the filter's mean before
    each correction: the two flows as they ran and the setpoint (``get_obs``), held
    over the plan; and the cooling water's failure, which its flow meter shows as
    no flow at all, read as lasting the plan."""
    span_w, span_q = p.Fw_max - p.Fw_min, p.q_max - p.q_min

    def known(state, obs):
        failed = obs[2] < -1.0  # below the valve's closed position: no flow
        size = state.event_size
        size = size.at[0].set(obs[4] - p.T_setpoint).at[2].set(0.0)
        size = size.at[4].set(jnp.where(failed, 3.0 * _NEVER, 0.0))
        return state.replace(
            F_w=p.Fw_min + obs[2] / 100.0 * span_w,
            q=p.q_min + obs[3] / 100.0 * span_q,
            target_T=obs[4],
            event_at=jnp.full_like(state.event_at, _LONG_AGO),
            event_until=jnp.full_like(state.event_until, _NEVER),
            event_size=size,
        )  # fmt: skip

    return known


def without_events(p):
    """``p`` with no scheduled event and the feed's temperature held still: the
    filter estimates it (``FILTERED``), and a plan holds it."""
    return p.replace(**dict.fromkeys(EVENTS, 0.0), feed_T_period=0.0)


class ProductionMPC:
    """A receding-horizon MPC on the env's own step from a given state, the
    ceiling's problem without its foresight (``pc_gym.foresight``): over
    ``horizon`` steps of moves held ``block`` steps each, the lost production
    (``CEILING_TERMS``) plus ``rho`` times the ceiling's margins' charge
    (``ceiling_margins``: the band's edges and the interlock, backed off the
    probe's resolution), by L-BFGS-B in the moves' box, warm started on the last
    plan. ``step(obs, state)`` plans from ``state`` and returns the first move.

    ``water_top`` is the highest water the plan's later moves open the valve to,
    raw: by default the valve's set point, ``valve_rest`` [S13, p. 438]. The move
    it applies now may open it fully, so the plan settles where the valve keeps
    the rest in reserve, as valve position control does, and spends it only to
    correct (constraint tightening). With the water at its limit only the feed is
    left, and a feed cut heats the reactor first: on the normal day of seed 205 a
    plan at the limit drifted out of the band with the feed's warming day and
    found no move back for hours. A cap on every move put it in the same corner
    at 95 %."""

    def __init__(
        self, env, plan, horizon=None, block=4, rho=100.0, maxiter=200, backoff=None,
        water_top=None,
    ):  # fmt: skip
        import jax

        p = plan.replace(continuing=False)
        if horizon is None:  # the ladder row's window: twice 0.99 residence times
            window = math.ceil(2 * 0.99 * float(p.V) / float(p.q) / float(p.delta_t))
            horizon = block * math.ceil(window / block)
        self.env, self.plan, self.block = env, p, block
        top = 2.0 * float(p.valve_rest) - 1.0 if water_top is None else water_top
        self.knots, self.maxiter = horizon // block, maxiter
        later = [(-1.0, float(top)), (-1.0, 1.0)]
        self.bounds = [(-1.0, 1.0), (-1.0, 1.0)] + later * (self.knots - 1)
        key = jax.random.PRNGKey(0)  # the plan's params draw no noise
        back = float(p.e_floor) if backoff is None else float(backoff)

        def margins(s):
            """The band's two edges and the interlock, ``back`` inside each, in
            tenths of a kelvin: ``ceiling_margins`` at ``back = e_floor``."""
            off = s.T - s.target_T
            edges = jnp.stack([p.T_band - off, p.T_band + off, p.T_trip - s.T])
            return (edges - back) / p.e_floor

        def rollout(z, s0):
            def f(s, a):
                s1 = env.step_env(key, s, a, p)[1]
                s1 = jax.tree_util.tree_map(lambda x, y: x.astype(y.dtype), s1, s)
                terms = env.reward_terms(s1, p)
                lost = sum(terms[t] for t in CEILING_TERMS)
                return s1, (lost, sum(terms.values()), margins(s1))

            return jax.lax.scan(f, s0, jnp.repeat(z, block, axis=0))[1]

        def objective(z, s0):
            lost, _, m = rollout(z, s0)
            return jnp.sum(lost) + rho * jnp.sum(jnp.minimum(m, 0.0) ** 2)

        self._value_and_grad = jax.jit(jax.value_and_grad(objective))
        self.reset()

    def reset(self):
        self.z, self.solves = None, []

    def step(self, obs, state):
        import numpy as np
        from scipy.optimize import minimize

        if self.z is None:  # the valves where the observation shows them
            held = np.array([obs[2] / 50.0 - 1.0, obs[3] / 50.0 - 1.0], float)
            low, high = np.reshape(self.bounds, (self.knots, 2, 2)).transpose(2, 0, 1)
            self.z = np.clip(np.tile(held, (self.knots, 1)), low, high)
        shape = self.z.shape
        scale = max(float(self._value_and_grad(jnp.asarray(self.z, jnp.float32),
                                               state)[0]), 1.0)  # fmt: skip

        def fun(flat):
            v, g = self._value_and_grad(
                jnp.asarray(flat.reshape(shape), jnp.float32), state
            )
            return float(v) / scale, np.asarray(g, float).ravel() / scale

        res = minimize(
            fun, self.z.ravel(), jac=True, method="L-BFGS-B",
            bounds=self.bounds,
            options=dict(maxiter=self.maxiter, ftol=1e-10, gtol=1e-8, maxcor=30),
        )  # fmt: skip
        z = res.x.reshape(shape)
        self.solves.append((int(res.status), int(res.nit)))
        # The next solve starts on this plan one step on.
        steps = np.repeat(z, self.block, axis=0)
        low, high = np.reshape(self.bounds, (self.knots, 2, 2)).transpose(2, 0, 1)
        shifted = np.concatenate([steps[1:], steps[-1:]])[:: self.block]
        self.z = np.clip(shifted, low, high)
        return z[0]


def observation_only_mpc(env, params, plan, **kwargs):
    """The MPC on the observation (v1 item 5, as the owner read it on 2026-11-28),
    the line ``scripts/record_v1.py`` records: :class:`ProductionMPC` on ``plan``,
    the planner's params, fed the shared estimator's belief in place of the true
    state (``estimation.ObservationOnly``). Neither the filter nor the plan knows
    the scenario's event (``without_events``): the filter reads the disturbances
    the observation shows (``FILTERED``, ``random_walks``). ``params`` is the run's
    own configuration, noise included, which the filter reads its noise from. A
    host policy: ``policy.reset()``, then ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    model = without_events(plan)
    estimator = Estimator(
        env, without_events(params), FILTERED, model=model, channels=(0, 1),
        random_walk=random_walks(plan), known=_known(plan),
    )  # fmt: skip
    return ObservationOnly(ProductionMPC(env, model, **kwargs), estimator)
