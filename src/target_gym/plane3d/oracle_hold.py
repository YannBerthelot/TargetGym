"""The observation-only MPC of ``plane3d_racetrack`` (v1 item 5).

It plans two set points of the expert's own loops (owner, 2026-12-05: "Counts,
documented as such"), so its saving is a lower bound on what full control of
the thrust, pitch and bank demands could reach:

- the speed the expert holds, up to ``SPEED_SPAN`` of CAS under the assigned
  speed, and how far outside the pattern it flies, up to ``OFFSET_SPAN``, on
  concentric turns (:func:`shaped`), the two places the hold's room is;
- the model is the closed loop, the expert on the shaped observation and the
  plant's own physics on the planner's params (the turbulence zeroed, so the
  gust decays from the believed one); a step is charged what the env charges
  it plus the flight energy it spends, the store the evaluation charges across
  the window (``hold.stored_value``), so a plan never cashes the aircraft's
  speed and height in as free fuel;
- moves held 16 s, six of them (96 s, a 180 deg turn and its exit), chosen by
  L-BFGS-B in their box and re-planned every 16 s;
- it plans from the shared estimator's belief (:func:`observing_filter`).

Two planners on full control were tried first, on the room probe of
2026-12-05 (notes folder, ``racetrack-probe-2026-12-05.md``; commits 2e3d961e
and aebdbd22 hold them): the shared interior-point solver, whose exact
Hessians through the 3D plant did not compile in 24 min and 36 GB, and single
shooting on the thrust, pitch and bank demands, whose plans swung from idle to
full power and across the altitude band and, lightly damped, left the pattern.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from target_gym.plane.dynamics import (
    BANK_DEMAND_MAX,
    PITCH_DEMAND_MAX,
    STICK_TRAVEL,
    calibrated_airspeed,
    scheduled_airspeed,
)
from target_gym.plane3d import hold
from target_gym.plane3d.env import compute_next_state_3d

#: What the filter estimates: the flight, the engine and surfaces, the inner
#: loop's two integrals and the gust. The fuel is left out: no instrument reads
#: it, and the model integrates it exactly from a known start.
FILTERED = (
    "x", "y", "z", "x_dot", "y_dot", "z_dot", "theta", "theta_dot", "phi",
    "phi_dot", "power", "stick", "aileron", "pitch_integ", "roll_integ",
    "gust_x", "gust_y", "gust_z",
)  # fmt: skip
#: The Dryden innovation a step in a normal zone, m/s: 0.564 sqrt(1 - phi^2)
#: with phi = exp(-V dt / L), V 128 m/s, L 1 750 ft. The filter's own model
#: holds the gust's mean decay; this is what it cannot foresee.
GUST_WALK = 0.35
#: How far the planner may move the expert's set points: CAS under the assigned
#: speed (green dot less 30 kt is 201.5 kt at 73.5 t, at the top of VLS's 192
#: to 202 kt, which the plant does not hold), and the offset outside the
#: pattern, inside its 0.75 NM (1 389 m) path band.
SPEED_SPAN = 30.0 * 1852.0 / 3600.0
OFFSET_SPAN = 1200.0


def shaped(obs, u, p):
    """``obs`` as the expert reads it to fly the set points of move ``u`` in
    [-1, 1]^2: its assigned speed ``SPEED_SPAN (u0 + 1) / 2`` of CAS lower
    (index 22, a true airspeed), and the pattern ``OFFSET_SPAN (u1 + 1) / 2``
    outside, on concentric turns: the cross-track (18, positive outside) that
    much less and the curvature (20) of the wider turn."""
    under = 0.5 * (u[0] + 1.0) * SPEED_SPAN
    out = 0.5 * (u[1] + 1.0) * OFFSET_SPAN
    cas = calibrated_airspeed(obs[2], obs[22]) - under
    tas = scheduled_airspeed(obs[2], cas, p.target_mach)
    kappa = obs[20] / (1.0 + jnp.abs(obs[20]) * out)
    return obs.at[22].set(tas).at[18].set(obs[18] - out).at[20].set(kappa)


class _Loops:
    """The shipped expert's loops in the experts' form (``reset``, ``step``),
    built from the package's own factory, which ``tg.make_expert`` hands out
    unchanged at the shipped gains."""

    def __init__(self):
        from target_gym.plane3d.experts import make_plane3d_racetrack_pid_controller

        self._controller = make_plane3d_racetrack_pid_controller()
        self._act = jax.jit(self._controller.act)

    def reset(self):
        return jax.tree.map(jnp.asarray, self._controller.init_state)

    def step(self, memory, obs):
        return self._act(memory, obs)


class SetpointMPC:
    """Receding-horizon planning of the expert's two set points
    (:func:`shaped`): ``stages`` moves, each held ``block`` steps, chosen by
    L-BFGS-B in their box to least charge on the closed loop (``objective``:
    the env's charge plus the store spent, a step past the window's end
    nothing). Warm started on the last plan one block on, cold at no change,
    the box's corner (-1, -1). ``solves`` keeps each solve's (status,
    iterations, seconds).

    ``step(obs, state)`` re-plans every block from ``state`` and the expert's
    memory, then returns the expert's action on ``obs`` shaped by the move in
    force: the expert reads the observation, the plan ``state``, the
    estimator's belief under ``ObservationOnly``."""

    def __init__(self, env, plan, stages=6, block=16, maxiter=50, expert=None):
        self.expert = _Loops() if expert is None else expert
        self.p = p = plan.replace(continuing=False)
        self.stages, self.block, self.maxiter = stages, block, maxiter
        end = int(p.max_steps_in_episode)
        steps = jnp.arange(stages * block)
        key = jax.random.PRNGKey(0)  # the plan's params draw no noise
        expert_step = self.expert.step

        def objective(z, s0, memory):
            # The plant's physics without step_env's bookkeeping (readings of
            # the reward, a trip's restart), then the hold's terms: what
            # step_env charges (tested against it).
            def charge(carry, k):
                s, m = carry
                action, m = expert_step(m, shaped(env.get_obs(s, p), z[k // block], p))
                a = jnp.clip(action, -1.0, 1.0)
                s1, _ = compute_next_state_3d(
                    0.5 * (a[0] + 1.0), a[1] * PITCH_DEMAND_MAX, a[2] * BANK_DEMAND_MAX,
                    s, p, integration_method=env.integration_method, key=key,
                )  # fmt: skip
                s1 = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype), s1, s)
                paid = sum(hold.reward_terms(s1, p).values())
                paid = paid + hold.stored_value(s, p) - hold.stored_value(s1, p)
                return (s1, m), jnp.where(s0.time + k < end, paid, 0.0)

            return jnp.sum(jax.lax.scan(charge, (s0, memory), steps)[1])

        self.objective = jax.jit(objective)
        self._value_and_grad = jax.jit(jax.value_and_grad(objective))
        self.reset()

    def reset(self):
        self.z, self.move, self.solves, self._last = None, None, [], -1
        self.memory = self.expert.reset()

    def _solve(self, state):
        import time

        import numpy as np
        from scipy.optimize import minimize

        start = time.perf_counter()
        if self.z is None:
            self.z = -np.ones((self.stages, 2))
        shape, dtype = self.z.shape, jnp.asarray(state.z).dtype
        first = self.objective(jnp.asarray(self.z, dtype), state, self.memory)
        scale = max(abs(float(first)), 1.0)

        def fun(flat):
            v, g = self._value_and_grad(
                jnp.asarray(flat.reshape(shape), dtype), state, self.memory
            )
            return float(v) / scale, np.asarray(g, float).ravel() / scale

        res = minimize(
            fun, self.z.ravel(), jac=True, method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * self.z.size,
            options=dict(maxiter=self.maxiter, ftol=1e-10, gtol=1e-8, maxcor=30),
        )  # fmt: skip
        z = res.x.reshape(shape)
        self.move = z[0]
        self.z = np.concatenate([z[1:], z[-1:]])
        self.solves.append((int(res.status), int(res.nit), time.perf_counter() - start))

    def step(self, obs, state):
        t = int(state.time)
        if self.z is None or t % self.block == 0 or t < self._last:
            if t < self._last:
                self.memory = self.expert.reset()
            self._solve(state)
        self._last = t
        move = jnp.asarray(self.move, jnp.asarray(obs).dtype)
        action, self.memory = self.expert.step(self.memory, shaped(obs, move, self.p))
        return action


def _known(state, obs):
    """What the observation gives exactly: the pattern and its level."""
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_radius=obs[13].astype(state.target_radius.dtype),
        target_heading=obs[14].astype(state.target_heading.dtype),
        target_half_leg=obs[21].astype(state.target_half_leg.dtype),
    )


#: Where the observation reads each flight field (``get_obs_racetrack``); the
#: position is relative to the pattern's centre, which the reset puts at 0.
_READ = {
    "x_dot": 0, "y_dot": 1, "z": 2, "z_dot": 3, "theta": 4, "theta_dot": 5,
    "phi": 6, "phi_dot": 7, "gamma": 8, "psi": 9, "x": 11, "y": 12, "power": 15,
    "stick": 16, "aileron": 17,
}  # fmt: skip


def observing_filter(env, params, plan):
    """The shared estimator on the hold, its belief started from the first
    observation. The reset draws the pattern's heading uniformly, so the
    reset's mean has a near-zero velocity, where the filter's linearisation of
    the track angle breaks (NaN, 2026-12-05). The first observation reads every
    flight field; the gust and the roll integral start at the reset's 0, the
    pitch integral at the trim the stick shows, as the reset sets it."""
    from target_gym.base import FieldReading
    from target_gym.estimation import Belief, Estimator

    class HoldEstimator(Estimator):
        def reset(self, obs):
            mean = _known(self.prior.state, obs)
            read = {f: obs[i].astype(getattr(mean, f).dtype) for f, i in _READ.items()}
            mean = mean.replace(**read)
            mean = mean.replace(
                alpha=mean.theta - mean.gamma,
                pitch_integ=mean.stick / STICK_TRAVEL,
                roll_integ=jnp.zeros_like(mean.roll_integ),
                gust_x=jnp.zeros_like(mean.gust_x),
                gust_y=jnp.zeros_like(mean.gust_y),
                gust_z=jnp.zeros_like(mean.gust_z),
            )
            # No correction: the mean is the readings already, and correcting
            # it was ill-conditioned (NaN when compiled on JAX 0.11.2, seed 200
            # of the high hold). Each read field starts at its reading's
            # variance, the others at the prior's spread.
            read = {
                r.field: v for r, v in self._readings if isinstance(r, FieldReading)
            }
            prior = jnp.diag(self.prior.cov)
            spread = [
                jnp.asarray(read.get(f, prior[i]), prior.dtype)
                for i, f in enumerate(self.fields)
            ]
            return Belief(mean, jnp.diag(jnp.stack(spread)))

    return HoldEstimator(
        env, params, FILTERED, model=plan, known=_known,
        random_walk={f: GUST_WALK for f in ("gust_x", "gust_y", "gust_z")},
    )  # fmt: skip


def observation_only_mpc(env, params, plan, **kwargs):
    """:class:`SetpointMPC` on ``plan``, the planner's params, fed the shared
    estimator's belief (``observing_filter``) in place of the true state.
    ``params`` is the run's own configuration, noise included, which the filter
    reads its noise from. A host policy: ``policy.reset()``, then
    ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly

    estimator = observing_filter(env, params, plan)
    return ObservationOnly(SetpointMPC(env, plan, **kwargs), estimator)
