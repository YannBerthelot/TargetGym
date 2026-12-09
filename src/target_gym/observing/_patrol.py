"""The patrol tasks' observation-only MPC, shared by ``observing/patrol.py`` and
``observing/patrol_range_bearing.py`` (v1 item 4; the owner's "finished",
2026-12-08): the slot oracle's residual planner over the shipped expert's law,
on a belief rebuilt from each observation. Here, not in the patrol package,
whose modules every part hashes (``observing/__init__.py``).
"""

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.patrol.env import wrap_angle

# ---------------------------------------------------------------------------
# The observation-only MPC (v1 item 4; the owner's "finished", 2026-12-08)
# ---------------------------------------------------------------------------

#: The planner's own settings, the slot oracle's (``make_patrol_mpc``): 30 steps
#: ahead, 40 Adam iterations at 0.02, a residual within +-0.3 added to the law.
OBS_HORIZON, OBS_ITERATIONS, OBS_LR, OBS_RESIDUAL = 30, 40, 0.02, 0.3
#: The lead's turn rate, filtered from its track as the expert filters it.
OBS_K_OMEGA = 0.3
#: Where the follower's throttle reading sits, per task (``get_obs_full``,
#: ``get_obs_range_bearing``).
_POWER = {"patrol": 21, "patrol_range_bearing": 16}


def _own(ac, o, power):
    """The follower's state as its own channels read it (the heading-obs order)."""
    return ac.replace(
        x_dot=o[0], y_dot=o[1], z=o[2], z_dot=o[3], theta=o[4], theta_dot=o[5],
        phi=o[6], phi_dot=o[7], gamma=o[8], psi=o[9], alpha=o[4] - o[8],
        power=o[power], stick=o[power + 1], aileron=o[power + 2],
    )  # fmt: skip


def _lead_patrol(f, o):
    """The lead from patrol's relative block: offset from the slot plus the slot,
    in the lead's frame (back, right, up), and the velocity relative to it."""
    psi = o[9] + o[19]
    fwd = jnp.array([jnp.cos(psi), jnp.sin(psi)])
    right = jnp.array([jnp.sin(psi), -jnp.cos(psi)])
    back, lat, up = o[10] + o[16], o[11] + o[17], o[12] + o[18]
    xy = jnp.array([f.x, f.y]) + back * fwd - lat * right
    v = jnp.array([f.x_dot, f.y_dot]) - (o[13] * fwd + o[14] * right)
    return xy, f.z - up, v, f.z_dot - o[15]


def _lead_range_bearing(f, o):
    """The lead from range, azimuth and elevation in the follower's body frame,
    and its broadcast velocity (obs 21-23)."""
    fwd = jnp.array([jnp.cos(f.psi), jnp.sin(f.psi)])
    right = jnp.array([jnp.sin(f.psi), -jnp.cos(f.psi)])
    rng, az, el = o[10], o[11], o[12]
    xy = jnp.array([f.x, f.y]) + rng * jnp.cos(el) * (
        jnp.cos(az) * fwd + jnp.sin(az) * right
    )
    return xy, f.z + rng * jnp.sin(el), o[21:23], o[23]


def _slots(o, name):
    i = 16 if name == "patrol" else 13
    return o[i], o[i + 1], o[i + 2]


def _variance(env, field, scale):
    """One reading's variance at ``scale``: its scatter, and its digital step as
    a uniform rounding error (``step**2 / 12``); none at scale 0, where nothing
    is measured (``base._noisy``)."""
    r = next(r for r in env.readings if getattr(r, "field", None) == field)
    return 0.0 if scale == 0 else (scale * r.sigma) ** 2 + r.step**2 / 12.0


def _fix_gains(env, params):
    """The gains range_bearing's belief weighs the lead's relative fix by, east,
    north and up: a steady-state Kalman filter on a random walk. A fix is read
    through both aircraft's position readings (the lead's ADS-B fix on its 5.1 m
    grid, its Mode S altitude on 25 ft); a step is what the lead's broadcast
    velocity and the follower's own leave unknown over ``delta_t``. The whole
    fix where nothing is measured."""
    scale, dt = float(params.sensor_noise_scale), float(params.delta_t)
    gains = []
    for axis in ("x", "y", "z"):
        r = _variance(env, f"lead.{axis}", scale) + _variance(
            env, f"follower.{axis}", scale
        )
        q = dt**2 * (
            _variance(env, f"lead.{axis}_dot", scale)
            + _variance(env, f"follower.{axis}_dot", scale)
        )
        prior = (q + np.sqrt(q * q + 4.0 * q * r)) / 2.0  # P = P R / (P + R) + Q
        gains.append(1.0 if r == 0 else prior / (prior + r))
    return np.asarray(gains, np.float32)


def _trimmed_lead(lead, om, params):
    """``lead`` in trim where it is observed, as the plant spawns its aircraft
    (``make_cruise_state``): the level-flight pitch, stick and power for its
    airspeed at its height (``trim_level``), climbing at its observed flight-path
    angle, banked for its observed turn (tan bank = V w / g, the lead autopilot's
    law), rates at rest, holding its height, and its heading command where the
    autopilot holds that turn (an error of w * tau_hdg, one step's turn added
    before it reads it: ``step_lead``)."""
    from target_gym.patrol.env import lead_autopilot
    from target_gym.plane.dynamics import STICK_TRAVEL, trim_level

    ap = lead_autopilot(params)
    v = jnp.sqrt(
        (lead.x_dot - params.wind_x) ** 2
        + (lead.y_dot - params.wind_y) ** 2
        + (lead.z_dot - params.wind_z) ** 2
    )
    theta, stick, power = trim_level(v, lead.z, lead.m, params)
    bank = jnp.arctan(v * (om / params.delta_t) / params.gravity)
    bank = jnp.clip(bank, -ap.max_bank_rad, ap.max_bank_rad)
    command = lead.psi + om * (ap.tau_hdg / params.delta_t - 1.0)
    return lead.replace(
        theta=theta + lead.gamma, alpha=theta, theta_dot=0.0, phi=bank, phi_dot=0.0,
        power=power, stick=stick, pitch_integ=stick / STICK_TRAVEL,
        aileron=jnp.deg2rad(params.initial_aileron), target_altitude=lead.z,
        target_heading=wrap_angle(command),
    )  # fmt: skip


def _observe(name, params, env):
    """``correct(predicted, obs, filt) -> (belief, filt)``: the model's one-step
    prediction with every measured quantity written over it (the follower's own
    state, the lead's place and velocity, the slot). On range_bearing the lead's
    place relative to the follower is weighed (``_fix_gains``) against where the
    last belief's goes when both measured velocities carry it a step, averaged
    over the step's two readings: the ADS-B fix lands on a 5.1 m grid, which the
    broadcast velocity outdoes over a step. Not against the model's step, which
    flies a lead whose attitude and autopilot no channel carries. Those it models
    from what is observed instead (``_trimmed_lead``), its autopilot memory as at
    a reset, engaging on that trim. Carried from step to step, they cost the
    station: on seed 201 the planner held its slot to 79 m RMS past the join-up,
    5.9 m with the lead's true attitude and autopilot memory written in, and 1.7 m
    with the lead trimmed (2026-12-09).
    What no channel carries (the lead's attitude and autopilot memory, the wake,
    the follower's inner loop) stays the prediction's, from a design reset; the
    lead's engine and pitch start as the follower's own (one type, both spawned
    in level trim). The route ahead is unknown: the lead flies its current turn
    rate, filtered from its track."""
    from target_gym.patrol.env import initial_wake
    from target_gym.plane3d.experts import Plane3DGuidanceState

    fresh = Plane3DGuidanceState()  # the lead autopilot's memory at a reset
    place = _lead_patrol if name == "patrol" else _lead_range_bearing
    gains = None if name == "patrol" else _fix_gains(env, params)
    dt = float(params.delta_t)

    def correct(pred, o, filt):
        first = filt["t"] == 0
        f = _own(pred.follower, o, _POWER[name])
        xy, z, v, vz = place(f, o)
        rel, vrel = filt["rel"], filt["vrel"]
        if gains is not None:  # the fix weighed against the carried place
            k = jnp.where(first, 1.0, gains)
            own = jnp.array([f.x, f.y, f.z])
            vrel = jnp.array([v[0] - f.x_dot, v[1] - f.y_dot, vz - f.z_dot])
            ahead = rel + dt * 0.5 * (filt["vrel"] + vrel)
            fix = jnp.array([xy[0], xy[1], z]) - own
            rel = ahead + k * (fix - ahead)
            xy, z = own[:2] + rel[:2], own[2] + rel[2]
        psi = jnp.arctan2(v[1], v[0])
        om = filt["om"] + OBS_K_OMEGA * (wrap_angle(psi - filt["psi"]) - filt["om"])
        om = jnp.where(first, 0.0, om)
        alt = jnp.where(first, z, filt["alt"])
        lead = pred.lead.replace(
            x=xy[0], y=xy[1], z=z, x_dot=v[0], y_dot=v[1], z_dot=vz, psi=psi,
            gamma=jnp.arctan2(vz, jnp.hypot(v[0], v[1])), target_altitude=alt,
            target_heading=jnp.where(
                first, psi, wrap_angle(pred.lead.target_heading + psi - pred.lead.psi)
            ),
            power=jnp.where(first, f.power, pred.lead.power),
            theta=jnp.where(first, f.theta, pred.lead.theta),
            alpha=jnp.where(first, f.alpha, pred.lead.alpha),
        )  # fmt: skip
        memory = pred.lead_memory
        if gains is not None:  # what no channel carries, from what does
            lead = _trimmed_lead(lead, om, params)
            memory = jax.tree.map(
                lambda d, r: jnp.asarray(d, jnp.asarray(r).dtype), fresh, memory
            )
        back, right, up = _slots(o, name)
        b = pred.replace(
            follower=f, lead=lead, lead_memory=memory, slot_back=back,
            slot_right=right, slot_up=up, lead_turn_rate=om,
            lead_turn_schedule=jnp.full_like(pred.lead_turn_schedule, om),
        )  # fmt: skip
        # The first reading: the wake a lead in steady flight there would have shed.
        wake = initial_wake(b.lead, params).astype(b.wake_history.dtype)
        b = b.replace(
            wake_history=jnp.where(first, wake, b.wake_history),
            gust_history=jnp.where(first, 0.0 * b.gust_history, b.gust_history),
            gust_own=jnp.where(first, 0.0 * b.gust_own, b.gust_own),
        )
        return b, dict(om=om, psi=psi, t=filt["t"] + 1, alt=alt, rel=rel, vrel=vrel)

    return correct


class PatrolObservationMPC:
    """The observation-only MPC: the slot oracle's residual planner over the
    shipped expert's law, on a belief rebuilt from each observation
    (``_observe``). A host policy: ``reset()``, then ``policy(obs)``."""

    def __init__(self, env, params, plan, name):
        from target_gym.patrol.env import get_obs_full, get_obs_range_bearing
        from target_gym.patrol.experts import (
            make_patrol_pid_controller,
            make_patrol_range_bearing_pid_controller,
        )

        ctrl = (
            make_patrol_pid_controller()
            if name == "patrol"
            else make_patrol_range_bearing_pid_controller()
        )
        law_obs = get_obs_full if name == "patrol" else get_obs_range_bearing
        predictor = plan.replace(continuing=False)
        key = jax.random.PRNGKey(0)
        A = 3
        f32 = lambda t: jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), t)  # noqa: E731

        def law(m, s):
            a, m = ctrl.step(ctrl.params, m, law_obs(s), jnp)
            return jnp.reshape(a, (A,)), f32(m)

        def cost(delta, s, m):
            def body(c, d):
                s, m = c
                a, m = law(m, s)
                _, s, r, _, _ = env.step_env(key, s, jnp.clip(a + d, -1, 1), plan)
                return (s, m), -r

            return jax.lax.scan(body, (s, m), delta)[1].sum()

        vg = jax.value_and_grad(cost)

        def solve(s, m, d0):
            def it(c, _):
                d, mm, v, k, bd, bf = c
                f, g = vg(d, s, m)
                g = jnp.where(jnp.isfinite(g), g, 0.0)
                better = jnp.isfinite(f) & (f < bf)
                bd, bf = jnp.where(better, d, bd), jnp.where(better, f, bf)
                k = k + 1
                mm, v = 0.9 * mm + 0.1 * g, 0.999 * v + 0.001 * g * g
                step = (
                    OBS_LR * (mm / (1 - 0.9**k)) / (jnp.sqrt(v / (1 - 0.999**k)) + 1e-8)
                )
                return (
                    jnp.clip(d - step, -OBS_RESIDUAL, OBS_RESIDUAL),
                    mm,
                    v,
                    k,
                    bd,
                    bf,
                ), None

            z = jnp.zeros_like(d0)
            (d, _, _, _, bd, bf), _ = jax.lax.scan(
                it, (d0, z, z, 0.0, d0, jnp.inf), None, length=OBS_ITERATIONS
            )
            return jnp.where(cost(d, s, m) < bf, d, bd)

        correct = _observe(name, params, env)

        def act(obs, m, plan_, belief, filt, a_prev):
            stepped = env.step_env(key, belief, a_prev, predictor)[1]
            pred = jax.tree.map(
                lambda p, b: jnp.where(filt["t"] > 0, p, b).astype(
                    jnp.asarray(b).dtype
                ),
                stepped,
                belief,
            )
            s, filt = correct(pred, obs, filt)
            s = jax.tree.map(
                lambda x, r: jnp.asarray(x).astype(jnp.asarray(r).dtype), s, belief
            )
            delta = solve(s, m, jnp.concatenate([plan_[1:], plan_[-1:]]))
            a, m = ctrl.step(ctrl.params, m, obs, jnp)
            a = jnp.clip(jnp.reshape(a, (A,)) + delta[0], -1, 1)
            return a, f32(m), delta, s, filt

        self._act = jax.jit(act)
        self._ctrl, self._template = ctrl, env.reset_env(key, params)[1]
        self.reset()

    def reset(self):
        f32 = lambda t: jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), t)  # noqa: E731
        self.m = f32(self._ctrl.init_state)
        self.plan = jnp.zeros((OBS_HORIZON, 3), jnp.float32)
        self.belief, self.a = self._template, jnp.zeros((3,), jnp.float32)
        self.filt = dict(
            om=jnp.float32(0), psi=jnp.float32(0), t=jnp.int32(0), alt=jnp.float32(0),
            rel=jnp.zeros((3,), jnp.float32), vrel=jnp.zeros((3,), jnp.float32),
        )  # fmt: skip

    def __call__(self, obs):
        obs = jnp.asarray(obs, jnp.float32)
        a, self.m, self.plan, self.belief, self.filt = self._act(
            obs, self.m, self.plan, self.belief, self.filt, self.a
        )
        self.a = a
        return np.asarray(a)
