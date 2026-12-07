"""unstable_cstr's documented deviation D1: imperfect mixing.

The design model is one perfectly mixed zone, [L4]'s perfectly mixed member
(unstable_cstr/PHYSICS.md, D1). Caliani et al. model the Politeno autoclave [L1]
with Chan et al.'s mixing model: each section is a perfectly mixed segment, the
share 0.70 of its volume, followed by plug flow, and a share of the flow leaving
the section returns to its mixed segment (recycle 0.05 to 0.30; 0.15 and 0.30 in
the two sections held at 513 K).

Here the zone the thermocouple reads is the mixed share ``1 - tail_share`` of the
vessel. Its outflow runs through the plug-flow tail, where the polymerisation goes
on as a batch on what initiator is left, and the share ``recycle`` of the flow
leaving the tail, Q_rec / (Q + Q_rec), returns to the zone. A parcel spends
``(1 - recycle) tail_share`` residence times in the tail. The zone therefore sees
a mixed inlet, the cold feed with the recycle, over a shorter residence. A reset
lines the plant out at its own steady state at the setpoint, with the initiator
that needs, so no episode starts in a transient. The zone's history, which the
recycle carries, is hidden.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.base import actuate, finish_step
from target_gym.pc_gym.unstable_cstr.env import (
    UnstableCSTRParams,
    UnstableCSTRState,
    advance,
    events,
    feed_temperature,
    rate_constant,
    residence,
    wander_second,
)
from target_gym.pc_gym.unstable_cstr.env_jax import UnstableCSTR
from target_gym.transfer.hidden import pick
from target_gym.utils import convert_raw_action_to_range

#: Slots of the zone's history, newest first, one a second: the tail's longest
#: transit is 0.30 of the 31.1 s residence, about 9.3 s.
LINE = 12
#: Substeps of the tail's batch, about 0.25 s each at its longest, as the design's.
TAIL_SUBSTEPS = 40
#: Rounds of Aitken's extrapolation on the steady state's recycle at a reset:
#: two hold an open-loop zone to its setpoint for 300 s at Caliani's mixing,
#: where forty plain sweeps did (2026-12-07). A reset is traced with jit off
#: under RQMC (``certified.scripted_reset``), which unrolls every loop in it, and
#: a trip's restart runs it in every step, so it stays short.
AITKEN_ROUNDS = 2


@struct.dataclass
class MixingParams(UnstableCSTRParams):
    #: The vessel's share past its mixed zone, in plug flow. 0 is the design
    #: model's perfectly mixed vessel.
    tail_share: float = 0.0
    #: The share of the flow leaving the tail that returns to the zone,
    #: Q_rec / (Q + Q_rec). 0 is no recycle.
    recycle: float = 0.0


@struct.dataclass
class MixingState(UnstableCSTRState):
    #: The zone's ``(I, M, T)`` at the start of each step, newest first: column
    #: k is k seconds ago. Hidden: ``get_obs`` never reads it.
    line: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros((3, LINE)), kw_only=True
    )


def _on(p):
    return jnp.logical_or(p.tail_share > 0, p.recycle > 0)


def _shares(p, scale=1.0):
    """``(r, theta, transit)``: recycle over feed, the mixed share and the
    tail's transit (s) at the feed's flow ``scale``."""
    r = p.recycle / (1.0 - p.recycle)
    theta = 1.0 - p.tail_share
    transit = p.tail_share * (1.0 - p.recycle) * residence(p, scale)
    return r, theta, transit


def _batch(x, seconds, f, p):
    """``x = (I, M, T)`` after ``seconds`` of the tail's plug flow: the
    design's balances with no flow through them (``advance`` at flow 0)."""
    tail = p.replace(delta_t=seconds)
    # A JAX zero, so the residence is IEEE infinity: no flow, not an error.
    return advance(x, 0.0, tail, (p.T_feed, f, jnp.zeros(())), f"rk4_{TAIL_SUBSTEPS}")


def _zone(x, I_f, T_f, f, scale, recycled, r, p, method):
    """The zone one step on from ``x``, fed ``I_f`` at ``T_f`` with the
    ``recycled`` tail outflow, ``r`` times the feed: the design's step on the
    mixed inlet over the zone's residence. The monomer's inlet goes in through
    ``mw``, since the design's feed holds ``rho / mw``."""
    theta = 1.0 - p.tail_share
    I_r, M_r, T_r = recycled[0], recycled[1], recycled[2]
    M_in = (p.rho / p.mw + r * M_r) / (1.0 + r)
    inlet = p.replace(mw=p.rho / M_in)
    extra = ((T_f + r * T_r) / (1.0 + r), f, scale * (1.0 + r) / theta)
    return advance(x, (I_f + r * I_r) / (1.0 + r), inlet, extra, method)


def lined_out(T, T_f, p):
    """The mixed plant's steady state at zone temperature ``T`` with the feed at
    ``T_f``: ``(I, M, I_f)``. The design's closed form on the zone's mixed inlet
    and residence, at the recycle it makes: a fixed point of the tail's batch,
    found by Aitken's extrapolation (``AITKEN_ROUNDS``)."""
    r, theta, transit = _shares(p)
    r = jnp.where(jnp.round(transit / p.delta_t) > 0, r, 0.0)  # as ``_next``
    tau = theta * residence(p) / (1.0 + r)
    kd = rate_constant(p.kd0, p.Ed, T, p)
    kp = rate_constant(p.kp0, p.Ep, T, p, p.Vp)
    kt = rate_constant(p.kt0, p.Et, T, p)

    def zone(recycled):
        I_r, M_r, T_r = recycled[0], recycled[1], recycled[2]
        T_in = (T_f + r * T_r) / (1.0 + r)
        M_in = (p.rho / p.mw + r * M_r) / (1.0 + r)
        rp = p.rho * p.cp * (T - T_in) / (tau * (-p.dH))
        M = M_in - rp * tau
        lam = rp / (kp * M)
        I = kt * lam**2 / (2.0 * p.f_eff * kd)
        return jnp.stack([I, M, jnp.asarray(T, M.dtype)]), I_r

    def sweep(recycled):
        return _batch(zone(recycled)[0], transit, p.f_eff, p)

    x = jnp.stack([jnp.zeros(()), p.rho / p.mw, jnp.asarray(T, jnp.float32)])
    for _ in range(AITKEN_ROUNDS):
        x1 = sweep(x)
        x2 = sweep(x1)
        bend = x2 - 2.0 * x1 + x
        far = jnp.abs(bend) > 1e-12
        x = jnp.where(far, x2 - (x2 - x1) ** 2 / jnp.where(far, bend, 1.0), x2)
    (I, M, _), I_r = zone(sweep(x))
    I_f = (1.0 + r) * I * (1.0 + kd * tau) - r * I_r
    return I, M, I_f


def _recorded(state, history=None):
    """``state``'s zone at the head of ``history`` (the whole line filled with
    it when there is none, as at a reset)."""
    now = jnp.stack([state.I, state.M, state.T])[:, None]
    if history is None:
        return jnp.tile(now, (1, LINE))
    return jnp.concatenate([now, history[:, :-1]], axis=1)


def _next(raw, state, p, method):
    """``compute_next_state`` on the mixed zone."""
    second = state.time * p.delta_t
    I_f = convert_raw_action_to_range(raw, min_action=p.I_f_min, max_action=p.I_f_max)
    _, T_f, f, scale = events(state, p, second, wander_second(state, p))
    _, _, transit = _shares(p, scale)
    lag = jnp.clip(jnp.round(transit / p.delta_t), 0, LINE - 1).astype(jnp.int32)
    recycled = _batch(state.line[:, lag], transit, f, p)
    # A transit under half a step returns the zone's own fluid, which changes
    # nothing; held over the step it would (2026-12-07), so it carries none.
    r = jnp.where(lag > 0, _shares(p)[0], 0.0)
    x = jnp.stack([state.I, state.M, state.T])
    I, M, T = _zone(x, I_f, T_f, f, scale, recycled, r, p, method)
    target, *_ = events(state, p, second + p.delta_t)
    return state.replace(I=I, M=M, T=T, I_f=I_f, target_T=target, time=state.time + 1)


class MixedZoneCSTR(UnstableCSTR):
    """``unstable_cstr`` whose vessel is imperfectly mixed; the same
    observation, action and score."""

    @property
    def default_params(self) -> MixingParams:
        return MixingParams()

    def reset_env(self, key, params=None):
        p = self.default_params if params is None else params
        obs, design = super().reset_env(key, p)
        kept = {f.name: getattr(design, f.name) for f in dataclasses.fields(design)}
        design = MixingState(**kept, line=_recorded(design))
        T_f = feed_temperature(design.feed_phase, p, 0.0)
        I, M, I_f = (
            jnp.asarray(v, design.I.dtype) for v in lined_out(design.T, T_f, p)
        )
        mixed = design.replace(I=I, M=M, I_f=I_f)
        mixed = mixed.replace(
            line=_recorded(mixed), actuator_held=self.initial_action(mixed, p)
        )
        # The zone's reading is the design's (the same temperature, the same
        # draws); the initiator channel reads the pump's new rate.
        span = p.I_f_max - p.I_f_min
        seen = obs.at[1].set(100.0 * (I_f - p.I_f_min) / span)
        return pick(_on(p), (seen, mixed), (obs, design))

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        design = super().step_env(key, state, action, p)
        raw, held = actuate(self, state, jnp.reshape(action, (1,)), p)
        proposal = _next(raw.reshape(()), held, p, self.integration_method)
        new, reward, done, info = finish_step(self, key, held, proposal, p)
        mixed = (self.get_obs(new, p), new, reward, done, info)
        obs, new, reward, done, info = pick(_on(p), mixed, design)
        # A trip's restart brings its own line, so record onto the returned
        # state's history, not the step's input.
        new = new.replace(line=_recorded(new, new.line))
        if "last_state" in info:
            info = {**info, "last_state": new}
        return obs, new, reward, done, info
