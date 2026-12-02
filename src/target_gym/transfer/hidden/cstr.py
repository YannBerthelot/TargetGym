"""cstr's documented deviation D1: the external cooler's loop transit.

PARSEX cools through an external recirculating cooler [S1, p. 3, Fig. 1]; the
design model lumps it as a jacket with no transport delay in the heat path
(cstr/PHYSICS.md, D1). Here the reactor and its cooler exchange heat through
the loop: each side sees the other's temperature as it was ``cooler_delay``
minutes ago, held over a step. At rest the two duties agree, so a steady plant
stays steady; in a transient the pipe carries the difference.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct
from jax.tree_util import Partial as partial

from target_gym.base import actuate, finish_step
from target_gym.integration import integrate_dynamics
from target_gym.pc_gym.cstr.env import (
    CP_WATER,
    CSTRParams,
    CSTRState,
    day_minute,
    events,
    feed_temperature,
    rate,
    target_at,
)
from target_gym.pc_gym.cstr.env_jax import CSTR
from target_gym.transfer.hidden import pick

#: Slots of loop history: up to 4 min at the 0.25 min step.
LOOP_STEPS = 17


@struct.dataclass
class CoolerLoopParams(CSTRParams):
    #: The loop's transit between reactor and cooler (min). 0 is the design
    #: model's lumped jacket.
    cooler_delay: float = 0.0


@struct.dataclass
class CoolerLoopState(CSTRState):
    #: ``(T, T_j)`` at the start of each step, newest first: column k is k
    #: steps ago. Hidden: ``get_obs`` never reads it.
    loop: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros((2, LOOP_STEPS)), kw_only=True
    )


def _velocity(position, action, params, extra, seen):
    """``env.compute_velocity`` with each side's far temperature as the loop
    delivers it, ``seen = (T, T_j)`` as they were."""
    p = params
    T_f, Caf, k0 = extra
    C_a, T, T_j = position[0], position[1], position[2]
    F_w, q = action[0], action[1]
    r = rate(T, C_a, p, k0)
    dC = (Caf - C_a) * q / p.V - r
    dT = (
        (T_f - T) * q / p.V
        + (-p.deltaHr) * r / (p.rho * p.C)
        - p.UA * (T - seen[1]) / (p.rho * p.C * p.V)
    )
    dTj = (F_w * CP_WATER * (p.Tw_in - T_j) + p.UA * (seen[0] - T_j)) / (
        p.M_j * CP_WATER
    )
    return jnp.array([dC, dT, dTj]), None


def _next(raw, state, params, method):
    """``env.compute_next_state`` on the looped exchange."""
    p = params
    minute = state.time * p.delta_t
    u = jnp.clip(jnp.reshape(raw, (2,)), -1.0, 1.0)
    F_w = p.Fw_min + 0.5 * (u[0] + 1.0) * (p.Fw_max - p.Fw_min)
    q = p.q_min + 0.5 * (u[1] + 1.0) * (p.q_max - p.q_min)
    _, Caf, k0, cooling = events(state, p, minute)
    F_w = jnp.where(cooling, F_w, 0.0)
    lag = jnp.clip(jnp.round(p.cooler_delay / p.delta_t), 0, LOOP_STEPS - 1)
    (C_a, T, T_j), _ = integrate_dynamics(
        positions=jnp.array([state.C_a, state.T, state.T_j]),
        delta_t=p.delta_t,
        compute_velocity=partial(
            _velocity,
            action=jnp.stack([F_w, q]),
            params=p,
            extra=(state.T_feed, Caf, k0),
            seen=state.loop[:, lag.astype(jnp.int32)],
        ),
        method=method,
    )
    return state.replace(
        C_a=C_a,
        T=T,
        T_j=T_j,
        F_w=F_w,
        q=q,
        target_T=target_at(state, p, minute + p.delta_t),
        T_feed=feed_temperature(state.feed_phase, p, day_minute(state, p)),
        time=state.time + 1,
    )


def _recorded(state, history=None):
    """``state`` with its ``(T, T_j)`` now at the head of ``history`` (the
    whole loop filled with them when there is none, as at a reset)."""
    now = jnp.stack([state.T, state.T_j])[:, None]
    if history is None:
        return jnp.tile(now, (1, LOOP_STEPS))
    return jnp.concatenate([now, history[:, :-1]], axis=1)


class CoolerLoopCSTR(CSTR):
    """``cstr`` whose cooler sits on a recirculation loop of transit
    ``params.cooler_delay``; the same observation, action and score."""

    @property
    def default_params(self) -> CoolerLoopParams:
        return CoolerLoopParams()

    def reset_env(self, key, params=None):
        obs, state = super().reset_env(key, params)
        kept = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return obs, CoolerLoopState(**kept, loop=_recorded(state))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        design = super().step_env(key, state, action, params)
        raw, held = actuate(self, state, jnp.reshape(action, (2,)), params)
        proposal = _next(raw, held, params, self.integration_method)
        new_state, reward, done, info = finish_step(self, key, held, proposal, params)
        looped = (self.get_obs(new_state, params), new_state, reward, done, info)
        obs, new_state, reward, done, info = pick(
            params.cooler_delay > 0, looped, design
        )
        # A trip's restart brings its own fresh loop, so record onto the
        # returned state's history, not the step's input.
        new_state = new_state.replace(loop=_recorded(new_state, new_state.loop))
        return obs, new_state, reward, done, {**info, "last_state": new_state}
