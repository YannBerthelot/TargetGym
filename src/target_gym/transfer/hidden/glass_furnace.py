"""glass_furnace's documented deviation: the crown couple reads the firing reversal.

A regenerative side-port furnace fires from one side's ports, then reverses to the
other's every 20 to 30 min; the design model averages the reversal away (its 25 min
and 40 s gap, glass_furnace/PHYSICS.md, the combustion row) and lists the couples'
"reversal ripple" among its known deviations (number 9). A real crown cycles: in
Balandis and Nizeviciene's furnace the crown's temperature moved through a 25 to 30 C
interval with the flame's periodic changes (Sci. Sintering 43, 2011, pp. 301-302).
Here the crown couple, observation 0, reads ``reversal_ripple`` kelvin about the
design model's reading: down at the start of a full firing cycle (the left ports, then
the right), up half a cycle later, a symmetric triangle over the 50 min. The plant is
not changed, only what the couple reads, and nothing is drawn, so a reset makes
exactly the design model's draws.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.glass_furnace.env_jax import (
    GlassFurnace,
    GlassFurnaceParams,
    GlassFurnaceState,
)
from target_gym.transfer.hidden import pick

#: Observation 0: the crown couple (K).
CROWN = 0
#: A full firing cycle (s): one reversal of each side, the design's 25 min each.
CYCLE = 2 * 25 * 60.0


@struct.dataclass
class ReversalParams(GlassFurnaceParams):
    #: Half the crown couple's swing over a firing cycle (K). 0 is the design
    #: model's cycle-averaged reading.
    reversal_ripple: float = 0.0


class ReversalGlassFurnace(GlassFurnace):
    """``glass_furnace`` whose crown couple reads the firing reversal's swing; the
    same observation, action and score."""

    @property
    def default_params(self) -> ReversalParams:
        return ReversalParams()

    def get_obs(self, state, params=None):
        p = self.default_params if params is None else params
        obs = super().get_obs(state, p)
        phase = jnp.mod(state.time * p.delta_t, CYCLE) / CYCLE
        swing = 1.0 - 4.0 * jnp.abs(phase - 0.5)  # -1 at a cycle's start, +1 halfway
        rippled = obs.at[CROWN].add(p.reversal_ripple * swing)
        return pick(p.reversal_ripple != 0, rippled, obs)


# The plant with no instrument in the way (``base.true_obs``) stays the design
# model's: the design's crown is the cycle's mean, and the swing is what the couple
# sees of it.
ReversalGlassFurnace.get_obs.__wrapped__ = GlassFurnace.get_obs.__wrapped__


# ---- Local excursions on the couples (owner, 2026-12-08, "Hidden plants only").
#
# A couple sits in one spot of the bath or the crown. A hot point, or a convection
# plume passing by, moves its reading for a while without moving the bath, and a
# controller that reads it may already act on it. Here each couple reads the design
# model's value plus a departure of its own: excursions that come at random,
# ``EXCURSION_EVERY`` apart on average, each a normal jump of either sign, and decay
# over ``EXCURSION_TAU``, scaled to one standard deviation (a filtered compound
# Poisson process). The sizes are the catalogue's; the pace is ours (no source gives
# one: docs/transfer/glass_furnace.md). The draws come from the episode's
# ``sensor_key``, folded apart from the readings' own streams, so a reset makes
# exactly the design model's draws.

#: Observations 1 and 2, the floor couples, and 0, the crown couple (K).
FLOORS = (1, 2)
#: An excursion's decay time and the mean time between two on one couple (s), ours.
EXCURSION_TAU, EXCURSION_EVERY = 1800.0, 7200.0
#: Salt for the excursions' draws.
_SALT = 0x4C4F4341


@struct.dataclass
class LocalParams(ReversalParams):
    #: One standard deviation of a floor couple's local departure (K); 0 is the
    #: design model's reading.
    floor_excursion: float = 0.0
    #: The same for the crown couple (K).
    crown_excursion: float = 0.0


@struct.dataclass
class LocalState(GlassFurnaceState):
    #: Each couple's departure in its own standard deviations (crown, bay floor,
    #: floor); 0 at a reset. Hidden: it only moves observations 0 to 2.
    excursion: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros((3,), jnp.float32), kw_only=True
    )


def excursion_step(x, key, dt):
    """The departures ``x`` (in standard deviations) one step of ``dt`` s on."""
    phi = jnp.exp(-dt / EXCURSION_TAU)
    p = dt / EXCURSION_EVERY  # the chance of an excursion in one step
    size = jnp.sqrt((1.0 - phi**2) / p)  # so that the departure's sd is 1
    k_when, k_size = jax.random.split(key)
    jump = jnp.where(
        jax.random.uniform(k_when, x.shape) < p,
        size * jax.random.normal(k_size, x.shape, x.dtype),
        0.0,
    )
    return (phi * x + jump).astype(x.dtype)


class LocalGlassFurnace(ReversalGlassFurnace):
    """``glass_furnace`` whose couples read local excursions and whose crown couple
    reads the firing reversal's swing; the same observation, action and score."""

    @property
    def default_params(self) -> LocalParams:
        return LocalParams()

    def reset_env(self, key, params=None):
        obs, state = super().reset_env(key, params)
        kept = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return obs, LocalState(**kept)

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        draws = jax.random.fold_in(state.sensor_key, _SALT)
        x = excursion_step(
            state.excursion, jax.random.fold_in(draws, state.time + 1), p.delta_t
        )
        return super().step_env(key, state.replace(excursion=x), action, params)

    def get_obs(self, state, params=None):
        p = self.default_params if params is None else params
        obs = super().get_obs(state, p)
        # The reset hands the design state in before it carries the departures.
        x = state.excursion if isinstance(state, LocalState) else jnp.zeros(3)
        size = jnp.stack([p.crown_excursion, p.floor_excursion, p.floor_excursion])
        moved = obs.at[jnp.array((CROWN, *FLOORS))].add((size * x).astype(obs.dtype))
        return pick((p.floor_excursion != 0) | (p.crown_excursion != 0), moved, obs)


# The plant with no instrument in the way stays the design model's: a departure is
# what one couple sees of its spot, not the bath.
LocalGlassFurnace.get_obs.__wrapped__ = GlassFurnace.get_obs.__wrapped__
