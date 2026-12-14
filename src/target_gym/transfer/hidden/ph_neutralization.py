"""ph_neutralization's documented deviation D1: coated electrodes.

The design model's probes "lag and report late, with noise, and stay that fast"
(ph_neutralization/PHYSICS.md, D1): a clean glass electrode's 10 s lag and the
line's 10 s dead time. Coating and junction blockage make a real probe sluggish
and drive overdosing [P5, p. 2; P6]. Here both probes, the discharge (obs 0)
and stage 1 (obs 4), report through a further first-order lag of
``coating_lag`` seconds, the coated electrode's, on top of the design's
reading. The reset reads as the design's: the electrode has settled on the
established plant. A trip's restart keeps the electrode as it was.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.pc_gym.ph_neutralization.env import PHParams, PHState
from target_gym.pc_gym.ph_neutralization.env_jax import PHNeutralization
from target_gym.transfer.hidden import pick

#: The probes' observation channels: the discharge and stage 1.
PROBES = (0, 4)


@struct.dataclass
class CoatedParams(PHParams):
    #: The coating's further first-order lag on both probes (s). 0 is the
    #: design model's clean electrodes.
    coating_lag: float = 0.0


@struct.dataclass
class CoatedState(PHState):
    #: What the coated probes report, discharge then stage 1 (pH).
    coated: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(len(PROBES)), kw_only=True
    )


def _clean(env, state, params):
    """The design's readings of ``state``."""
    return PHNeutralization.get_obs(env, state, params)


class CoatedPH(PHNeutralization):
    """``ph_neutralization`` whose probes are coated; the same observation,
    action and score."""

    @property
    def default_params(self) -> CoatedParams:
        return CoatedParams()

    def reset_env(self, key, params=None):
        obs, state = super().reset_env(key, params)
        kept = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return obs, CoatedState(**kept, coated=obs[jnp.array(PROBES)])

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        design = super().step_env(key, state, action, p)
        new = design[1]
        read = _clean(self, new, p)[jnp.array(PROBES)]
        on = p.coating_lag > 0
        share = 1.0 - jnp.exp(-p.delta_t / jnp.where(on, p.coating_lag, 1.0))
        coated = jnp.where(on, state.coated + share * (read - state.coated), read)
        new = new.replace(coated=coated)
        info = design[4]
        if "last_state" in info:
            info = {**info, "last_state": new}
        obs = pick(on, self.get_obs(new, p), design[0])
        return obs, new, design[2], design[3], info

    def get_obs(self, state, params=None):
        p = self.default_params if params is None else params
        obs = _clean(self, state, p)
        lag = getattr(p, "coating_lag", 0.0)
        coated = getattr(state, "coated", None)
        if coated is None:
            return obs
        return pick(lag > 0, obs.at[jnp.array(PROBES)].set(coated), obs)

    # The plant now, with no instrument (``base.true_obs``): the coating is the
    # probes', so it is the design's, and reading it draws no sensor noise.
    get_obs.__wrapped__ = PHNeutralization.get_obs.__wrapped__
