"""plane on a hidden plant: the bands read on what the instruments show (owner,
2026-12-06, "Bands on indicated values").

RVSM's altitude band is the autopilot's "about the acquired altitude" [RVSM
A.4.1.4, plane/REALITY.md]: the altitude the altimeter shows, which the
altimetry system error separates from the true one. AIM's speed band
[AIM 4-4-12] is likewise on the airspeed the indicator shows. The design model
reads both on the true state, where the two agree. On a plant whose instruments
read off, this env charges the bands on the shown values, the true value plus
the instrument's systematic error (its bias and drift; noise and lag are the
controller's to filter), and the fuel on the true state, which is what burns.
At zero error it is the design model bit for bit.
"""

import jax.numpy as jnp

from target_gym import reward as R
from target_gym.plane.env import check_is_terminal, compute_reward_terms
from target_gym.plane.env_jax import Airplane2D

#: The terms that are bands, read on the instruments; the rest stay true.
BANDS = ("tracking", "running", "level_off")
#: The plant's realised generic values the instruments' errors are made of.
_ERRORS = ("altimeter_bias", "altimeter_drift", "airspeed_bias", "airspeed_drift")


def reads_off(params):
    """Whether this plant's instruments read off at all: from its params only,
    so a branch on it stays a branch when the seeds are vmapped."""
    t = getattr(params, "transfer", None) or {}
    on = jnp.zeros((), bool)
    for name in _ERRORS:
        if name in t:
            on = on | (t[name] != 0)
    return on


def shown_errors(state, params):
    """``(altitude, airspeed)`` errors the instruments show at ``state``, from
    the plant's realised generic values (``params.transfer``): bias plus drift
    times the seconds since the window began. Zero on the design model."""
    t = getattr(params, "transfer", None) or {}
    seconds = state.time * params.delta_t
    zero = jnp.zeros((), jnp.float32)

    def error(bias, drift):
        return t.get(bias, zero) + t.get(drift, zero) * seconds

    return (
        error("altimeter_bias", "altimeter_drift"),
        error("airspeed_bias", "airspeed_drift"),
    )


def indicated_terms(state, params, tripped):
    """The terms with the bands read on what the instruments show."""
    true = compute_reward_terms(state, params, tripped=tripped)
    dz, dv = shown_errors(state, params)
    # Level flight: the airspeed the indicator shows moves with x_dot.
    shown = state.replace(z=state.z + dz, x_dot=state.x_dot + dv)
    read = compute_reward_terms(shown, params, tripped=tripped)
    return {k: (read[k] if k in BANDS else v) for k, v in true.items()}


class IndicatedBandsPlane(Airplane2D):
    """``Airplane2D`` whose bands read the instruments (module docstring). The
    step and its physics are the design model's; only the reward and its
    terms take the indicated bands, where the plant's instruments read off.

    At level 0 the physics, observations and actions are the design model's
    bit for bit, and the reward is the design's to float32 rounding, not to
    the bit: the second reading of the terms in the graph changes how XLA
    fuses the economy term's transcendentals (fuel flow, air density), and
    their approximations move the reward by up to about 20 float32 steps.
    A barrier or a branch does not stop it (tried, 2026-12-06)."""

    def reward_terms(self, state, params, tripped=None):
        if tripped is None:
            tripped, _ = check_is_terminal(state, params)
        design = compute_reward_terms(state, params, tripped=tripped)
        read = indicated_terms(state, params, tripped)
        on = reads_off(params)
        return {k: jnp.where(on, read[k].astype(v.dtype), v) for k, v in design.items()}

    def compute_reward(self, state, params):
        design = super().compute_reward(state, params)
        tripped, _ = check_is_terminal(state, params)
        read = R.total(indicated_terms(state, params, tripped)).astype(design.dtype)
        return jnp.where(reads_off(params), read, design)
