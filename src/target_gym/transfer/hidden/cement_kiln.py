"""cement_kiln's documented deviation: the hot meal's temperature.

The design's hot meal enters the kiln at 800 C (``T_feed``, 1073 K); the
lowest cyclone of a preheater runs at 850 to 900 C, held to +-10 C (Hegde,
Indian Cement Review, 13 Dec 2022), and the owner put that range into the
hidden plants as a documented deviation (2026-12-05). The hidden kiln is the
design kiln with its hot meal ``hot_meal_rise`` kelvin hotter, from its reset,
which lines the kiln out on that feed, through every step.

Every hidden kiln is a kiln in operation, lined out where it can run (pilot,
2026-12-07). The design's reset lines the kiln out at its nominal coal. A plant
whose cooler is drawn near 800 C would start there with over 5 % free lime,
past the cold trip, which no operator would run; so where the nominal coal's
profile is past a trip, the reset lines the plant out at the coal whose profile
gives the design reset's discharge free lime. Inside the trips the coal is the
nominal one, so the design model and every plant that starts inside its trips
reset as before.
"""

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.cement_kiln.env import CementKilnParams, steady_profile
from target_gym.cement_kiln.env_jax import CementKiln

#: The design reset's discharge free lime: the design kiln lined out at its
#: nominal coal (``cement_kiln.scenarios``, 1.72 %).
DESIGN_RESET_LIME = 0.0172
#: Halvings of the coal range in the line-out solve: 1.2 kg/s over 2^12, under
#: 0.0003 kg/s.
HALVINGS = 12


@struct.dataclass
class HotMealParams(CementKilnParams):
    #: How much hotter than ``T_feed`` the hot meal enters (K). 0 is the design
    #: model; ``x + 0.0`` is ``x`` to the bit.
    hot_meal_rise: float = 0.0


def _fed(params):
    """The design params the hidden kiln runs on: ``T_feed`` raised."""
    return params.replace(T_feed=params.T_feed + params.hot_meal_rise)


def _past_trip(T_solid, lime, p):
    """Whether a lined-out profile is past a trip (``check_is_terminal``)."""
    T_bz = jnp.max(T_solid)
    return (T_bz >= p.T_bz_max) | (T_bz <= p.T_bz_min) | (lime[-1] >= p.lime_max)


def line_out_coal(params):
    """The coal a plant is lined out at: the nominal coal where its profile is
    inside the trips, else the coal whose profile gives ``DESIGN_RESET_LIME``
    (free lime falls as coal rises), found by halving the coal range."""
    p = params
    dtype = jnp.result_type(float)
    T_solid, _, _, lime = steady_profile(p)

    def solve(_):
        def halve(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            raw = steady_profile(p, fuel=mid)[3][-1] > DESIGN_RESET_LIME
            return jnp.where(raw, mid, lo), jnp.where(raw, hi, mid)

        start = (jnp.asarray(p.fuel_min, dtype), jnp.asarray(p.fuel_max, dtype))
        lo, hi = jax.lax.fori_loop(0, HALVINGS, halve, start)
        return 0.5 * (lo + hi)

    nominal = lambda _: jnp.asarray(p.fuel_nominal, dtype)  # noqa: E731
    return jax.lax.cond(_past_trip(T_solid, lime, p), solve, nominal, None)


class HotMealKiln(CementKiln):
    """The design kiln on a hotter hot meal (module docstring)."""

    @property
    def default_params(self) -> HotMealParams:
        return HotMealParams()

    def reset_env(self, key, params=None):
        params = self.default_params if params is None else params
        return self._line_out(key, _fed(params))

    def restart_plant(self, key, state, params):
        """A trip's restart (``base.failure_kernel``): ``step_env`` hands the
        kernel params already fed, so the restart lines out on them as they
        are, not on a feed raised a second time."""
        return self._line_out(key, params)[1]

    def _line_out(self, key, fed):
        """The reset on params whose ``T_feed`` is already raised."""
        # Decided now where params are known. The march runs as one compiled
        # executable, which runs at once even inside a trace: evaluated op by op,
        # JAX 0.6.2 has no eager rule for a primitive inside its scan. It is
        # lowered with jit on even where the caller turned it off
        # (certified.reset_draws): with jit off a scan runs as a Python loop, so
        # the lowering unrolled the 4,000-step march and its compile took 127 GB.
        leaves = jax.tree_util.tree_leaves(fed)
        if any(isinstance(x, jax.core.Tracer) for x in leaves):
            past = None  # traced params: line_out_coal decides in the program
        else:
            with jax.disable_jit(False):
                march = jax.jit(steady_profile).lower(fed).compile()
                T_solid, _, _, lime = march(fed)
            with jax.ensure_compile_time_eval():
                past = _past_trip(T_solid, lime, fed)
        if (
            past is not None
            and not isinstance(past, jax.core.Tracer)
            and not bool(past)
        ):
            # The design's own reset, so constant params fold as they do there.
            return super().reset_env(key, fed)
        # Only the reset reads ``fuel_nominal``: the coal it lines out at.
        return super().reset_env(key, fed.replace(fuel_nominal=line_out_coal(fed)))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        return super().step_env(key, state, action, _fed(params))
