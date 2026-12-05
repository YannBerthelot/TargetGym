"""cement_kiln's documented deviation: the hot meal's temperature.

The design's hot meal enters the kiln at 800 C (``T_feed``, 1073 K); the
lowest cyclone of a preheater runs at 850 to 900 C, held to +-10 C (Hegde,
Indian Cement Review, 13 Dec 2022), and the owner put that range into the
hidden plants as a documented deviation (2026-12-05). The hidden kiln is the
design kiln with its hot meal ``hot_meal_rise`` kelvin hotter, from its reset,
which lines the kiln out on that feed, through every step.
"""

from flax import struct

from target_gym.cement_kiln.env import CementKilnParams
from target_gym.cement_kiln.env_jax import CementKiln


@struct.dataclass
class HotMealParams(CementKilnParams):
    #: How much hotter than ``T_feed`` the hot meal enters (K). 0 is the design
    #: model; ``x + 0.0`` is ``x`` to the bit.
    hot_meal_rise: float = 0.0


def _fed(params):
    """The design params the hidden kiln runs on: ``T_feed`` raised."""
    return params.replace(T_feed=params.T_feed + params.hot_meal_rise)


class HotMealKiln(CementKiln):
    """The design kiln on a hotter hot meal (module docstring)."""

    @property
    def default_params(self) -> HotMealParams:
        return HotMealParams()

    def reset_env(self, key, params=None):
        params = self.default_params if params is None else params
        return super().reset_env(key, _fed(params))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        return super().step_env(key, state, action, _fed(params))
