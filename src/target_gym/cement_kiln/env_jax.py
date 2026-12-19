from typing import Tuple

import chex
import jax
import jax.numpy as jnp
from gymnax.environments import environment, spaces

from target_gym.base import (
    FieldReading,
    actuate,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.cement_kiln.env import (
    CementKilnParams,
    CementKilnState,
    check_is_terminal,
    compute_next_state,
    compute_reward,
    compute_reward_terms,
    gas_sweep,
    get_obs,
    steady_profile,
    stored_value,
)
from target_gym.cement_kiln.rendering import _render
from target_gym.expert_access import RegistryExperts
from target_gym.video import SavesVideo


class CementKiln(
    RegistryExperts,
    SavesVideo,
    environment.Environment[CementKilnState, CementKilnParams],
):
    """Cement rotary kiln with a half-hour transport delay.

    Observation (8): [lime_pct, T_burning_zone, T_exhaust, T_back_end,
                      feed_rate, fuel_pct, speed_pct, target_lime_pct]
    Action      (2): [fuel, kiln_speed], raw in [-1, 1]
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = (
        "target_lime",
        "raw_meal",
    )
    #: Runs as a continuing plant (``target_gym.stream``): its target changes
    #: through ``start_event``; the raw meal is already mean-reverting.
    STREAM_READY = True

    registry_name: str = "cement_kiln"

    render_kiln = classmethod(_render)
    screen_width = 700
    screen_height = 900

    obs_value_index: int = 0  # discharge free lime
    tracked_names: tuple = ("discharge free lime (%)",)
    obs_target_index: int = 7  # target free lime

    # Two pyrometers, a thermocouple, a weighfeeder and a lab assay (PHYSICS.md,
    # Readings). The burning-zone pyrometer reads ``max(T_solid)`` once, so one
    # draw shifts the whole profile, and the back-end pyrometer replaces it on
    # zone 0. Free lime is a lab sample, assumed hourly, and holds its noise.
    readings: tuple = (
        FieldReading("T_solid", sigma=1.6, step=0.1, shared=True),
        FieldReading("T_solid", index=0, sigma=1.2, step=0.1),
        FieldReading("T_exhaust", sigma=0.33),
        FieldReading("raw_meal", sigma=0.13),
        FieldReading("lime", index=-1, sigma=1.8e-4, step=1e-4, interval=3600.0),
    )

    def __init__(self, integration_method: str = "rk4_1"):
        self.obs_shape = (8,)
        self.integration_method = integration_method

    @property
    def default_params(self) -> CementKilnParams:
        return CementKilnParams()

    def compute_reward(self, state, params):
        return compute_reward(state, params)

    def reward_terms(self, state, params, tripped=None):
        return compute_reward_terms(state, params, tripped=tripped)

    def stored_value(self, state, params):
        """The heat the kiln holds, in EUR (``env.stored_value``): the edge
        charge's store (``scenarios.cement_kiln_evaluation``)."""
        return stored_value(state, params)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: CementKilnState,
        action: jnp.ndarray,
        params: CementKilnParams = None,
    ):
        if params is None:
            params = self.default_params

        action, state = actuate(self, state, action.reshape((2,)), params)

        new_state, _ = compute_next_state(
            action, state, params, key, integration_method=self.integration_method
        )
        # A trip is part of the kernel: the step is charged the trip cost and
        # the plant restarts at once, or is lost (``terminated``) with
        # ``params.continuing = False`` (``base.finish_step``).
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    @measured_obs
    def get_obs(self, state: CementKilnState, params: CementKilnParams = None):
        if params is None:
            params = self.default_params
        return get_obs(state, params=params)

    def is_terminated(
        self, state: CementKilnState, params: CementKilnParams
    ) -> jnp.ndarray:
        """Natural termination only; the time limit is gymnax's ``is_truncated``."""
        terminated, _ = check_is_terminal(state, params)
        return terminated

    @canonical_reset
    def reset_env(
        self, key: chex.PRNGKey, params: CementKilnParams = None
    ) -> Tuple[jnp.ndarray, CementKilnState]:
        if params is None:
            params = self.default_params

        key, target_key, feed_key = jax.random.split(key, 3)

        # Start from the lined-out axial profile. A kiln started from an
        # arbitrary profile would spend hours of episode time relaxing, which
        # is an artefact rather than a control problem.
        T_solid, T_wall, alpha, lime = steady_profile(params)
        T_gas, _, _, T_exhaust = gas_sweep(T_solid, T_wall, params.fuel_nominal, params)

        target_lime = jax.random.uniform(
            target_key,
            minval=params.target_lime_range[0],
            maxval=params.target_lime_range[1],
        )
        raw_meal = params.raw_meal_nominal + params.feed_noise_std * jax.random.normal(
            feed_key
        )

        state = CementKilnState(
            time=0,
            T_solid=T_solid,
            T_wall=T_wall,
            alpha=alpha,
            lime=lime,
            T_gas=T_gas,
            T_exhaust=T_exhaust,
            fuel=jnp.asarray(params.fuel_nominal),
            rpm=jnp.asarray(params.rpm_nominal),
            raw_meal=raw_meal,
            target_lime=target_lime,
        )
        return self.get_obs(state), state

    def initial_action(self, state: CementKilnState, params: CementKilnParams):
        """The raw action that holds the coal feed and the kiln speed where they
        are."""
        return jnp.stack(
            [
                2.0
                * (state.fuel - params.fuel_min)
                / (params.fuel_max - params.fuel_min)
                - 1.0,
                2.0 * (state.rpm - params.rpm_min) / (params.rpm_max - params.rpm_min)
                - 1.0,
            ]
        )

    def start_event(
        self, state: CementKilnState, key, params: CementKilnParams
    ) -> CementKilnState:
        """The stream's event hook (docs/proposals/long-strata.md, S1): the
        free-lime target changes now, a fresh draw over ``target_lime_range``,
        as a window's reset draws it."""
        lo, hi = params.target_lime_range
        return state.replace(target_lime=jax.random.uniform(key, minval=lo, maxval=hi))

    def action_space(self, params: CementKilnParams | None = None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1.0, -1.0]),
            high=jnp.array([1.0, 1.0]),
            shape=(2,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: CementKilnParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: CementKilnParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(CementKilnState.__dataclass_fields__), dtype=jnp.float32
        )

    def render(
        self, screen, state: CementKilnState, params: CementKilnParams, frames, clock
    ):
        frames, screen, clock = self.render_kiln(screen, state, params, frames, clock)
        return frames, screen, clock
