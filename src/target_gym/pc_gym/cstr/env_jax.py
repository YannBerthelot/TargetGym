from typing import Tuple

import chex
import jax
import jax.numpy as jnp
from gymnax.environments import environment, spaces

from target_gym.base import (
    FieldReading,
    actuate,
    canonical_dtypes,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.expert_access import RegistryExperts
from target_gym.pc_gym.cstr.env import (
    LAB_INTERVAL,
    CSTRParams,
    CSTRState,
    check_is_terminal,
    compute_next_state,
    compute_reward,
    compute_reward_terms,
    event_sizes,
    events,
    feed_at_rest,
    feed_temperature,
    get_obs,
    lab_sample,
    steady_state,
)
from target_gym.pc_gym.cstr.rendering import _render
from target_gym.video import SavesVideo


class CSTR(RegistryExperts, SavesVideo, environment.Environment[CSTRState, CSTRParams]):
    """Jacketed exothermic CSTR run for what it makes: the temperature held in
    its band by the cooling water, the feed carried as far as the cooling allows.

    Observation (7,): [T, T_j, F_w_pct, q_pct, T_setpoint, lab_C_a, lab_Caf]
    Action      (2,): cooling water, raw in [-1, 1] -> [Fw_min, Fw_max];
                      feed, raw in [-1, 1] -> [q_min, q_max]
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = (
        "target_T",
        "T_feed",
        "feed_phase",
        "event_at",
        "event_until",
        "event_size",
    )
    #: Runs as a continuing plant (``target_gym.stream``): its events end, carry
    #: their own size and start through ``start_event``; its day wraps.
    STREAM_READY = True

    registry_name: str = "cstr"

    render_car = classmethod(_render)
    screen_width = 600
    screen_height = 400

    # obs = [T, T_j, F_w_pct, q_pct, T_setpoint, lab_C_a, lab_Caf]
    obs_value_index: int = 0  # T
    tracked_names: tuple = ("T (K)",)
    obs_target_index: int = 4  # the setpoint

    # Readings, in ``delta_t``'s minutes (PHYSICS.md, Readings): the reactor's
    # Pt100 in a thin-walled thermowell, 63 % in about 13 s [S10, Fig. 2]; the
    # jacket outlet, about 2 min late [S6].
    readings: tuple = (
        FieldReading("T", sigma=0.04, lag=13.0 / 60.0),
        FieldReading("T_j", sigma=0.04, dead_time=2.0),
        # The lab's sample, its noise held with it: 0.015 mol/L, 1 % of the
        # nominal feed strength, ours (PHYSICS.md, Readings).
        FieldReading("lab_C_a", sigma=0.015, interval=LAB_INTERVAL),
        FieldReading("lab_Caf", sigma=0.015, interval=LAB_INTERVAL),
    )

    def __init__(self, integration_method: str = "rk4_1"):
        self.obs_shape = (7,)
        self.positions_history = []
        self.integration_method = integration_method

    @property
    def default_params(self) -> CSTRParams:
        return CSTRParams()

    def compute_reward(self, state, params):
        return compute_reward(state, params)

    def reward_terms(self, state, params, tripped=None):
        # ``base.measured_reward`` alone passes ``tripped``, with the measured
        # copy: that copy reads production from the lab (audit tasks-process-3).
        return compute_reward_terms(
            state, params, tripped=tripped, lab=tripped is not None
        )

    def step_env(
        self,
        key: chex.PRNGKey,
        state: CSTRState,
        action: jnp.ndarray,
        params: CSTRParams = None,
    ):
        """
        Performs step transitions using JAX, returns observation, new state, reward, done, info
        """
        if params is None:
            params = self.default_params

        action, state = actuate(self, state, jnp.reshape(action, (2,)), params)

        new_state, metrics = compute_next_state(
            action,
            state,
            params,
            integration_method=self.integration_method,
        )

        # A trip is part of the kernel: the step is charged the trip cost and
        # the plant restarts at once, or is lost (``terminated``) with
        # ``params.continuing = False`` (``base.finish_step``).
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    @measured_obs
    def get_obs(self, state: CSTRState, params: CSTRParams = None):
        """
        Observation vector
        """
        if params is None:
            params = (
                self.default_params
            )  # gymnax's get_obs takes no params: fall back to the defaults.
        return get_obs(state, params=params)

    def is_terminated(self, state: CSTRState, params: CSTRParams) -> jnp.ndarray:
        """Natural termination only; the time limit is gymnax's ``is_truncated``."""
        terminated, _ = check_is_terminal(state, params)
        return terminated

    @canonical_reset
    def reset_env(
        self, key: chex.PRNGKey, params: CSTRParams = None
    ) -> Tuple[jnp.ndarray, CSTRState]:
        """
        Reset the environment using JAX random keys
        """
        if params is None:
            params = self.default_params

        feed_key, event_key = jax.random.split(key)

        # Established production (charter B5): the reactor on its setpoint for
        # the feed temperature it meets today, the water valve at
        # ``valve_rest`` of its span [S13] and the feed that takes. Where the
        # feed's top binds, the feed at its top and the water that takes.
        phase = jax.random.uniform(feed_key, minval=0.0, maxval=2.0 * jnp.pi)
        T_feed = feed_temperature(phase, params, 0.0)
        T = jnp.asarray(params.T_setpoint)
        span = params.Fw_max - params.Fw_min
        q = feed_at_rest(T, T_feed, params.Fw_min + params.valve_rest * span, params)
        q = jnp.clip(q, params.q_min, params.q_max)
        C_a, T_j, F_w = steady_state(T, T_feed, params, q)
        lo, hi = params.event_window
        event_at = jax.random.uniform(event_key, minval=lo, maxval=hi)
        state = CSTRState(
            time=0,
            C_a=C_a,
            T=T,
            target_T=T,
            F_w=jnp.clip(F_w, params.Fw_min, params.Fw_max),
            q=q,
            T_j=T_j,
            T_feed=T_feed,
            feed_phase=phase,
            event_at=event_at,
            event_until=event_at + params.event_hold,
            event_size=event_sizes(params),
        )
        state = lab_sample(state, params)

        obs = self.get_obs(state)
        return obs, state

    def restart_plant(self, key, state: CSTRState, params: CSTRParams) -> CSTRState:
        """A trip's restart (``base.failure_kernel``): established production
        for the world the plant meets on its next step, which is ``state``'s, not
        a fresh draw's. The reactor on the setpoint now, with the feed's
        temperature now and an active event's feed strength and rate constant,
        the water at ``valve_rest`` of its span and the feed that takes, as the
        reset does on its own day (audit tasks-process-4)."""
        fresh = self.reset_env(key, params)[1]
        _, Caf, k0, _ = events(state, params, state.time * params.delta_t)
        now = params.replace(Caf=Caf, k0=k0)
        T = state.target_T
        span = params.Fw_max - params.Fw_min
        rest = params.Fw_min + params.valve_rest * span
        q = jnp.clip(
            feed_at_rest(T, state.T_feed, rest, now), params.q_min, params.q_max
        )
        C_a, T_j, F_w = steady_state(T, state.T_feed, now, q)
        restarted = fresh.replace(
            C_a=C_a,
            T=T,
            T_j=T_j,
            F_w=jnp.clip(F_w, params.Fw_min, params.Fw_max),
            q=q,
            lab_C_a=C_a,  # the lab samples the restarted plant
            lab_Caf=Caf,
        )
        return canonical_dtypes(
            restarted.replace(actuator_held=self.initial_action(restarted, params))
        )

    def start_event(self, state: CSTRState, key, params: CSTRParams) -> CSTRState:
        """The stream's event hook (docs/proposals/long-strata.md, S1): the
        scenario's event starts now with its size, and returns ``event_hold``
        minutes later. Sizes are the scenario's own, so ``key`` is unused."""
        now = state.time * params.delta_t
        return state.replace(
            event_at=now,
            event_until=now + params.event_hold,
            event_size=event_sizes(params),
        )

    def initial_action(self, state, params):
        """The raw action that holds the reset's cooling water and feed."""
        p = params
        water = 2.0 * (state.F_w - p.Fw_min) / (p.Fw_max - p.Fw_min) - 1.0
        feed = 2.0 * (state.q - p.q_min) / (p.q_max - p.q_min) - 1.0
        return jnp.stack([water, feed])

    def action_space(self, params: CSTRParams | None = None) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Box(
            low=-jnp.ones(2),
            high=jnp.ones(2),
            shape=(2,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: CSTRParams) -> spaces.Box:
        """Observation space of the environment."""
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: CSTRParams) -> spaces.Box:
        """State space of the environment."""
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(CSTRState.__dataclass_fields__), dtype=jnp.float32
        )

    def render(self, screen, state: CSTRState, params: CSTRParams, frames, clock):
        """
        JAX-compatible rendering wrapper
        """
        frames, screen, clock = self.render_car(screen, state, params, frames, clock)
        return frames, screen, clock
