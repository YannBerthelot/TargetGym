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
from target_gym.pc_gym.unstable_cstr.env import (
    UnstableCSTRParams,
    UnstableCSTRState,
    check_is_terminal,
    compute_next_state,
    compute_reward,
    compute_reward_terms,
    draw_grade,
    event_sizes,
    events,
    feed_temperature,
    get_obs,
    steady_state,
    wander_second,
)
from target_gym.pc_gym.unstable_cstr.rendering import _render
from target_gym.video import SavesVideo


class UnstableCSTR(
    RegistryExperts,
    SavesVideo,
    environment.Environment[UnstableCSTRState, UnstableCSTRParams],
):
    """LDPE autoclave held at its unstable steady state by initiator flow.

    Observation (3,): [T, I_f_pct, T_setpoint]
    Action      (1,): initiator in the feed, raw in [-1, 1] -> [I_f_min, I_f_max]
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = (
        "target_T",
        "event_at",
        "feed_phase",
        "event_until",
        "event_size",
        "grade",
    )
    #: Runs as a continuing plant (``target_gym.stream``): its events end, carry
    #: their own size and start through ``start_event``; its wander wraps.
    STREAM_READY = True

    registry_name: str = "unstable_cstr"
    #: Salt for a reset's grade, apart from its other draws.
    _GRADE = 0x47524144

    render_car = classmethod(_render)
    screen_width = 600
    screen_height = 400

    obs_value_index: int = 0  # T
    tracked_names: tuple = ("T (K)",)
    obs_target_index: int = 2  # the setpoint

    # The zone thermocouple (PHYSICS.md, Readings), in ``delta_t``'s seconds:
    # 0.5 K scatter and a 2 s lag (ours, family).
    readings: tuple = (FieldReading("T", sigma=0.5, lag=2.0),)

    def __init__(self, integration_method: str = "rk4_4"):
        self.obs_shape = (3,)
        self.integration_method = integration_method

    @property
    def default_params(self) -> UnstableCSTRParams:
        return UnstableCSTRParams()

    def compute_reward(self, state, params):
        return compute_reward(state, params)

    def reward_terms(self, state, params, tripped=None):
        return compute_reward_terms(state, params, tripped=tripped)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: UnstableCSTRState,
        action: jnp.ndarray,
        params: UnstableCSTRParams = None,
    ):
        if params is None:
            params = self.default_params
        action, state = actuate(self, state, jnp.reshape(action, (1,)), params)
        new_state, _ = compute_next_state(
            action.reshape(()),
            state,
            params,
            integration_method=self.integration_method,
        )
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    @measured_obs
    def get_obs(self, state: UnstableCSTRState, params: UnstableCSTRParams = None):
        if params is None:
            params = self.default_params
        return get_obs(state, params=params)

    def is_terminated(self, state, params) -> jnp.ndarray:
        """Natural termination only; the time limit is gymnax's ``is_truncated``."""
        terminated, _ = check_is_terminal(state, params)
        return terminated

    def initial_action(self, state, params):
        """The raw action that holds the reset's initiator feed."""
        span = params.I_f_max - params.I_f_min
        return jnp.reshape(2.0 * (state.I_f - params.I_f_min) / span - 1.0, (1,))

    @canonical_reset
    def reset_env(
        self, key: chex.PRNGKey, params: UnstableCSTRParams = None
    ) -> Tuple[jnp.ndarray, UnstableCSTRState]:
        """Established operation (charter rule 17): the reactor on its steady
        state at the setpoint, the initiator where that needs it, as the PID
        holds it [L1]. A stream starts on a grade drawn from ``grades``, a
        window on its setpoint's. The scenario's event comes later."""
        if params is None:
            params = self.default_params
        event_key, feed_key = jax.random.split(key)
        grade = draw_grade(jax.random.fold_in(key, self._GRADE), params)
        phase = jax.random.uniform(feed_key, minval=0.0, maxval=2.0 * jnp.pi)
        T = jnp.asarray(params.T_setpoint + grade)
        T_f = feed_temperature(phase, params, 0.0)
        I, M, I_f = steady_state(T, params.replace(T_feed=T_f))
        lo, hi = params.event_window
        event_at = jax.random.uniform(event_key, minval=lo, maxval=hi)
        state = UnstableCSTRState(
            time=0,
            I=I,
            M=M,
            T=T,
            target_T=T,
            I_f=I_f,
            event_at=event_at,
            feed_phase=phase,
            event_until=event_at + params.event_hold,
            event_size=event_sizes(params),
            grade=grade,
        )
        return self.get_obs(state, params), state

    def restart_plant(
        self, key: chex.PRNGKey, state: UnstableCSTRState, params: UnstableCSTRParams
    ) -> UnstableCSTRState:
        """A trip's restart (``base.failure_kernel``): established operation for
        the world the plant meets on its next step, which is ``state``'s, not a
        fresh draw's: at the setpoint now, on the grade the plant held (a trip
        does not change it), for the feed's wander now and a running upset's
        warming, lost efficiency and flow (audit tasks-process-4)."""
        if len(params.grades) > 1:
            params = params.replace(grades=(state.grade,))
        fresh = self.reset_env(key, params)[1]
        second = state.time * params.delta_t
        T, T_f, f, scale = events(state, params, second, wander_second(state, params))
        I, M, I_f = steady_state(T, params, extra=(T_f, f, scale))
        restarted = fresh.replace(I=I, M=M, T=T, I_f=I_f)
        return canonical_dtypes(
            restarted.replace(actuator_held=self.initial_action(restarted, params))
        )

    def start_event(
        self, state: UnstableCSTRState, key, params: UnstableCSTRParams
    ) -> UnstableCSTRState:
        """The stream's event hook (docs/proposals/long-strata.md, S1). A
        setpoint move is a grade change: the plant's grade moves to another of
        ``grades``, drawn by ``key``, and holds there; an upset running then
        runs on to its return. Any other upset starts now with the scenario's
        size, and returns ``event_hold`` seconds later."""
        now = state.time * params.delta_t
        upset = state.replace(
            event_at=now,
            event_until=now + params.event_hold,
            event_size=event_sizes(params),
        )
        moved = state.replace(grade=draw_grade(key, params, state.grade))
        return jax.tree_util.tree_map(
            lambda a, b: jnp.where(params.setpoint_step != 0.0, a, b), moved, upset
        )

    def action_space(self, params: UnstableCSTRParams | None = None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1.0]), high=jnp.array([1.0]), shape=(1,), dtype=jnp.float32
        )

    def observation_space(self, params: UnstableCSTRParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: UnstableCSTRParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(UnstableCSTRState.__dataclass_fields__), dtype=jnp.float32
        )

    def render(self, screen, state, params, frames, clock):
        frames, screen, clock = self.render_car(screen, state, params, frames, clock)
        return frames, screen, clock
