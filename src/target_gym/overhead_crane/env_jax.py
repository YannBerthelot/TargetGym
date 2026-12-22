from typing import Tuple

import chex
import jax.numpy as jnp
from gymnax.environments import environment, spaces

from target_gym.base import (
    FieldReading,
    actuate,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.expert_access import RegistryExperts
from target_gym.overhead_crane.env import (
    SUBSTEPS,
    CraneParams,
    CraneState,
    check_is_terminal,
    compute_next_state,
    compute_reward,
    compute_reward_terms,
    draw_move,
    get_obs,
)


class OverheadCrane(RegistryExperts, environment.Environment[CraneState, CraneParams]):
    """A bridge crane's trolley moving a load to its set-down spot and holding it.

    Observation (5,): [trolley x (m), drive speed (m/s), rope L (m), rope angle
    (rad), target x (m)]
    Action      (1,): the drive's speed reference, raw in [-1, 1] -> +-v_max,
    through the drive's ramp (``actuator_rate``)
    """

    registry_name: str = "overhead_crane"
    #: What a trip's restart carries over (``base.failure_kernel``): the move,
    #: its set-down spot and the rope the load hangs on, which the scenario drew
    #: and no policy chooses (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = ("target", "L")
    obs_value_index: int = 0
    tracked_names: tuple = ("trolley x (m)",)
    obs_target_index: int = 4

    #: The instruments (PHYSICS.md, Readings): the laser range sensor's 1.2 cm
    #: resolution [S08]; the drive's speed, the hoist encoder and the camera's
    #: angle ours.
    readings: tuple = (
        FieldReading("x", sigma=0.0, step=0.012),
        FieldReading("v", sigma=0.002),
        FieldReading("L", sigma=0.0, step=0.01),
        FieldReading("theta", sigma=0.001),
    )

    def __init__(self, integration_method: str = f"rk4_{SUBSTEPS}"):
        # RK4 at five 10 ms substeps (PHYSICS.md, Model) is the plant. Another
        # substep count or integrator (env.integrate) checks its numerics.
        family, _, count = integration_method.rpartition("_")
        if not family or not count.isdigit() or int(count) < 1:
            raise ValueError(
                f"overhead_crane: an integration setting is <method>_<N>, "
                f"got {integration_method!r}"
            )
        self.obs_shape = (5,)
        self.integration_method = integration_method

    def restart_plant(self, key, state, params):
        """A trip's restart: the move made again from ``x_start``, the pick drawn
        afresh on the rope the load hangs on, so its swing fits that rope."""
        return self.reset_env(key, params.replace(rope=(state.L, state.L)))[1]

    @property
    def default_params(self) -> CraneParams:
        return CraneParams()

    def compute_reward(self, state, params):
        return compute_reward(state, params)

    def reward_terms(self, state, params, tripped=None):
        return compute_reward_terms(state, params, tripped=tripped)

    def step_env(self, key: chex.PRNGKey, state: CraneState, action, params=None):
        if params is None:
            params = self.default_params
        applied, state = actuate(self, state, jnp.reshape(action, (1,)), params)
        new_state = compute_next_state(
            applied[0], state, params, self.integration_method
        )
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    @measured_obs
    def get_obs(self, state: CraneState, params: CraneParams = None):
        return get_obs(state, self.default_params if params is None else params)

    def is_terminated(self, state, params) -> jnp.ndarray:
        return check_is_terminal(state, params)

    def initial_action(self, state, params):
        """The raw reference that holds the reset's trolley speed."""
        return jnp.reshape(state.ref / params.v_max, (1,))

    @canonical_reset
    def reset_env(
        self, key: chex.PRNGKey, params: CraneParams = None
    ) -> Tuple[jnp.ndarray, CraneState]:
        """A pick: the trolley at rest at ``x_start``, the set-down spot a drawn
        distance along the rail, the load hanging at rest, or swinging after an
        off-centre pick."""
        if params is None:
            params = self.default_params
        D, L, theta, omega = draw_move(key, params)
        zero = jnp.zeros(())
        state = CraneState(
            time=0,
            x=jnp.asarray(params.x_start, jnp.float32),
            v=zero,
            a=zero,
            theta=theta,
            omega=omega,
            ref=zero,
            L=L,
            target=params.x_start + D,
        )
        return self.get_obs(state, params), state

    def action_space(self, params=None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1.0]), high=jnp.array([1.0]), shape=(1,), dtype=jnp.float32
        )

    def observation_space(self, params) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(CraneState.__dataclass_fields__), dtype=jnp.float32
        )
