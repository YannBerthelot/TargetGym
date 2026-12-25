"""
JAX-compatible close-patrol (formation-keeping) environments.

Two task variants share the same two-aircraft physics and reward; they differ
only in what the follower observes:

  - :class:`PlanePatrol`            — full relative state (position + velocity
                                       of the lead in its body frame);
  - :class:`PlanePatrolRangeBearing`: partial, range + bearing to the lead only.

The lead is scripted (the 3D heading expert on a route of turns); the follower is
the learning agent.  See :mod:`.env` for the
transition, slot geometry, reward and observation functions.
"""

import chex
import jax
import jax.numpy as jnp
from gymnax.environments import environment, spaces

from target_gym.base import (
    ChannelReading,
    FieldReading,
    actuate,
    canonical_dtypes,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.expert_access import RegistryExperts
from target_gym.patrol.env import (
    N_LEAD_LEGS,
    PatrolParams,
    PatrolState,
    WakeSurfParams,
    check_is_terminal_patrol,
    clear_spawn,
    compute_next_state_patrol,
    compute_reward_patrol,
    compute_reward_terms_patrol,
    compute_reward_terms_wake_surf,
    compute_reward_wake_surf,
    desired_slot_position,
    get_obs_full,
    get_obs_range_bearing,
    initial_wake,
    lead_cruise_speed,
    lead_leg,
    make_cruise_state,
    station_distance,
    wake_sink,
)
from target_gym.patrol.rendering import _render
from target_gym.plane.dynamics import (
    BANK_DEMAND_MAX,
    LATERAL,
    LONGITUDINAL,
    PITCH_DEMAND_MAX,
    POSITION,
    instruments,
)
from target_gym.plane.stream_events import (
    fuel_for,
    in_stream,
    sortie_key,
    sortie_mass,
)
from target_gym.plane3d.dynamics import read_angles_3d
from target_gym.plane3d.experts import Plane3DGuidanceState
from target_gym.video import SavesVideo

#: The follower's own instruments, and the lead's over the datalink. Their
#: velocities give both aircraft's gamma and psi (``read_angles_3d``).
_FOLLOWER = instruments(LONGITUDINAL + LATERAL + POSITION, "follower.")
_LEAD_VELOCITY = instruments(("x_dot", "y_dot", "z_dot"), "lead.")
_LEAD_FIX = instruments(POSITION, "lead.")
#: The lead's baro altitude as its Mode S and ADS-B reports give it, coded in
#: 25 ft steps [patrol/REALITY.md, N1]. Rounding, not white noise: it is the one
#: altitude path behind ``lead.z`` and the elevation channel, whose scatter at
#: 250 m is ``25 ft / sqrt(12) / 250 m``, 0.0088 rad, falling as 1/range.
_LEAD_MODE_S_ALTITUDE = FieldReading("lead.z", sigma=0.2, step=25 * 0.3048)
#: The lead's position as ADS-B In receives it: the lead's GNSS fix, as
#: ``patrol``'s, reported in 5.1 m steps [patrol/REALITY.md, N1].
_LEAD_ADSB_FIX = tuple(
    FieldReading(f"lead.{f}", sigma=0.27, step=5.1) for f in ("x", "y")
)
#: The lead's velocity as ADS-B In receives it: its ground velocity, read as
#: ``patrol``'s, broadcast in 1 kt a horizontal component and 64 ft/min of
#: vertical rate [patrol/REALITY.md, D1].
_LEAD_ADSB_VELOCITY = (
    FieldReading("lead.x_dot", sigma=0.03, step=1852.0 / 3600.0),
    FieldReading("lead.y_dot", sigma=0.03, step=1852.0 / 3600.0),
    FieldReading("lead.z_dot", sigma=0.03, step=64 * 0.3048 / 60.0),
)


def _read_angles(state: PatrolState, params: PatrolParams) -> PatrolState:
    """Both aircraft's gamma and psi, from their measured velocities."""
    return state.replace(
        follower=read_angles_3d(state.follower, params),
        lead=read_angles_3d(state.lead, params),
    )


def spawn_point(slot, lead, noise, params):
    """A follower's spawn ``(x, y, z)`` near ``slot`` with the drawn offset
    ``noise``, kept one spawn sigma outside the separation from ``lead``
    (``clear_spawn``), so no reset starts inside it and trips at step 0."""
    clearance = params.min_separation + params.follower_spawn_noise
    return clear_spawn(slot, (lead.x, lead.y, lead.z), noise, clearance)


def trim_action(aircraft):
    """The action that holds ``aircraft``'s throttle, attitude and bank, in the
    patrol's [-1, 1] units (``decode_action``)."""
    return jnp.stack(
        [
            2.0 * aircraft.power - 1.0,
            aircraft.theta / PITCH_DEMAND_MAX,
            aircraft.phi / BANK_DEMAND_MAX,
        ],
        axis=-1,
    )


class _PlanePatrolBase(
    RegistryExperts, SavesVideo, environment.Environment[PatrolState, PatrolParams]
):
    """Shared machinery for the close-patrol tasks.

    Subclasses set ``obs_shape``, ``obs_value_index``, ``obs_target_index`` and
    implement :meth:`get_obs`.
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = (
        "lead",
        "lead_memory",
        "slot_back",
        "slot_right",
        "slot_up",
        "lead_turn_rate",
        "lead_turn_schedule",
        "gust_history",
        "gust_own",
        "wake_history",
    )
    #: Runs as a continuing plant (``target_gym.stream``): sorties renew with a
    #: held mass, and the lead's route cycles on whole routes.
    STREAM_READY = True

    render_plane = classmethod(_render)
    screen_width = 600
    screen_height = 400
    task_type: str = "patrol"

    def __init__(self, integration_method: str = "rk4_1"):
        self.integration_method = integration_method
        self.positions_history_xz = []
        self.positions_history_xy = []
        # The scripted lead's memory at reset, in the types it comes back with.
        self._lead_memory = jax.tree.map(
            lambda x: jnp.asarray(x, jnp.float32), Plane3DGuidanceState()
        )

    def initial_action(self, state, params):
        """Where the reset leaves the follower's controls, which doing nothing
        holds: its throttle at its power, its pitch demand at its attitude, its
        bank demand at its bank (``make_cruise_state``; the spawn matches the
        lead's velocity and heading, untrimmed)."""
        return trim_action(state.follower)

    @property
    def default_params(self) -> PatrolParams:
        # The scored configuration, for both observation variants.
        return PatrolParams(max_steps_in_episode=200)

    # -- to be provided by subclasses --------------------------------------
    def _observe(self, state: PatrolState) -> jnp.ndarray:
        raise NotImplementedError

    def station_height(self, drawn, lead, slot_back, params):
        """The slot's height above the lead, in metres: the one drawn."""
        return drawn

    @measured_obs
    def get_obs(self, state: PatrolState, params: PatrolParams = None) -> jnp.ndarray:
        return self._observe(_read_angles(state, params))

    # -- core --------------------------------------------------------------
    def compute_reward(self, state, params):
        return compute_reward_patrol(state, params)

    def reward_terms(self, state, params, tripped=None):
        # ``tripped`` marks a measured copy, whose psi are the measured tracks.
        if tripped is not None:
            state = _read_angles(state, params)
        return compute_reward_terms_patrol(state, params, tripped=tripped)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: PatrolState,
        action: jnp.ndarray,
        params: PatrolParams = None,
    ):
        if params is None:
            params = self.default_params

        action, state = actuate(self, state, action.reshape((3,)), params)
        new_state, metrics = compute_next_state_patrol(
            action,
            state,
            params,
            integration_method=self.integration_method,
            key=key,
        )
        # A crash is part of the kernel: the step is charged the trip cost and
        # the flight restarts at once, or is lost (``terminated``) with
        # ``params.continuing = False`` (``base.finish_step``).
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params, metrics=metrics
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    def is_terminated(self, state: PatrolState, params: PatrolParams) -> jax.Array:
        """Natural termination only; the time limit is gymnax's ``is_truncated``."""
        terminated, _ = check_is_terminal_patrol(state, params, xp=jnp)
        return terminated

    @canonical_reset
    def reset_env(self, key: chex.PRNGKey, params: PatrolParams = None):
        if params is None:
            params = self.default_params
        (
            key,
            alt_key,
            hdg_key,
            turn_key,
            back_key,
            right_key,
            up_key,
            noise_key,
        ) = jax.random.split(key, 8)

        # Lead cruise setpoints.
        lead_alt = jax.random.uniform(
            alt_key,
            minval=params.target_altitude_range[0],
            maxval=params.target_altitude_range[1],
        )
        lead_heading = jax.random.uniform(
            hdg_key,
            minval=params.target_heading_range[0],
            maxval=params.target_heading_range[1],
        )
        # One turn rate per leg of the route, drawn once and cycled.
        lead_turn_schedule = jax.random.uniform(
            turn_key,
            shape=(N_LEAD_LEGS,),
            minval=params.lead_turn_rate_range[0],
            maxval=params.lead_turn_rate_range[1],
        )
        lead_turn_rate = lead_turn_schedule[0]

        # Slot geometry (constant over the episode).
        slot_back = jax.random.uniform(
            back_key,
            minval=params.slot_back_range[0],
            maxval=params.slot_back_range[1],
        )
        slot_right = jax.random.uniform(
            right_key,
            minval=params.slot_right_range[0],
            maxval=params.slot_right_range[1],
        )
        # On either side of the lead, at random: the range is the offset's size.
        side = jnp.where(jax.random.bernoulli(jax.random.fold_in(right_key, 1)), 1, -1)
        slot_right = side * slot_right
        slot_up = jax.random.uniform(
            up_key, minval=params.slot_up_range[0], maxval=params.slot_up_range[1]
        )

        # In a stream a reset is a sortie: each aircraft draws its mass
        # (long-strata S1b). A window keeps the scored configuration's.
        lead_mass, follower_mass = (
            in_stream(
                params,
                sortie_mass(jax.random.fold_in(sortie_key(key), seat), params),
                params.initial_mass,
            )
            for seat in (0, 1)
        )
        # An airliner pair cruises under the heavier aircraft's recommended
        # maximum altitude (``WakeSurfParams.ceiling_levels``): the level drawn
        # in the band is moved into the part of it under that ceiling. The
        # Hornet's band has no such ceiling in it.
        if getattr(params, "ceiling_levels", None) is not None:
            low, high = params.target_altitude_range
            top = jnp.minimum(
                high,
                jnp.interp(
                    jnp.maximum(lead_mass, follower_mass),
                    jnp.asarray(params.ceiling_masses),
                    jnp.asarray(params.ceiling_levels),
                ),
            )
            lead_alt = low + (lead_alt - low) * (top - low) / (high - low)
        speed = lead_cruise_speed(lead_alt, params)
        lead = make_cruise_state(
            x=0.0,
            y=0.0,
            z=lead_alt,
            psi=lead_heading,
            speed=speed,
            params=params,
            target_altitude=lead_alt,
            target_heading=lead_heading,
            **_loaded(lead_mass, params),
        )
        slot_up = self.station_height(slot_up, lead, slot_back, params)

        # Provisional state to compute the world-frame slot position.
        provisional = PatrolState(
            follower=lead,
            lead=lead,
            lead_memory=self._lead_memory,
            wake_history=initial_wake(lead, params),
            slot_back=slot_back,
            slot_right=slot_right,
            slot_up=slot_up,
            lead_turn_rate=lead_turn_rate,
            lead_turn_schedule=lead_turn_schedule,
            time=0,
        )
        slot_x, slot_y, slot_z = desired_slot_position(provisional)

        # Spawn the follower at the slot + isotropic noise, matching lead
        # velocity/heading so the episode starts solvable but untrimmed, and
        # never inside the separation (``spawn_point``).
        noise = params.follower_spawn_noise * jax.random.normal(noise_key, (3,))
        spawn_x, spawn_y, spawn_z = spawn_point(
            (slot_x, slot_y, slot_z), lead, noise, params
        )
        follower = make_cruise_state(
            x=spawn_x,
            y=spawn_y,
            z=spawn_z,
            psi=lead_heading,
            speed=speed,
            params=params,
            target_altitude=lead_alt,
            target_heading=lead_heading,
            **_loaded(follower_mass, params),
        )

        state = provisional.replace(follower=follower)
        return self.get_obs(state, params), state

    def start_event(self, state: PatrolState, key, params: PatrolParams):
        """The stream's event hook (docs/proposals/long-strata.md, S1b): a new
        sortie, the pair in cruise on a fresh route and station, each aircraft
        at a fresh mass, in the air the last sortie left (its gusts) and on the
        same clocks. The patrol has no other event."""
        fresh = self.reset_env(key, params)[1]
        return fresh.replace(
            time=state.time,
            sensor_key=state.sensor_key,
            gust_history=state.gust_history,
            gust_own=state.gust_own,
            lead_turn_rate=fresh.lead_turn_schedule[lead_leg(state.time, params)],
            lead=fresh.lead.replace(time=state.lead.time),
            follower=fresh.follower.replace(time=state.follower.time),
        )

    def restart_plant(self, key: chex.PRNGKey, state: PatrolState, params):
        """After a trip the scripted lead flies on (``OUTSIDE_WORLD``), so the
        follower re-forms on it: at its slot plus the spawn noise, at the
        lead's heading and cruise speed, with its clock running on so the
        turbulence it meets is the one it would have met (long-strata S2)."""
        fresh = self.reset_env(key, params)[1]
        noise = params.follower_spawn_noise * jax.random.normal(
            jax.random.fold_in(key, 1), (3,)
        )
        lead = state.lead
        spawn_x, spawn_y, spawn_z = spawn_point(
            desired_slot_position(state), lead, noise, params
        )
        follower = make_cruise_state(
            x=spawn_x,
            y=spawn_y,
            z=spawn_z,
            psi=lead.psi,
            speed=lead_cruise_speed(lead.target_altitude, params),
            params=params,
            target_altitude=state.follower.target_altitude,
            target_heading=state.follower.target_heading,
            # In a stream the sortie's mass, which the burn never lowers.
            mass=in_stream(params, state.follower.m, params.initial_mass),
            fuel=in_stream(params, state.follower.fuel, params.initial_fuel_quantity),
        ).replace(time=state.follower.time)
        return canonical_dtypes(fresh.replace(follower=follower))

    # -- rendering / video -------------------------------------------------
    def render(self, screen, state: PatrolState, params: PatrolParams, frames, clock):
        return self.render_plane(screen, state, params, frames, clock)

    # -- expert ------------------------------------------------------------

    # -- spaces ------------------------------------------------------------
    def action_space(self, params: PatrolParams | None = None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1.0, -1.0, -1.0]),
            high=jnp.array([1.0, 1.0, 1.0]),
            shape=(3,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: PatrolParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: PatrolParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(PatrolState.__dataclass_fields__), dtype=jnp.float32
        )


class PlanePatrol(_PlanePatrolBase):
    """Close patrol with full relative-state observation (26 values).

    Observation layout — see :func:`target_gym.patrol.env.get_obs_full`.
    Action (3,): [throttle, pitch demand, bank demand], each in [-1, 1].
    """

    obs_value_index: int = 24  # slot_error
    tracked_names: tuple = ("slot error (m)",)
    obs_target_index: int = 25  # constant 0
    task_type: str = "patrol"
    registry_name: str = "patrol"

    # PHYSICS.md section on readings.
    readings: tuple = (
        *_FOLLOWER,
        *_LEAD_FIX,
        *instruments(("z",), "lead."),
        *_LEAD_VELOCITY,
    )

    def __init__(self, integration_method: str = "rk4_1"):
        super().__init__(integration_method)
        self.obs_shape = (26,)

    def _observe(self, state: PatrolState) -> jnp.ndarray:
        return get_obs_full(state, xp=jnp)


class PlanePatrolRangeBearing(_PlanePatrolBase):
    """Close patrol with partial (range + bearing) observation (24 values): the
    lead in range and bearing, and its broadcast velocity.

    Observation layout: see :func:`target_gym.patrol.env.get_obs_range_bearing`.
    Action (3,): [throttle, pitch demand, bank demand], each in [-1, 1].
    """

    obs_value_index: int = 19  # measured range
    tracked_names: tuple = ("measured range (m)",)
    obs_target_index: int = 20  # commanded slot range
    task_type: str = "patrol"
    registry_name: str = "patrol_range_bearing"

    # PHYSICS.md section on readings. The wingman reads the lead as ADS-B In does:
    # its position fix in 5.1 m steps, its baro altitude in 25 ft steps and its
    # broadcast velocity in 1 kt and 64 ft/min. Range, azimuth and elevation are
    # worked out from the fixes, so they inherit both; the tracked value is that
    # same range, not a second instrument.
    readings: tuple = (
        *_FOLLOWER,
        *_LEAD_ADSB_FIX,
        _LEAD_MODE_S_ALTITUDE,
        *_LEAD_ADSB_VELOCITY,
    )

    def __init__(self, integration_method: str = "rk4_1"):
        super().__init__(integration_method)
        self.obs_shape = (24,)

    def _observe(self, state: PatrolState) -> jnp.ndarray:
        return get_obs_range_bearing(state, xp=jnp)


class WakeSurf(PlanePatrol):
    """``wake_surf``: wake-energy retrieval. An A320 follower holds a station
    3 km behind an A320 lead, in the lead's upwash, as Airbus's fello'fly did
    with two A350s (patrol/REALITY.md, patrol/PHYSICS.md).

    The observation is the patrol's 26 values, the tracked one the distance to
    the station across the wake. The station it gives is a prediction: the
    lead's track and the follower's wind estimate times the time in trail, so
    off across the track by that estimate's error, held over a window. The
    wake itself drifts with the air the lead left it in. The cost is the
    along-track tolerance and the follower's operator cost, fuel and time by
    the cost index: the less thrust the lead's upwash leaves the follower
    needing, the less it pays. The 30 m across the wake is a reported band.
    The upwash grows toward the near vortex, a span inboard of the station;
    passing through it trips the plant, as does a bank past 60 deg.

    Action (3,): [throttle, pitch demand, bank demand], each in [-1, 1].
    """

    registry_name: str = "wake_surf"
    tracked_names: tuple = ("distance across the wake (m)",)
    #: The patrol's instruments, and the station's lateral offset as given: a
    #: unit draw held for a 30-minute window, which ``get_obs`` scales by the
    #: wind estimate's error and the time in trail (patrol/PHYSICS.md).
    readings: tuple = (
        *PlanePatrol.readings,
        ChannelReading(17, sigma=1.0, interval=1800.0),
    )

    def get_obs(self, state: PatrolState, params: PatrolParams = None) -> jnp.ndarray:
        params = self.default_params if params is None else params
        obs = super().get_obs(state, params)
        # The time in trail the pair is assigned: its distance at the lead's
        # scheduled speed. A reading adds the episode's draw alone, so it may
        # not follow the plant's own state (the lead's speed in its gusts).
        scheduled = lead_cruise_speed(state.lead.target_altitude, params)
        in_trail = state.slot_back / scheduled
        error = (obs[17] - state.slot_right) * params.wind_estimate_sigma * in_trail
        # The follower's place from the lead is read as it is, so its offset
        # from a station moved by ``error`` moves the other way.
        right = obs[11] - error
        across = jnp.sqrt(right**2 + obs[12] ** 2 + 1e-8)
        obs = obs.at[17].set(state.slot_right + error).at[11].set(right)
        return obs.at[24].set(across)

    # Written over the measured observation, so ``true_obs`` is told where the
    # plant's own is: the patrol's, on this task's ``_observe``.
    get_obs.__wrapped__ = PlanePatrol.get_obs.__wrapped__

    def station_height(self, drawn, lead, slot_back, params):
        """On the vortex plane: below the lead by its wake's sink."""
        return -wake_sink(lead, slot_back, params)

    def _observe(self, state: PatrolState) -> jnp.ndarray:
        # The tracked distance is the one the box reads, across the wake.
        return get_obs_full(state, xp=jnp).at[24].set(station_distance(state))

    @property
    def default_params(self) -> WakeSurfParams:
        # The scored configuration: 30 min of cruise in trail (ours: one renewal
        # window of a long-haul pairing).
        return WakeSurfParams(max_steps_in_episode=1800)

    def compute_reward(self, state, params):
        return compute_reward_wake_surf(state, params)

    def reward_terms(self, state, params, tripped=None):
        if tripped is not None:
            state = _read_angles(state, params)
        return compute_reward_terms_wake_surf(state, params, tripped=tripped)


def _loaded(mass, params):
    """``make_cruise_state``'s mass and fuel for an aircraft of all-up ``mass``:
    a stream's sortie, or the scored configuration in a window."""
    fuel = in_stream(params, fuel_for(mass, params), params.initial_fuel_quantity)
    return dict(mass=mass, fuel=fuel)
