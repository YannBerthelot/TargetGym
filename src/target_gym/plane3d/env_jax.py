"""
JAX-compatible 3D airplane environments.

Three task variants sharing the same 3D physics:
  - Plane3DHeading:  reach and follow a target heading at a target altitude
  - Plane3DCircle:   fly a circle of given radius at a target altitude
  - Plane3DFigureEight: fly a figure-8 (lemniscate) at a target altitude

Actions: throttle, pitch demand, bank demand, held for the step. A fixed inner
loop in the plant flies the surfaces to the demands; a policy does not touch them.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from gymnax.environments import environment, spaces

from target_gym import reward as R
from target_gym.base import (
    actuate,
    canonical_dtypes,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.expert_access import RegistryExperts
from target_gym.plane.dynamics import (
    BANK_DEMAND_MAX,
    LATERAL,
    LONGITUDINAL,
    PITCH_DEMAND_MAX,
    POSITION,
    STICK_TRAVEL,
    instruments,
    overspeed,
    total_wind_3d,
    trim_level,
    trim_stick,
)
from target_gym.plane.stream_events import (
    carry,
    event_kind,
    fuel_for,
    in_stream,
    pick,
    sortie_key,
    sortie_mass,
    start_zone,
)
from target_gym.plane3d import hold
from target_gym.plane3d.dynamics import read_angles_3d
from target_gym.plane3d.env import (
    _RACETRACK_LEG,
    PlaneParams3D,
    PlaneState3D,
    airspeed_3d,
    assigned_cas_3d,
    assigned_tas_3d,
    check_is_terminal_3d,
    compute_next_state_3d,
    compute_reward_circle,
    compute_reward_figure8,
    compute_reward_heading,
    compute_reward_racetrack_v1,
    compute_reward_terms_circle,
    compute_reward_terms_figure8,
    compute_reward_terms_heading,
    get_obs_circle,
    get_obs_figure8,
    get_obs_heading,
    heading_3d,
    wrap_angle,
)
from target_gym.plane3d.rendering import _render
from target_gym.utils import compute_norm_from_coordinates
from target_gym.video import SavesVideo


class _Airplane3DBase(
    RegistryExperts, SavesVideo, environment.Environment[PlaneState3D, PlaneParams3D]
):
    """
    Base class for all 3D airplane environments.

    Subclasses must set:
      - obs_shape
      - obs_value_index, obs_target_index
    and implement:
      - compute_reward(state, params)
      - _terms(state, params, tripped=None), the task's reward terms
      - _observe(state, params)
      - _reset_targets(key, params) -> dict of target fields
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    #: The mass is the sortie's: in a stream it is held (S1b), drawn from the
    #: stream's seed, so the outside world; in a window the burn moves it, and a
    #: restart keeps what was burned.
    OUTSIDE_WORLD = (
        "target_altitude",
        "target_heading",
        "target_x",
        "target_y",
        "target_radius",
        "target_half_leg",
        "clearance_time",
        "zone_start",
        "zone_end",
        "zone_sigma",
        "mean_wind_x",
        "mean_wind_y",
        "m",
        "fuel",
    )
    #: Carried through a trip but the policy's: the gust, whose Dryden filter
    #: runs on the aircraft's airspeed, and a vector's size, the turn from the
    #: heading flown when it came.
    RECORDS = ("gust_x", "gust_y", "gust_z", "heading_change")
    #: Runs as a continuing plant (``target_gym.stream``): sorties renew with a
    #: held mass, turbulence zones and vectors are events carrying their own
    #: size, the steady wind lags a switch, the patterns are closed shapes.
    STREAM_READY = True
    #: What a new sortie flies into: the weather carries on (S1b).
    WEATHER = (
        "zone_start",
        "zone_end",
        "zone_sigma",
        "gust_x",
        "gust_y",
        "gust_z",
        "mean_wind_x",
        "mean_wind_y",
    )

    render_plane = classmethod(_render)
    screen_width = 600
    screen_height = 400

    # PHYSICS.md section on readings; gamma and psi follow from the velocities.
    # The path tasks add the GNSS fix, which the heading task has no use for.
    readings: tuple = instruments(LONGITUDINAL + LATERAL + POSITION)

    def __init__(self, integration_method: str = "rk4_1", observe_wind: bool = False):
        # observe_wind=False -> wind is a hidden disturbance (POMDP);
        # observe_wind=True  -> (wind_x, wind_y, wind_z) appended to the obs
        #                       (fully-observable baseline).
        self.observe_wind = observe_wind
        self.positions_history_xz = []
        self.positions_history_xy = []
        self.integration_method = integration_method

    def _append_wind(self, obs, state, params):
        """Append the realized wind to *obs* when ``observe_wind`` is set."""
        if not self.observe_wind:
            return obs
        # Realized wind = steady mean + altitude shear + current gust.
        wx, wy, wz = total_wind_3d(
            state.z, state.gust_x, state.gust_y, state.gust_z, params
        )
        return jnp.concatenate([obs, jnp.array([wx, wy, wz])])

    @property
    def default_params(self) -> PlaneParams3D:
        return PlaneParams3D()

    def reward_terms(self, state, params, tripped=None):
        # ``tripped`` marks a measured copy, whose psi is the measured track.
        if tripped is not None:
            state = read_angles_3d(state, params)
        return self._terms(state, params, tripped=tripped)

    @measured_obs
    def get_obs(self, state: PlaneState3D, params: PlaneParams3D = None):
        state = read_angles_3d(state, params)
        return self._append_wind(self._observe(state, params), state, params)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: PlaneState3D,
        action: jnp.ndarray,
        params: PlaneParams3D = None,
    ):
        if params is None:
            params = self.default_params
        params = self._in_wind(state, params)

        # Not every learner squashes, so a raw action past the box acts as the
        # bound rather than as a command the plant could never receive.
        action, state = actuate(self, state, jnp.asarray(action).reshape((3,)), params)
        power, pitch, bank = jnp.clip(action, -1.0, 1.0)
        power = (power + 1) / 2  # [-1, 1] -> [0, 1]

        new_state, metrics = compute_next_state_3d(
            power,
            pitch * PITCH_DEMAND_MAX,  # [-1, 1] -> +/-15 deg
            bank * BANK_DEMAND_MAX,  # [-1, 1] -> +/-45 deg
            state,
            params,
            integration_method=self.integration_method,
            key=key,
        )
        # A crash is part of the kernel: the step is charged the trip cost and
        # the flight restarts at once, or is lost (``terminated``) with
        # ``params.continuing = False`` (``base.finish_step``).
        # The VMO/MMO warning [TCDS item 10], reported, never a trip when
        # amended.
        warning = overspeed(airspeed_3d(new_state, params), new_state.z, params)
        new_state = self._next_clearance(key, new_state, params)
        new_state, reward, terminated, info = finish_step(
            self, key, state, new_state, params, metrics=metrics, overspeed=warning
        )
        new_state = new_state.replace(
            mean_wind_x=jnp.asarray(params.wind_x, jnp.float32),
            mean_wind_y=jnp.asarray(params.wind_y, jnp.float32),
        )
        return self.get_obs(new_state, params), new_state, reward, terminated, info

    def _in_wind(self, state, params):
        """``params`` with the steady wind the aircraft is in: a window's own,
        and in a stream the scenario's reached as a first-order lag of
        ``wind_tau`` from the wind it was in, so a switch never jumps it (as the
        other plants' regime levels move; long-strata S1)."""
        a = jnp.exp(-params.delta_t / jnp.maximum(params.wind_tau, params.delta_t))
        wx = params.wind_x + (state.mean_wind_x - params.wind_x) * a
        wy = params.wind_y + (state.mean_wind_y - params.wind_y) * a
        return params.replace(
            wind_x=in_stream(params, wx, params.wind_x),
            wind_y=in_stream(params, wy, params.wind_y),
        )

    def start_event(self, state: PlaneState3D, key, params: PlaneParams3D):
        """The stream's event hook (docs/proposals/long-strata.md, S1 and S1b): a
        new sortie, a turbulence zone or the task's own event, by
        ``params.event_mix``. A sortie starts established with a fresh mass, on
        a fresh pattern at a fresh level, in the weather the last one left
        (``WEATHER``) and on the same clocks; a zone starts now with the
        scenario's intensity."""
        k_kind, k_zone, k_task, k_sortie = jax.random.split(key, 4)
        now = state.time * params.delta_t
        start, end, sigma = start_zone(
            state.zone_start, state.zone_end, state.zone_sigma, now, k_zone, params
        )
        zone = state.replace(zone_start=start, zone_end=end, zone_sigma=sigma)
        sortie = carry(self.reset_env(k_sortie, params)[1], state, self.WEATHER)
        task = self._task_event(state, k_task, params)
        return pick(event_kind(k_kind, params), sortie, zone, task)

    def _task_event(self, state, key, params):
        """The task's own event in a stream; a pattern has none."""
        return state

    def restart_plant(self, key, state: PlaneState3D, params: PlaneParams3D):
        """After a crash, the sortie's replacement (long-strata R8; owner,
        2026-11-11): established in cruise at the sortie's level and with its
        mass, on its pattern or heading, all of which the outside world keeps
        (``OUTSIDE_WORLD``), so two policies keep meeting the same sorties. The
        hour of ``restart_steps`` prices the gap. ``plane/REALITY.md`` names no
        post-trip state: no source has a trip end a flight."""
        level = state.target_altitude
        here = params.replace(
            stream_mode=False,
            target_altitude_range=(level, level),
            initial_altitude_range=(level, level),
            initial_altitude_offset_range=(0.0, 0.0),
            initial_mass=state.m,
            **self._on_pattern(state),
        )
        fresh = self._fresh(key, here, state)
        return canonical_dtypes(self._placed(fresh, state, key))

    def _fresh(self, key, params, state):
        """A reset under ``params``, which put it on ``state``'s pattern."""
        return self.reset_env(key, params)[1]

    def _on_pattern(self, state):
        """The parameters that put a reset on ``state``'s pattern."""
        return {}

    def _placed(self, fresh, state, key):
        """``fresh`` moved onto ``state``'s pattern where params cannot say it."""
        return fresh

    def _next_clearance(self, key, state, params):
        """The state after ATC's clearance for this step, if any (the heading
        task's vectors); the other tasks have none."""
        return state

    def is_terminated(self, state: PlaneState3D, params: PlaneParams3D) -> jax.Array:
        """Natural termination only; the time limit is gymnax's ``is_truncated``."""
        terminated, _ = check_is_terminal_3d(state, params, xp=jnp)
        return terminated

    def _reset_common(self, key: chex.PRNGKey, params: PlaneParams3D):
        """Compute shared initial state fields. Returns (remaining_key, base_kwargs)."""
        if params is None:
            params = self.default_params
        # In a stream a reset is a sortie: it draws its mass (long-strata S1b).
        # A window keeps its own.
        mass = in_stream(
            params, sortie_mass(sortie_key(key), params), params.initial_mass
        )
        key, altitude_key, target_altitude_key = jax.random.split(key, 3)

        target_altitude = jax.random.uniform(
            target_altitude_key,
            minval=params.target_altitude_range[0],
            maxval=params.target_altitude_range[1],
        )
        initial_z = jnp.clip(
            target_altitude
            + jax.random.uniform(
                altitude_key,
                minval=params.initial_altitude_offset_range[0],
                maxval=params.initial_altitude_offset_range[1],
            ),
            params.initial_altitude_range[0],
            params.initial_altitude_range[1],
        )
        initial_x_dot = params.initial_x_dot
        initial_y_dot = params.initial_y_dot
        initial_z_dot = params.initial_z_dot
        initial_theta = jnp.deg2rad(params.initial_theta)
        initial_phi = jnp.deg2rad(params.initial_phi)

        V_horiz = compute_norm_from_coordinates(
            jnp.array([initial_x_dot, initial_y_dot + 1e-6])
        )
        initial_gamma = jnp.arcsin(
            initial_z_dot
            / (
                compute_norm_from_coordinates(
                    jnp.array([V_horiz, initial_z_dot + 1e-6])
                )
            )
        )
        initial_alpha = initial_theta - initial_gamma
        initial_psi = jnp.arctan2(initial_y_dot, initial_x_dot)
        # The autopilot engages in trim; ``initial_stick`` is an offset from it.
        trim = trim_stick(V_horiz, initial_z, initial_theta, params)

        base_kwargs = dict(
            x=0.0,
            x_dot=initial_x_dot,
            y=0.0,
            y_dot=initial_y_dot,
            z=initial_z,
            z_dot=initial_z_dot,
            theta=initial_theta,
            theta_dot=jnp.deg2rad(params.initial_theta_dot),
            phi=initial_phi,
            phi_dot=jnp.deg2rad(params.initial_phi_dot),
            psi=initial_psi,
            alpha=initial_alpha,
            gamma=initial_gamma,
            m=mass,  # fuel is a component of it, not an addition
            power=params.initial_power,
            stick=trim + jnp.deg2rad(params.initial_stick),
            aileron=jnp.deg2rad(params.initial_aileron),
            fuel=in_stream(
                params, fuel_for(mass, params), params.initial_fuel_quantity
            ),
            time=0,
            target_altitude=target_altitude,
            pitch_integ=trim / STICK_TRAVEL,
            zone_sigma=jnp.asarray(params.turbulence_sigma, jnp.float32),
            mean_wind_x=jnp.asarray(params.wind_x, jnp.float32),
            mean_wind_y=jnp.asarray(params.wind_y, jnp.float32),
        )
        return key, base_kwargs

    def assigned_cas(self, state, params=None):
        """The CAS assigned to ``state`` (``plane3d.env.assigned_cas_3d``)."""
        params = self.default_params if params is None else params
        return assigned_cas_3d(state.target_altitude, params)

    def trim_action(self, state, params=None):
        """The action that holds ``state``'s throttle and pitch, wings level."""
        params = self.default_params if params is None else params
        lever = (state.power - params.idle_power) / (1.0 - params.idle_power)
        return jnp.stack(
            [2.0 * lever - 1.0, state.theta / PITCH_DEMAND_MAX, jnp.zeros(())]
        )

    def _established(self, key, base_kwargs, params, heading, speed=None):
        """``base_kwargs`` established (Amendment 2, rule 17): at the assigned
        level and speed, wings level on ``heading``, in trim, with the episode's
        turbulence zone drawn [BEA447 Figure 24]. ``speed`` is the assigned true
        airspeed where the task has its own (the hold's)."""
        z = base_kwargs["target_altitude"]
        speed = assigned_tas_3d(z, z, params) if speed is None else speed
        theta, stick, power = trim_level(speed, z, base_kwargs["m"], params)
        onset_key, length_key = jax.random.split(key)
        start = jax.random.uniform(
            onset_key,
            minval=params.zone_onset_range[0],
            maxval=params.zone_onset_range[1],
        )
        length = jax.random.uniform(
            length_key,
            minval=params.zone_duration_range[0],
            maxval=params.zone_duration_range[1],
        )
        x_dot = speed * jnp.cos(heading) + params.wind_x
        y_dot = speed * jnp.sin(heading) + params.wind_y
        return dict(
            base_kwargs,
            z=z,
            x_dot=x_dot,
            y_dot=y_dot,
            z_dot=0.0,
            theta=theta,
            theta_dot=0.0,
            phi=0.0,
            phi_dot=0.0,
            # The track, worked out from the velocities as the step does.
            psi=jnp.arctan2(y_dot, x_dot),
            alpha=theta,
            gamma=0.0,
            power=power,
            stick=stick,
            aileron=0.0,
            pitch_integ=stick / STICK_TRAVEL,
            zone_start=start,
            zone_end=start + length,
        )

    def render(self, screen, state: PlaneState3D, params: PlaneParams3D, frames, clock):
        frames, screen, clock = self.render_plane(screen, state, params, frames, clock)
        return frames, screen, clock

    def action_space(self, params: PlaneParams3D | None = None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1.0, -1.0, -1.0]),
            high=jnp.array([1.0, 1.0, 1.0]),
            shape=(3,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: PlaneParams3D) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: PlaneParams3D) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(
            -inf, inf, len(PlaneState3D.__dataclass_fields__), dtype=jnp.float32
        )


#: Folded into a step's key for its heading clearance, apart from its gusts.
_CLEARANCE = 0x48444E47

# ─── Heading task ──────────────────────────────────────


class Plane3DHeading(_Airplane3DBase):
    """
    3D airplane: reach and follow a target heading at a target altitude.

    Observation (15,):
        [x_dot, y_dot, z, z_dot, theta, theta_dot, phi, phi_dot,
         gamma, psi, target_altitude, target_heading, power, stick, aileron]

    Action (3,): [throttle, pitch demand, bank demand] each in [-1, 1]
    """

    obs_value_index: int = 2  # z (altitude)
    tracked_names: tuple = ("altitude (m)",)
    obs_target_index: int = 10  # target_altitude
    obs_index = {
        n: i
        for i, n in enumerate(
            (
                "x_dot", "y_dot", "z", "z_dot", "theta", "theta_dot", "phi",
                "phi_dot", "gamma", "psi", "target_altitude", "target_heading",
                "power", "stick", "aileron", "target_speed", "airspeed",
                "load_factor", "heading",
            )
        )
    }  # fmt: skip
    task_type: str = "heading"
    registry_name: str = "plane3d_heading"
    readings: tuple = instruments(LONGITUDINAL + LATERAL)

    @property
    def default_params(self) -> PlaneParams3D:
        # The scored configuration (Amendment 2, plane3d/PHYSICS.md): heading
        # select from established cruise, 600 s (ours: the longest turn, 180
        # deg at the protected bank, takes 96 to 122 s, then a held heading
        # through the turbulence zone, which starts anywhere in the episode).
        band = 65.0 * 0.3048  # +-65 ft [RVSM A.4.1.4]
        ten = float(np.deg2rad(10.0))  # +-10 deg [ACS]
        return PlaneParams3D(
            max_steps_in_episode=600,
            heading_clearance_period=150.0,
            amended=True,
            turbulence_sigma=0.564,
            zone_onset_range=(0.0, 600.0),
            initial_altitude_offset_range=(0.0, 0.0),
            e_floor_altitude=band,
            e_tol_altitude=band,
            e_floor_heading=ten,
            e_tol_heading=ten,
            # The heading band travels at a 25 deg turn's rate, the AIM's bank
            # with a flight director and the bottom of the family's 25 to 30
            # deg, so any turn the family's autopilots make is inside it
            # [AIM538]; at 30 deg it travelled at the protected bank itself
            # (owner, 2026-11-23).
            holding_bank=float(np.deg2rad(25.0)),
            # Fuel and time inside the bands, as ``plane`` (owner, 2026-11-10).
            economy_weight=1.0,
            rho_floor_tracking=0.0,
            rho_floor=0.0,
            # As the 2D aircraft: the ground is the one trip, priced by us.
            failure_cost=((12192.0 - band) / band) ** 2,
        )

    def __init__(self, integration_method: str = "rk4_1", observe_wind: bool = False):
        super().__init__(integration_method, observe_wind)
        # 18 with the air data (Amendment 2, rule 16), 19 with the IRS heading
        # the vectors are flown on; 22 with the wind sensor.
        self.obs_shape = (22,) if observe_wind else (19,)

    def _next_clearance(self, key, state, params):
        """Every ``heading_clearance_period`` s a new heading over
        ``target_heading_range``; its size is the turn from the heading flown."""
        period = jnp.maximum(params.heading_clearance_period / params.delta_t, 1.0)
        due = (
            (params.heading_clearance_period > 0.0)
            & (state.time > 0)
            & (state.time < params.max_steps_in_episode)
            & (jnp.mod(state.time, period) == 0)
        )
        # The step is folded in, so a caller that keeps one key still gets a
        # new draw at each clearance.
        heading = jax.random.uniform(
            jax.random.fold_in(jax.random.fold_in(key, state.time), _CLEARANCE),
            minval=params.target_heading_range[0],
            maxval=params.target_heading_range[1],
        )
        return state.replace(
            target_heading=jnp.where(due, heading, state.target_heading),
            heading_change=jnp.where(
                due,
                jnp.abs(wrap_angle(heading - heading_3d(state, params))),
                state.heading_change,
            ),
            clearance_time=jnp.where(due, state.time, state.clearance_time),
        )

    def _task_event(self, state, key, params):
        """A vector in a stream (long-strata S1): a new heading drawn over
        ``target_heading_range``, its size the turn from the heading flown, as
        the window's vectors come."""
        heading = jax.random.uniform(
            key,
            minval=params.target_heading_range[0],
            maxval=params.target_heading_range[1],
        )
        return state.replace(
            target_heading=heading,
            heading_change=jnp.abs(wrap_angle(heading - heading_3d(state, params))),
            clearance_time=jnp.asarray(state.time, jnp.float32),
        )

    def _on_pattern(self, state):
        h = state.target_heading
        return dict(target_heading_range=(h, h))

    def compute_reward(self, state, params):
        return compute_reward_heading(state, params)

    def _terms(self, state, params, tripped=None):
        return compute_reward_terms_heading(state, params, tripped=tripped)

    def _observe(self, state, params):
        return get_obs_heading(state, xp=jnp, params=params)

    @canonical_reset
    def reset_env(self, key: chex.PRNGKey, params: PlaneParams3D = None):
        # Established on heading 0, a literal: the window's graph as it was.
        return self._reset_on(key, params, 0.0)

    def _fresh(self, key, params, state):
        """A restart established on the heading it was cleared onto."""

        @canonical_reset
        def on_heading(env, k, p):
            return env._reset_on(k, p, state.target_heading)

        return on_heading(self, key, params)[1]

    def _reset_on(self, key, params, heading):
        """The reset, established on ``heading`` (rad)."""
        if params is None:
            params = self.default_params
        key, base_kwargs = self._reset_common(key, params)
        key, heading_key = jax.random.split(key)

        target_heading = jax.random.uniform(
            heading_key,
            minval=params.target_heading_range[0],
            maxval=params.target_heading_range[1],
        )
        # Amended: established on ``heading`` (0 in a window), cleared onto
        # the target at once; the capture is the job here (plane/REALITY.md,
        # missions).
        key, zone_key = jax.random.split(key)
        established = self._established(zone_key, base_kwargs, params, heading)
        base_kwargs = jax.tree_util.tree_map(
            lambda a, b: jnp.where(params.amended, a, b), established,
            dict(base_kwargs, zone_start=0.0, zone_end=0.0),
        )  # fmt: skip
        state = PlaneState3D(
            **base_kwargs,
            target_heading=target_heading,
            target_x=0.0,
            target_y=0.0,
            target_radius=0.0,
            heading_change=0.0,
        )
        flown = heading_3d(state, params)
        state = state.replace(
            heading_change=jnp.abs(wrap_angle(target_heading - flown))
        )
        return self.get_obs(state, params), state


# ─── Circle task ───────────────────────────────────────


class Plane3DRacetrack(_Airplane3DBase):
    """
    3D airplane: fly a racetrack holding pattern at a target altitude.

    A hold is two straight legs joined by two 180 degree turns, which is what
    "holding" means in aviation and the shape this library is named for. It
    exercises heading-hold on the legs and a sustained coordinated turn on the
    caps *in one task*, where Plane3DHeading and Plane3DCircle test those
    separately -- and the transition between them, twice a lap, is where a
    controller tuned for one regime shows what it costs in the other.

    The aircraft starts on a straight leg, tracking along it.

    Observation (21,):
        [x_dot, y_dot, z, z_dot, theta, theta_dot, phi, phi_dot,
         gamma, psi, target_altitude, rel_x, rel_y, target_radius,
         target_heading, power, stick, aileron,
         cross_track, tangent_heading, curvature]

    Action (3,): [throttle, pitch demand, bank demand] each in [-1, 1]
    """

    obs_value_index: int = 2
    # Declared, unlike the three tasks above it, only after its absence broke
    # everything that rolls an episode out: ``runners.rollout`` reads it to
    # know which observation carries the setpoint, so the tuner scored every
    # candidate as -inf and ``scripts/record_baselines.py`` could not have
    # recorded this environment at all.
    obs_target_index: int = 10
    tracked_names: tuple = ("altitude (m)",)
    # Without this the renderer's getattr falls back to "heading", and the
    # holding pattern is drawn as a straight dashed line -- a picture of a
    # different task than the one being scored.
    task_type: str = "racetrack"
    registry_name: str = "plane3d_racetrack"
    obs_index = {
        n: i
        for i, n in enumerate(
            (
                "x_dot", "y_dot", "z", "z_dot", "theta", "theta_dot", "phi",
                "phi_dot", "gamma", "psi", "target_altitude", "rel_x", "rel_y",
                "target_radius", "target_heading", "power", "stick", "aileron",
                "cross_track", "tangent_heading", "curvature", "target_half_leg",
                "target_speed", "airspeed", "load_factor",
            )
        )
    }  # fmt: skip

    @property
    def default_params(self) -> PlaneParams3D:
        # The scored configuration (Amendment 2, plane3d/PHYSICS.md): the
        # holding pattern from established on its inbound leg, 1 200 s (ours:
        # three laps of the slowest pattern, 2 x 90 s legs and two 96 s turns,
        # with the turbulence zone anywhere in it).
        # +-100 ft, the holding tolerance [ACS IR.III.B.S4]: the holds are at
        # FL100 to FL260, below RVSM airspace (owner, 2026-11-08).
        band = 100.0 * 0.3048
        ten = float(np.deg2rad(10.0))  # +-10 deg [ACS IR.III.B.S4]
        track = 0.75 * 1852.0  # 3/4 of the +-1 NM terminal CDI [ACS, AIM]
        return PlaneParams3D(
            max_steps_in_episode=1200,
            amended=True,
            turbulence_sigma=0.564,
            zone_onset_range=(0.0, 1200.0),
            initial_altitude_offset_range=(0.0, 0.0),
            assigned_speed_mode=1,
            e_floor_altitude=band,
            e_tol_altitude=band,
            e_floor_heading=ten,
            e_tol_heading=ten,
            e_floor_path=track,
            e_tol_path=track,
            # What a hold costs is its fuel, in kg a second: the time is ATC's,
            # so nothing per distance and no cost index (owner, 2026-11-23;
            # plane3d/hold.py).
            economy_weight=1.0,
            economy_scale=1.0,
            cost_index=0.0,
            rho_floor_tracking=0.0,
            rho_floor=0.0,
            failure_cost=((12192.0 - band) / band) ** 2,
        )

    def __init__(self, integration_method: str = "rk4_1", observe_wind: bool = False):
        super().__init__(integration_method, observe_wind)
        # 21: the circle's 18 plus target_heading and the two guidance values
        # the pattern's geometry determines exactly; 25 with the half leg and
        # the air data (Amendment 2); 28 with the wind sensor.
        self.obs_shape = (28,) if observe_wind else (25,)

    def _on_pattern(self, state):
        h = state.target_heading
        return dict(pattern_heading_range=(h, h))

    def _placed(self, fresh, state, key):
        """On the hold the sortie flies: its turns were sized for the wind at
        its start, which a restart's own sizing would not repeat."""
        c, s_ = jnp.cos(state.target_heading), jnp.sin(state.target_heading)
        radius, half = state.target_radius, state.target_half_leg
        along = jax.random.uniform(
            jax.random.fold_in(key, 1), minval=-half, maxval=half
        )
        return fresh.replace(x=along * c - radius * s_, y=along * s_ + radius * c)

    def assigned_cas(self, state, params=None):
        """The CAS the hold is flown at: green dot for the aircraft's mass,
        under the maximum holding airspeed (``plane3d.hold``)."""
        params = self.default_params if params is None else params
        return hold.assigned_cas(state.m, state.target_altitude, params)

    def compute_reward(self, state, params):
        return R.select(
            params.reward_version,
            compute_reward_racetrack_v1(state, params),
            R.total(hold.reward_terms(state, params)),
        )

    def stored_value(self, state, params):
        """The flight energy in kg of fuel, which the evaluation charges across
        the window (``plane3d.hold.stored_value``)."""
        return hold.stored_value(state, params)

    def initial_action(self, state, params):
        """Where the reset leaves the actuators: the trim that holds the
        established level, wings level (``trim_action``), which doing nothing
        holds and a hidden plant's actuator starts from (aircraft family's
        finding of 2026-12-05)."""
        return self.trim_action(state, params)

    def _terms(self, state, params, tripped=None):
        return hold.reward_terms(state, params, tripped=tripped)

    def _observe(self, state, params):
        return hold.observe(state, params, self.obs_index["target_speed"])

    @canonical_reset
    def reset_env(self, key: chex.PRNGKey, params: PlaneParams3D = None):
        if params is None:
            params = self.default_params
        key, base_kwargs = self._reset_common(key, params)
        key, radius_key, heading_key, along_key = jax.random.split(key, 4)

        target_radius = jax.random.uniform(
            radius_key,
            minval=params.target_radius_range[0],
            maxval=params.target_radius_range[1],
        )
        # Amended: the hold's own geometry [IFH ch. 10]. As an RNAV hold, its
        # turns are sized for the greatest ground speed, the assigned speed
        # plus the steady wind, at ``hold_design_bank``, so the downwind turn
        # is flyable inside the protected bank; the inbound leg's minute (1.5
        # above 14 000 ft) at the assigned speed sets the leg. The assigned
        # speed is the aircraft's own holding speed, green dot for its mass.
        z = base_kwargs["target_altitude"]
        hold_speed = hold.assigned_tas(z, base_kwargs["m"], z, params)
        speed = hold_speed
        wind = jnp.sqrt(params.wind_x**2 + params.wind_y**2)
        hold_radius = (speed + wind) ** 2 / (
            params.gravity * jnp.tan(params.hold_design_bank)
        )
        leg_time = jnp.where(
            z <= params.holding_split_altitude,
            params.holding_leg_low,
            params.holding_leg_high,
        )
        target_radius = jnp.where(params.amended, hold_radius, target_radius)
        half_leg = jnp.where(
            params.amended, 0.5 * speed * leg_time, target_radius * _RACETRACK_LEG
        )
        # Orientation of the pattern, and where along the near leg to start.
        pattern_heading = jax.random.uniform(
            heading_key,
            minval=params.pattern_heading_range[0],
            maxval=params.pattern_heading_range[1],
        )
        along = jax.random.uniform(along_key, minval=-half_leg, maxval=half_leg)

        # Start on the leg at +radius abeam, heading along the pattern.
        c, s_ = jnp.cos(pattern_heading), jnp.sin(pattern_heading)
        start_x = along * c - target_radius * s_
        start_y = along * s_ + target_radius * c

        speed = compute_norm_from_coordinates(
            jnp.array([base_kwargs["x_dot"], base_kwargs["y_dot"] + 1e-6])
        )
        x_dot = speed * c
        y_dot = speed * s_

        base_kwargs.update(
            x=start_x,
            y=start_y,
            x_dot=x_dot,
            y_dot=y_dot,
            psi=jnp.arctan2(y_dot, x_dot),
        )
        # Amended: established on the leg at the hold's level and speed.
        key, zone_key = jax.random.split(key)
        established = self._established(
            zone_key, base_kwargs, params, jnp.arctan2(s_, c), speed=hold_speed
        )
        established.update(x=start_x, y=start_y)
        base_kwargs = jax.tree_util.tree_map(
            lambda a, b: jnp.where(params.amended, a, b), established,
            dict(base_kwargs, zone_start=0.0, zone_end=0.0),
        )  # fmt: skip
        state = PlaneState3D(
            **base_kwargs,
            target_x=0.0,
            target_y=0.0,
            target_radius=target_radius,
            target_heading=pattern_heading,
            target_half_leg=jnp.where(params.amended, half_leg, 0.0),
        )
        return self.get_obs(state, params), state


class Plane3DCircle(_Airplane3DBase):
    """
    3D airplane: fly a circle of given radius at a target altitude.

    The aircraft starts on the circle with heading tangent to it.

    Observation (17,):
        [x_dot, y_dot, z, z_dot, theta, theta_dot, phi, phi_dot,
         gamma, psi, target_altitude, rel_x, rel_y, target_radius,
         power, stick, aileron]

    Action (3,): [throttle, pitch demand, bank demand] each in [-1, 1]
    """

    obs_value_index: int = 2
    obs_target_index: int = 10
    task_type: str = "circle"
    registry_name: str = "plane3d_circle"

    @property
    def default_params(self) -> PlaneParams3D:
        # The scored configuration: the 1 m altimeter and 3 m GPS
        # resolutions. The oracle holds below both, and rho is its lowest
        # per-seed holds (0.6657 m, 0.4504 m; `scripts/measure_hold.py`) in
        # floor units.
        rho = (0.6657 / 1.0) ** 2 + (0.4504 / 3.0) ** 2
        return PlaneParams3D(
            # The amended plant (Amendment 4): the protected 30 deg bank and
            # the autopilot's 0.2 g, light Dryden zones, established at its
            # level. Radii a 25 deg turn flies on the cruise schedule at every
            # level, 10.5 km at 8 000 m and 219 m/s (V^2 / (g tan 25 deg)), to
            # 15 km; 600 s, a lap of the largest at the slowest speed to two of
            # the smallest at the fastest.
            amended=True,
            max_steps_in_episode=600,
            target_radius_range=(10_500.0, 15_000.0),
            turbulence_sigma=0.564,
            zone_onset_range=(0.0, 600.0),
            initial_altitude_offset_range=(0.0, 0.0),
            e_floor_altitude=1.0,
            e_floor_path=3.0,
            rho_floor_tracking=rho,
            rho_floor=rho,
            failure_cost=2.0 * (12192.0 / 1.0) ** 2,
        )

    tracked_names: tuple = ("altitude (m)",)

    def __init__(self, integration_method: str = "rk4_1", observe_wind: bool = False):
        super().__init__(integration_method, observe_wind)
        self.obs_shape = (20,) if observe_wind else (17,)

    def _on_pattern(self, state):
        r = state.target_radius
        return dict(target_radius_range=(r, r))

    def compute_reward(self, state, params):
        return compute_reward_circle(state, params)

    def _terms(self, state, params, tripped=None):
        return compute_reward_terms_circle(state, params, tripped=tripped)

    def _observe(self, state, params):
        return get_obs_circle(state, xp=jnp)

    @canonical_reset
    def reset_env(self, key: chex.PRNGKey, params: PlaneParams3D = None):
        if params is None:
            params = self.default_params
        key, base_kwargs = self._reset_common(key, params)
        key, radius_key, angle_key = jax.random.split(key, 3)

        target_radius = jax.random.uniform(
            radius_key,
            minval=params.target_radius_range[0],
            maxval=params.target_radius_range[1],
        )
        # Random angle on the circle for starting position
        start_angle = jax.random.uniform(angle_key, minval=0.0, maxval=2 * jnp.pi)

        # Circle center at origin; aircraft starts on the circle
        target_x = 0.0
        target_y = 0.0
        start_x = target_x + target_radius * jnp.cos(start_angle)
        start_y = target_y + target_radius * jnp.sin(start_angle)

        # Tangent heading (CCW): perpendicular to radius vector
        tangent_heading = start_angle + jnp.pi / 2

        speed = compute_norm_from_coordinates(
            jnp.array([base_kwargs["x_dot"], base_kwargs["y_dot"] + 1e-6])
        )
        x_dot = speed * jnp.cos(tangent_heading)
        y_dot = speed * jnp.sin(tangent_heading)
        psi = jnp.arctan2(y_dot, x_dot)

        base_kwargs.update(
            x=start_x,
            y=start_y,
            x_dot=x_dot,
            y_dot=y_dot,
            psi=psi,
        )
        # Amended: established on the circle's tangent, at its level and speed.
        key, zone_key = jax.random.split(key)
        established = self._established(zone_key, base_kwargs, params, tangent_heading)
        established.update(x=start_x, y=start_y)
        base_kwargs = jax.tree_util.tree_map(
            lambda a, b: jnp.where(params.amended, a, b), established,
            dict(base_kwargs, zone_start=0.0, zone_end=0.0),
        )  # fmt: skip

        state = PlaneState3D(
            **base_kwargs,
            target_heading=0.0,
            target_x=target_x,
            target_y=target_y,
            target_radius=target_radius,
        )
        return self.get_obs(state, params), state


# ─── Figure-8 task ─────────────────────────────────────


class Plane3DFigureEight(_Airplane3DBase):
    """
    3D airplane: fly a figure-8 (lemniscate of Bernoulli) at a target altitude.

    The aircraft starts at the rightmost point of the right lobe.

    Observation (21,):
        [x_dot, y_dot, z, z_dot, theta, theta_dot, phi, phi_dot,
         gamma, psi, target_altitude, target_radius,
         nearest_dx, nearest_dy, nearest_dz, tangent_heading,
         power, stick, aileron, path_distance, target_path_distance(=0)]

    Action (3,): [throttle, pitch demand, bank demand] each in [-1, 1]
    """

    # The reward charges the distance to the curve, not the altitude: the
    # observed target_altitude is the curve's mean, which it swings 200 m about.
    obs_value_index: int = 19  # distance to the curve
    obs_target_index: int = 20  # constant 0
    task_type: str = "figure8"
    registry_name: str = "plane3d_figure8"

    @property
    def default_params(self) -> PlaneParams3D:
        # The scored configuration: the path term alone, its floor the 3 m
        # GPS resolution. The oracle holds below it, and rho is its lowest
        # per-seed hold (1.2871 m; `scripts/measure_hold.py`) in floor units.
        # The tips have radius a / 3, so at 25 deg of bank and 230 m/s a is
        # 34.7 km. A lap is 5.244 a, 183 km, so 1000 steps reach both tips at
        # the slowest speed the schedule flies and nearly close the lap. The
        # failure cost is twice the path's size, as it was at the old 10 km.
        rho = (1.2871 / 3.0) ** 2
        return PlaneParams3D(
            # The amended plant (Amendment 4), as the circle. The tips' radius
            # a / 3 at 22.5 deg, the expert's bank with a quarter in hand under
            # the protected 30, and 219 m/s at 8 000 m: a = 3 V^2 / (g tan
            # 22.5 deg) = 35.5 km; 36 to 38 km.
            amended=True,
            turbulence_sigma=0.564,
            zone_onset_range=(0.0, 1000.0),
            max_steps_in_episode=1000,
            target_radius_range=(36_000.0, 38_000.0),
            e_floor_path=3.0,
            rho_floor_tracking=rho,
            rho_floor=rho,
            failure_cost=2.0 * (70000.0 / 3.0) ** 2,
        )

    tracked_names: tuple = ("distance to path (m)",)

    def __init__(self, integration_method: str = "rk4_1", observe_wind: bool = False):
        super().__init__(integration_method, observe_wind)
        self.obs_shape = (24,) if observe_wind else (21,)

    def _on_pattern(self, state):
        r, o = state.target_radius, state.target_heading
        return dict(target_radius_range=(r, r), figure8_angle_range=(o, o))

    def compute_reward(self, state, params):
        return compute_reward_figure8(state, params)

    def _terms(self, state, params, tripped=None):
        return compute_reward_terms_figure8(state, params, tripped=tripped)

    def _observe(self, state, params):
        return get_obs_figure8(state, params, xp=jnp)

    @canonical_reset
    def reset_env(self, key: chex.PRNGKey, params: PlaneParams3D = None):
        if params is None:
            params = self.default_params
        key, base_kwargs = self._reset_common(key, params)
        key, radius_key, angle_key = jax.random.split(key, 3)

        target_radius = jax.random.uniform(
            radius_key,
            minval=params.target_radius_range[0],
            maxval=params.target_radius_range[1],
        )

        # Random orientation of the lemniscate
        orientation = jax.random.uniform(
            angle_key,
            minval=params.figure8_angle_range[0],
            maxval=params.figure8_angle_range[1],
        )

        # Start at τ=0 on the twisted lemniscate: rightmost point of right
        # lobe at mean altitude.  Position and heading are rotated by
        # orientation.
        target_x = 0.0
        target_y = 0.0
        cos_o = jnp.cos(orientation)
        sin_o = jnp.sin(orientation)
        # At τ=0: base_x = radius, base_y = 0, z = z_mean
        start_x = target_x + target_radius * cos_o
        start_y = target_y + target_radius * sin_o

        # Tangent at τ=0 is (0, +1) in base frame → rotated
        tangent_heading = orientation + jnp.pi / 2

        speed = compute_norm_from_coordinates(
            jnp.array([base_kwargs["x_dot"], base_kwargs["y_dot"] + 1e-6])
        )
        x_dot = speed * jnp.cos(tangent_heading)
        y_dot = speed * jnp.sin(tangent_heading)
        psi = jnp.arctan2(y_dot, x_dot)

        base_kwargs.update(
            x=start_x,
            y=start_y,
            z=base_kwargs["target_altitude"],
            x_dot=x_dot,
            y_dot=y_dot,
            psi=psi,
        )
        # Amended: established at the tip, on its tangent, level and at speed.
        key, zone_key = jax.random.split(key)
        established = self._established(zone_key, base_kwargs, params, tangent_heading)
        established.update(x=start_x, y=start_y)
        base_kwargs = jax.tree_util.tree_map(
            lambda a, b: jnp.where(params.amended, a, b), established,
            dict(base_kwargs, zone_start=0.0, zone_end=0.0),
        )  # fmt: skip

        state = PlaneState3D(
            **base_kwargs,
            target_heading=orientation,  # stores figure-8 orientation
            target_x=target_x,
            target_y=target_y,
            target_radius=target_radius,
        )
        return self.get_obs(state, params), state


# ─── Backward-compatible alias ─────────────────────────

Airplane3D = Plane3DHeading
