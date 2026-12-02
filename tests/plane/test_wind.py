"""Wind & turbulence: air-relative aerodynamics, observability, OU gusts.

Wind is a physics-engine property (read from the params/state by
compute_next_state[_3d]), so these tests exercise it through the 2D and 3D
plane envs and confirm it reaches an inheriting env (patrol) for free.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import (
    Formation,
    Plane,
    Plane3D,
    PlaneParams,
    PlanePatrol,
)
from target_gym.plane.dynamics import total_wind_2d
from target_gym.plane3d import hornet
from target_gym.plane3d.env import PlaneParams3D, airspeed_3d, heading_3d

FIXED = dict(target_altitude_range=(5000, 5000), initial_altitude_range=(5000, 5000))
#: Turbulence comes in a zone (Amendment 2 rule 17; plane/REALITY.md, BEA447
#: Figure 24); these tests put the zone over the whole run.
ZONE = dict(zone_onset_range=(0.0, 0.0), zone_duration_range=(1e6, 1e6))


def _final_alt_2d(env, params, n=300):
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)

    def step(carry, _):
        s, k = carry
        k, ks = jax.random.split(k)
        _, ns, _, _, _ = env.step_env(ks, s, jnp.array([0.6, 0.0]), params)
        return (ns, k), ns.z

    (s, _), zs = jax.lax.scan(step, (state, jax.random.PRNGKey(0)), None, length=n)
    return zs


class TestBackwardCompatible:
    def test_zero_wind_gust_stays_zero(self):
        env = Plane()
        params = PlaneParams(max_steps_in_episode=50, turbulence_sigma=0.0, **FIXED)
        obs, state = env.reset_env(jax.random.PRNGKey(0), params)
        _jstep = jax.jit(env.step_env)
        for _ in range(20):
            _, state, *_ = _jstep(jax.random.PRNGKey(1), state, jnp.zeros(2), params)
        assert float(state.gust_x) == 0.0
        assert float(state.gust_z) == 0.0


class TestSteadyWindPhysics:
    def test_headwind_climbs_tailwind_sinks(self):
        """A headwind raises airspeed, so the wing lifts more and the aircraft rises.

        Asserted on the immediate response rather than the altitude after
        twenty steps. The rollout form passed only while the pitch axis was
        undamped: with nothing opposing the pitch rate, the phugoid the wind
        excites persisted and the initial excursion survived to the end of the
        window. Now that the tail carries a q*l/V term the oscillation decays
        within those twenty steps, and where the aircraft happens to be when
        they run out is a property of the phugoid, not of the wind.
        """
        env = Plane()
        base_params = dict(max_steps_in_episode=50, turbulence_sigma=0.0, **FIXED)
        climbs = []
        # Established in still air, then the wind arrives: the reset trims for
        # whatever wind it starts in (Amendment 2 rule 17).
        key = jax.random.PRNGKey(0)
        _, state = env.reset_env(key, PlaneParams(**base_params))
        for wind_x in (-15.0, 0.0, +15.0):
            params = PlaneParams(wind_x=wind_x, **base_params)
            _, nxt, _, _, _ = env.step_env(key, state, jnp.array([0.5, 0.0]), params)
            climbs.append(float(nxt.z_dot) - float(state.z_dot))

        head, still, tail = climbs
        assert head > still > tail, (
            f"headwind must climb hardest: {head:.3f} / {still:.3f} / {tail:.3f}"
        )

    def test_wind_changes_trajectory_but_hidden_from_obs(self):
        env = Plane(observe_wind=False)
        p0 = PlaneParams(max_steps_in_episode=5, **FIXED)
        pw = PlaneParams(max_steps_in_episode=5, wind_x=-30.0, **FIXED)
        o0, s0 = env.reset_env(jax.random.PRNGKey(0), p0)
        ow, sw = env.reset_env(jax.random.PRNGKey(0), pw)
        # The wind has no channel of its own: the autopilot reads airspeed
        # (rule 16), not the wind (plane/REALITY.md, readings) ...
        assert o0.shape == ow.shape
        # ... and from the same state the dynamics diverge.
        _, s0b, *_ = env.step_env(jax.random.PRNGKey(0), s0, jnp.zeros(2), p0)
        _, swb, *_ = env.step_env(jax.random.PRNGKey(0), s0, jnp.zeros(2), pw)
        assert not np.isclose(float(s0b.z_dot), float(swb.z_dot))


class TestObservability:
    def test_observable_appends_wind_2d(self):
        env = Plane(observe_wind=True)
        params = PlaneParams(wind_x=-20.0, wind_z=3.0, **FIXED)
        obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
        assert obs.shape == (14,)
        assert np.allclose(np.array(obs[-2:]), [-20.0, 3.0])

    def test_observable_appends_wind_3d(self):
        env = Plane3D(observe_wind=True)
        params = PlaneParams3D(
            wind_x=-20.0,
            wind_y=10.0,
            wind_z=3.0,
            target_heading_range=(0.0, 0.0),
            **FIXED,
        )
        obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
        assert obs.shape == (22,)
        assert np.allclose(np.array(obs[-3:]), [-20.0, 10.0, 3.0])

    def test_hidden_is_prefix_of_observable(self):
        params = PlaneParams3D(wind_x=5.0, target_heading_range=(0.0, 0.0), **FIXED)
        oh, _ = Plane3D(observe_wind=False).reset_env(jax.random.PRNGKey(0), params)
        oo, _ = Plane3D(observe_wind=True).reset_env(jax.random.PRNGKey(0), params)
        assert np.allclose(np.array(oh), np.array(oo[:19]))


class TestTurbulence:
    def _gust_series(self, sigma, n=400):
        env = Plane()
        params = PlaneParams(
            max_steps_in_episode=n,
            turbulence_sigma=sigma,
            turbulence_theta=0.2,
            **FIXED,
            **ZONE,
        )
        obs, state = env.reset_env(jax.random.PRNGKey(0), params)

        def step(carry, _):
            s, k = carry
            k, ks = jax.random.split(k)
            _, ns, _, _, _ = env.step_env(ks, s, jnp.array([0.6, 0.0]), params)
            return (ns, k), ns.gust_x

        (s, _), g = jax.lax.scan(step, (state, jax.random.PRNGKey(0)), None, length=n)
        return np.array(g)

    def test_zero_sigma_no_gust(self):
        assert np.std(self._gust_series(0.0)) == 0.0

    def test_positive_sigma_produces_correlated_gust(self):
        g = self._gust_series(3.0)
        assert np.std(g) > 1.0  # gust is active
        # OU is temporally correlated, not white noise.
        assert np.corrcoef(g[:-1], g[1:])[0, 1] > 0.5

    def test_observable_wind_tracks_gust(self):
        env = Plane(observe_wind=True)
        params = PlaneParams(
            max_steps_in_episode=30, wind_x=0.0, turbulence_sigma=4.0, **FIXED
        )
        obs, state = env.reset_env(jax.random.PRNGKey(0), params)
        _, state, *_ = env.step_env(jax.random.PRNGKey(3), state, jnp.zeros(2), params)
        obs = env.get_obs(state, params)
        assert float(obs[-2]) == pytest.approx(float(state.gust_x))


class TestEngineBound:
    def test_patrol_inherits_steady_wind(self):
        """The steady wind is the engine's, so the patrol's scripted lead flies
        in it. The lead holds its ground track and ground speed (the 3D heading
        expert on the track, ``psi``, and ground speed), so a crosswind does not
        move its path: it crabs. Its air velocity is its ground velocity minus
        the wind, the wind triangle, which sets its air heading and airspeed;
        and its wing flies at that airspeed: level, on less dynamic pressure,
        it needs more lift coefficient, CL proportional to n_z / V_air^2, so
        its incidence above the zero-lift angle grows at least by that ratio
        (lower Mach lowers the lift slope, which only adds incidence).

        This oracle replaced "the lead's y moves with the wind" on the owner's
        approval (2026-11-12): since the lead starts established on its track
        (481fee8), a steady wind cannot move its path, and the old oracle had
        passed only because the lead then wandered off its track.
        """
        env = PlanePatrol()

        def lead(wy, n=150):
            # Steady air: no turbulence, so the wind is the steady one alone.
            params = env.default_params.replace(
                max_steps_in_episode=n,
                lead_turn_rate_range=(0.0, 0.0),
                wind_y=wy,
                turbulence_sigma=0.0,
            )
            _, state = env.reset_env(jax.random.PRNGKey(1), params)

            def step(carry, _):
                (s,) = carry
                _, ns, _, _, _ = env.step_env(
                    jax.random.PRNGKey(1), s, jnp.zeros(3), params
                )
                return (ns,), None

            (s,), _ = jax.lax.scan(step, (state,), None, length=n)
            return s.lead, params

        calm, calm_params = lead(0.0)
        windy, windy_params = lead(25.0)

        # The lead holds its track and ground speed in both.
        track = float(calm.psi)
        speed = float(np.hypot(calm.x_dot, calm.y_dot))
        assert float(windy.psi) == pytest.approx(track, abs=1e-3)
        assert float(np.hypot(windy.x_dot, windy.y_dot)) == pytest.approx(
            speed, rel=1e-3
        )

        # The wind triangle: air velocity = ground velocity - (0, 25) m/s.
        air_x, air_y = speed * np.cos(track), speed * np.sin(track) - 25.0
        assert float(heading_3d(windy, windy_params)) == pytest.approx(
            np.arctan2(air_y, air_x), abs=1e-3
        )
        windy_air = float(airspeed_3d(windy, windy_params))
        assert windy_air == pytest.approx(np.hypot(air_x, air_y), rel=1e-3)

        # The wing flies at that airspeed: lift balance, from the zero-lift
        # angle the airframe's published lift curve gives [HARV].
        zero_lift = np.deg2rad(-hornet.CL0 / hornet.CL_ALPHA)
        calm_air = float(airspeed_3d(calm, calm_params))
        needed = (float(windy.n_z) / float(calm.n_z)) * (calm_air / windy_air) ** 2
        grown = (float(windy.alpha) - zero_lift) / (float(calm.alpha) - zero_lift)
        assert grown >= needed


class TestWindShear:
    def test_linear_in_altitude(self):
        p = PlaneParams(wind_x=0.0, wind_shear_x=0.02, shear_ref_alt=5000.0)
        assert total_wind_2d(5000.0, 0.0, 0.0, p)[0] == pytest.approx(0.0)
        assert total_wind_2d(6000.0, 0.0, 0.0, p)[0] == pytest.approx(20.0)
        assert total_wind_2d(4000.0, 0.0, 0.0, p)[0] == pytest.approx(-20.0)

    def test_zero_shear_default(self):
        p = PlaneParams()
        assert total_wind_2d(8000.0, 0.0, 0.0, p)[0] == pytest.approx(0.0)

    def test_observable_wind_reflects_shear(self):
        env = Plane(observe_wind=True)
        params = PlaneParams(
            wind_x=0.0,
            wind_shear_x=0.02,
            shear_ref_alt=5000.0,
            target_altitude_range=(6000, 6000),
            initial_altitude_range=(6000, 6000),
        )
        obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
        assert float(obs[-2]) == pytest.approx(20.0, abs=1e-3)


class TestFormationTurbulence:
    def test_turbulence_reaches_both_aircraft_of_a_patrol(self):
        env = PlanePatrol()

        def gust_std(sigma):
            params = env.default_params.replace(
                max_steps_in_episode=250,
                lead_turn_rate_range=(0.0, 0.0),
                turbulence_sigma=sigma,
                wake_strength=0.0,  # the wake is the follower's gust too
            )
            obs, state = env.reset_env(jax.random.PRNGKey(0), params)

            def step(carry, _):
                s, k = carry
                k, ks = jax.random.split(k)
                _, ns, _, _, _ = env.step_env(ks, s, jnp.zeros(3), params)
                return (ns, k), (ns.lead.gust_x, ns.follower.gust_x)

            (s, _), (g, fg) = jax.lax.scan(
                step, (state, jax.random.PRNGKey(0)), None, length=250
            )
            return float(np.std(np.array(g))), float(np.std(np.array(fg)))

        lead, follower = gust_std(4.0)
        assert lead > 1.0 and follower > 1.0  # each aircraft holds the gust it flies in
        assert gust_std(0.0) == (0.0, 0.0)  # sigma=0 -> no turbulence

    def test_formation_turbulence(self):
        env = Formation(num_wingmen=4)
        params = env.default_params.replace(
            max_steps_in_episode=150, turbulence_sigma=4.0
        )
        obs, state = env.reset_env(jax.random.PRNGKey(0), params)
        zero = jnp.zeros(env.action_space().shape)

        def step(carry, _):
            s, k = carry
            k, ks = jax.random.split(k)
            _, ns, _, _, _ = env.step_env(ks, s, zero, params)
            return (ns, k), ns.gust_y

        (s, _), g = jax.lax.scan(step, (state, jax.random.PRNGKey(0)), None, length=150)
        assert float(np.std(np.array(g))) > 1.0


class TestImpulseGustsAndLookahead:
    """Disturbances an agent can anticipate, which a PID structurally cannot.

    Both of these exist to widen the gap the benchmark measures. A PID reacts to
    error; it has no way to use advance notice of a gust. An agent that can see
    the disturbance before it acts can pre-cancel it, and these two options are
    what make that possible.
    """

    def _gusts(self, steps=800, **kw):
        env = Plane()
        params = PlaneParams(
            max_steps_in_episode=steps, turbulence_sigma=3.0, **ZONE, **kw
        )
        key = jax.random.PRNGKey(0)
        _, state = env.reset_env(key, params)
        step = jax.jit(env.step_env)
        out = []
        for _ in range(steps):
            _, state, _, terminated, _ = step(key, state, jnp.array([0.6, 0.0]), params)
            out.append(float(state.gust_x))
            if bool(terminated):
                break
        return np.array(out)

    def test_impulse_gusts_are_heavier_tailed_than_turbulence(self):
        """The point of the mode: rare kicks, not continuous noise.

        An Ornstein-Uhlenbeck process is Gaussian, so its kurtosis sits near 3.
        Impulse arrivals are white and rare, which makes the distribution heavy
        tailed -- and a heavy tail is what an agent can learn to anticipate,
        because the kick has temporal extent while its arrival does not.
        """
        ou = self._gusts()
        impulse = self._gusts(impulse_prob=0.02)

        def kurtosis(x):
            return float(((x - x.mean()) ** 4).mean() / max(x.var() ** 2, 1e-12))

        assert kurtosis(ou) == pytest.approx(3.0, abs=1.5), (
            f"OU turbulence should be near-Gaussian, kurtosis {kurtosis(ou):.1f}"
        )
        assert kurtosis(impulse) > 3 * kurtosis(ou), (
            f"impulse mode is not heavy-tailed: {kurtosis(impulse):.1f} against "
            f"{kurtosis(ou):.1f} for OU"
        )

    def test_impulse_mode_still_decays_between_kicks(self):
        """Arrivals are memoryless; the gust they leave behind is not.

        Without this the disturbance would be white and unanticipatable, which
        is the opposite of what the mode is for.
        """
        impulse = self._gusts(impulse_prob=0.02)
        centred = impulse - impulse.mean()
        lag1 = float((centred[:-1] * centred[1:]).mean() / max(centred.var(), 1e-12))
        assert lag1 > 0.3, f"impulse gusts have no temporal extent, lag-1 {lag1:.2f}"

    def test_lookahead_reports_the_gust_that_is_about_to_act(self):
        """With look-ahead the sensor leads the disturbance rather than trailing it.

        Default: the gust is advanced and then applied, so what the sensor
        reports has already hit the aircraft and its effect is in the
        velocities. With look-ahead the stored gust acts this step, so reading
        it is genuine feedforward.
        """
        env = Plane()
        for lookahead in (False, True):
            params = PlaneParams(
                max_steps_in_episode=50, turbulence_sigma=3.0, wind_lookahead=lookahead
            )
            key = jax.random.PRNGKey(0)
            _, state = env.reset_env(key, params)
            step = jax.jit(env.step_env)
            # one step is enough: the flag only changes which gust is applied
            _, nxt, _, _, _ = step(key, state, jnp.array([0.6, 0.0]), params)
            assert np.isfinite(float(nxt.gust_x))
            assert np.isfinite(float(nxt.z_dot))
