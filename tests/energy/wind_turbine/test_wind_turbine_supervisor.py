"""The wind turbine's overspeed handling, made certifiable (owner, 2026-12-02).

Contract, from the owner's pick "Fix wind, then release" and its sources:

- **The reset is established operation in every wind it draws.** The rotor at
  rated speed delivering the rating, at the pitch that balances it (S1 Sec. 7,
  REALITY.md sec. 5). The rotor's wind at a reset reaches 36 m/s on 8,192 keys
  of the normal scenario, past the 30 deg that ROSCO's table covers, so the
  balancing pitch lies on the table carried to feather (PHYSICS.md D3).
- **At most one trip a window.** An overspeed trip feathers the blades and
  needs a manual reset [S21]: the turbine stays down, feathered whatever the
  controller sends [S4], for the restart the trip is priced at (2 h, [S28]),
  then restarts in the wind the world brought, which never knew it tripped.
  A window (10 min) is shorter than the restart, so a trip ends its
  production for the window. The trip is charged once, on its step, and the
  steps it is down cost nothing more: the price covers them. Without
  ``continuing`` a trip still ends the episode.
- **A smooth overspeed supervisor below the trip.** The control system takes
  the turbine out of operation when the speed passes the highest permissible
  operating speed, about 10 % above nominal, before the safety system trips
  (Heier, sect. 5.6.2.3, quoted in US 8,882,460 B2 [0007]). Here it pitches
  toward feather, blended into the controller's command by s = sigmoid(h /
  eps), so near the trip the blades feather at the pitch rate whatever the
  controller sends, at rated speed the controller keeps both actuators, and
  in between the applied command moves with the rotor speed without a jump.
  The agent reads s as the observation's last channel (target-mdp.md, A2).
- **No policy reaches the trip.** From established operation, under the
  controllers that drive hardest toward overspeed (fine pitch, the generator
  unloaded or full, a grid loss with the pitch held, random switching), in
  the worst winds the task's scenarios bound (the top of the mean range with
  the class A turbulence pinned at +4 sigma, the extreme operating gust at
  any time), the rotor stays under 1.2 times rated. The supervisor is visited
  in those runs, so its boundary is crossed, not avoided.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.energy.wind_turbine import env as W
from target_gym.energy.wind_turbine.env_jax import WindTurbine
from target_gym.reward import trip_cost

ENV = WindTurbine()
RATED = 12.1 * 2.0 * np.pi / 60.0  # rad/s, S1 Table 1-1
DT = 0.25
FINE, FEATHER, UNLOADED, FULL = -1.0, 1.0, -1.0, 1.0  # raw action ends


def _quiet(v, **kw):
    """Steady wind ``v``, no turbulence, no reading noise."""
    return W.WindTurbineParams(
        sensor_noise_scale=0.0, turbulence_iref=0.0, v_mean_range=(v, v), **kw
    )


def _reset(p, seed=0):
    return ENV.reset_env(jax.random.PRNGKey(seed), p)


def _run(p, state, action, steps, key=0):
    """``steps`` steps of ``step_env`` at a constant raw ``action``: the
    states, rewards, trips and observations."""
    keys = jax.random.split(jax.random.PRNGKey(key), steps)

    def body(s, k):
        obs, s1, r, done, info = ENV.step_env(k, s, jnp.asarray(action), p)
        return s1, (s1, r, info["tripped"], obs, done)

    return jax.lax.scan(body, state, keys)[1]


# ---------------------------------------------------------------------------
# The reset in strong wind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v", [30.0, 33.0, 36.0, 40.0])
def test_the_reset_balances_the_rotor_in_every_wind_it_draws(v):
    """As ``test_wind_turbine_plant``'s reset test: one 0.1 deg of pitch is
    within 4 % of the torque, and the rotor neither speeds up nor brakes."""
    p = _quiet(v)
    s = _reset(p)[1]
    tau = W.aerodynamic_torque(s.omega, s.v_wind, s.pitch, p)[0]
    assert float(tau) == pytest.approx(float(p.N_gear * s.torque), rel=0.04)
    assert float(s.pitch) > 25.0


# ---------------------------------------------------------------------------
# One trip a window
# ---------------------------------------------------------------------------


def _tripping(p):
    """Established operation at 18 m/s with the rotor already past the level."""
    return _reset(p)[1].replace(omega=jnp.asarray(1.3 * RATED))


def test_a_trip_is_charged_once_and_the_turbine_stays_down_for_the_window():
    p = _quiet(18.0)
    states, rewards, tripped, _, done = _run(p, _tripping(p), [FINE, FULL], 400)
    tripped, rewards = np.asarray(tripped), np.asarray(rewards, float)
    assert tripped[0] and not tripped[1:].any()
    assert rewards[0] == pytest.approx(-float(trip_cost(p)), rel=1e-6)
    np.testing.assert_array_equal(rewards[1:], 0.0)
    assert not np.asarray(done).any()
    # Feathered whatever the controller sends, and never restarted: the rotor
    # runs down.
    assert np.all(np.asarray(states.feathered) == 1.0)
    assert float(states.pitch[-1]) == pytest.approx(90.0, abs=1e-3)
    assert float(states.omega[-1]) < 0.5 * RATED


def test_after_its_restart_time_the_turbine_restarts_in_the_world_s_wind():
    """Restart shortened to 8 steps: down on the trip step and the 7 after it,
    producing again on the 8th, at rated speed. The wind of every step is the
    one a turbine that never tripped meets (common random numbers)."""
    p = W.WindTurbineParams(sensor_noise_scale=0.0, restart_steps=8)
    s0 = _reset(p, seed=3)[1]
    tripped = s0.replace(omega=jnp.asarray(1.3 * RATED))
    held = ENV.initial_action(s0, p)
    down, rewards, trips, _, _ = _run(p, tripped, held, 12, key=5)
    free = p.replace(overspeed_factor=1e9)
    never, *_ = _run(free, s0, held, 12, key=5)
    feathered = np.asarray(down.feathered)
    np.testing.assert_array_equal(feathered[:7], 1.0)
    np.testing.assert_array_equal(feathered[7:], 0.0)
    assert float(down.omega[7]) == pytest.approx(RATED, rel=1e-5)
    assert np.asarray(trips).sum() == 1
    np.testing.assert_array_equal(np.asarray(rewards)[1:8], 0.0)
    for field in ("v_wind", "v_turb", "v_mean", "v_hub"):
        np.testing.assert_array_equal(
            np.asarray(getattr(down, field)), np.asarray(getattr(never, field))
        )


def test_a_trip_ends_the_episode_when_the_plant_does_not_continue():
    p = _quiet(18.0, continuing=False)
    *_, done = _run(p, _tripping(p), [FINE, FULL], 1)
    assert bool(done[0])


# ---------------------------------------------------------------------------
# The supervisor
# ---------------------------------------------------------------------------


def test_the_observation_ends_with_the_supervisor_s_level():
    from target_gym.registry import REGISTRY

    spec = REGISTRY["wind_turbine"]
    assert ENV.observation_space(ENV.default_params).shape == (8,)
    for scenario in spec.scenarios():
        p = spec.make_test_params(**scenario.overrides)
        for seed in range(4):
            obs = _reset(p, seed)[0]
            assert obs.shape == (8,)
            assert 0.0 <= float(obs[7]) <= 1e-6, (scenario.name, seed)


def test_near_the_trip_the_supervisor_feathers_whatever_the_controller_sends():
    """1.15 times rated: past Heier's 10 %, short of the 20 % trip. Asked for
    fine pitch and no torque, the pitch rises at 8 deg/s [S1 Table 7-2]."""
    p = _quiet(18.0)
    state = _reset(p)[1].replace(omega=jnp.asarray(1.15 * RATED))
    after, _, _, obs, _ = _run(p, state, [FINE, UNLOADED], 1)
    assert float(after.pitch[0] - state.pitch) == pytest.approx(8.0 * DT, rel=1e-3)
    assert not bool(after.feathered[0])
    assert float(obs[0, 7]) > 0.99


def test_at_rated_speed_the_controller_keeps_both_actuators():
    """Fine pitch and no torque asked at established operation: the pitch
    falls at 8 deg/s and the torque at 15,000 N m/s [S1 Table 7-2]."""
    p = _quiet(18.0)
    state = _reset(p)[1]
    after = _run(p, state, [FINE, UNLOADED], 1)[0]
    assert float(after.pitch[0] - state.pitch) == pytest.approx(-8.0 * DT, rel=1e-3)
    assert float(after.torque[0] - state.torque) == pytest.approx(
        -15_000.0 * DT, rel=1e-3
    )


def test_the_applied_pitch_moves_with_the_rotor_speed_without_a_jump():
    """One step's pitch, fine pitch asked, over rotor speeds from rated to the
    trip. A jump would stay the same size as the grid is refined; a continuous
    response halves its largest step when the grid's step halves."""
    p = _quiet(18.0)
    state = _reset(p)[1]

    def pitch_after(omega):
        s = state.replace(omega=omega)
        return W.compute_next_state(
            jnp.asarray([FINE, UNLOADED]), s, p, jax.random.PRNGKey(0)
        )[0].pitch

    def largest_step(n):
        omegas = jnp.linspace(RATED, 1.2 * RATED, n)
        return float(jnp.max(jnp.abs(jnp.diff(jax.vmap(pitch_after)(omegas)))))

    coarse, fine = largest_step(2001), largest_step(4001)
    assert coarse < 8.0 * DT  # no reversal of the full rate within one step
    assert fine == pytest.approx(coarse / 2.0, rel=0.15)


@pytest.mark.parametrize(
    "v, seconds, slowing",
    [(25.0, 4.0, FULL), (22.0, 4.0, UNLOADED), (20.0, 3.0, UNLOADED)],
)
def test_a_rotor_slowed_by_feathering_then_sent_to_fine_pitch_does_not_trip(
    v, seconds, slowing
):
    """Feathered for a few seconds, the rotor slows; then fine pitch and full
    torque in strong wind. There the tip-speed ratio is about 4, where pitching
    toward feather first raises Cp (ROSCO's table rises from 0 to 5 deg at a
    tip-speed ratio of 4), so the rotor's acceleration alone understates how far
    it runs on (on that alone it reached 1.21 to 1.37 times rated, 2026-12-02):
    the supervisor still holds it under the trip."""
    p = _quiet(v)
    s = _reset(p)[1]
    slowed = _run(p, s, [FEATHER, slowing], int(seconds / DT))[0]
    s = jax.tree_util.tree_map(lambda x: x[-1], slowed)
    after, _, trips, _, _ = _run(p, s, [FINE, FULL], 240)
    assert not np.asarray(trips).any()
    assert float(jnp.max(after.omega)) < 1.2 * RATED


def test_a_slowed_rotor_pitched_fine_as_the_gust_rises_does_not_trip():
    """The hardest run found (2026-12-02): 21 m/s, class A turbulence, the
    extreme operating gust from 10 s, the controller switching at random among
    the raw extremes every 2 s. At 11 s it has slowed the rotor to 0.64 times
    rated, then drives the pitch from 24 to 6 deg as the gust starts to rise, 9
    m/s in 2.5 s. With the gust's rise left out of the supervisor's run-on it
    reached 1.21 to 1.30 times rated; with it, under 1.19."""
    p, s = _start(21.0, 0.0, 10.0, 1)
    actions = jax.random.choice(
        jax.random.PRNGKey(0), jnp.asarray([FINE, FEATHER]), (8, _STEPS // 8, 2)
    ).repeat(8, axis=1)[0]
    peak, tripped, _ = jax.jit(_rollout)(p, s, actions, 1)
    assert not bool(tripped)
    assert float(peak) < 1.2 * RATED


#: The controllers that drive hardest toward overspeed, as raw (pitch, torque)
#: held for the run; a NaN pitch holds the pitch where it is (a grid loss).
_ADVERSARIES = jnp.asarray(
    [[FINE, UNLOADED], [FINE, FULL], [jnp.nan, UNLOADED]], jnp.float32
)
_STEPS = 240  # 60 s


def _start(v, pin, t0, seed):
    """Established operation at mean wind ``v`` with class A turbulence pinned
    at ``pin`` (m/s) through the rotor's filter, rebalanced there as a reset
    balances, and the extreme operating gust from ``t0`` s (none if negative)."""
    p = W.WindTurbineParams(
        sensor_noise_scale=0.0, turbulence_iref=0.16, v_mean_range=(v, v), gust=1.0
    )
    s = ENV.reset_env(jax.random.PRNGKey(seed), p.replace(gust=0.0))[1]
    v_wind = v + pin
    pitch = W.balance_pitch(s.omega, v_wind, s.target_power / p.eta_gen, p)
    s = s.replace(
        v_turb=pin + 0.0 * s.v_turb,
        v_lag_fast=pin + 0.0 * s.v_lag_fast,
        v_lag_slow=pin + 0.0 * s.v_lag_slow,
        v_wind=v_wind + 0.0 * s.v_wind,
        pitch=pitch,
        w_induced=W.induction(s.omega, v_wind, pitch, p)[0],
        gust_t0=t0 + 0.0 * s.gust_t0,
    )
    return p, s.replace(actuator_held=ENV.initial_action(s, p))


def _rollout(p, s, actions, seed):
    """The highest rotor speed, whether it tripped and the highest supervisor
    level over ``actions`` (steps, 2), a NaN pitch holding the pitch."""
    keys = jax.random.split(jax.random.PRNGKey(seed), actions.shape[0])

    def body(st, x):
        k, a = x
        held = 2.0 * st.pitch / p.pitch_max - 1.0
        a = jnp.where(jnp.isnan(a), held, a)
        obs, s1, _, _, info = ENV.step_env(k, st, a, p)
        return s1, (s1.omega, info["tripped"], obs[7])

    omega, trips, level = jax.lax.scan(body, s, (keys, actions))[1]
    return jnp.max(omega), jnp.any(trips), jnp.max(level)


@pytest.mark.medium
def test_no_controller_trips_the_turbine_in_the_worst_bounded_winds():
    """60 s from established operation at each mean wind of the scenarios'
    range, class A turbulence pinned at 0 or +4 sigma at the start (the
    rotor's filter included), the extreme operating gust starting at 0, 2 or
    5 s or not at all, under each adversary and under random switching among
    the raw extremes every 2 s (8 sequences): 1,100 runs. The gust at 10 s
    meets rotors the switching has slowed and pitched fine: the hardest case found
    (``test_a_slowed_rotor_pitched_fine_as_the_gust_rises_does_not_trip``)."""
    grid = [
        (
            v,
            pin
            * float(W.turbulence_sigma(v, W.WindTurbineParams(turbulence_iref=0.16))),
            t0,
            k,
        )
        for v in (11.4, 13.0, 18.0, 21.0, 25.0)
        for pin in (0.0, 4.0)
        for t0 in (-1.0, 0.0, 2.0, 5.0, 10.0)
        for k in range(2)
    ]
    v, pin, t0, seed = (jnp.asarray(c) for c in zip(*grid))
    held = jnp.broadcast_to(_ADVERSARIES[:, None, :], (3, _STEPS, 2))
    switching = jax.random.choice(
        jax.random.PRNGKey(0), jnp.asarray([FINE, FEATHER]), (8, _STEPS // 8, 2)
    ).repeat(8, axis=1)
    policies = jnp.concatenate([held, switching])

    @jax.jit
    def run(v, pin, t0, seed):
        p, s = _start(v, pin, t0, seed)
        return jax.vmap(lambda a: _rollout(p, s, a, seed))(policies)

    peak, tripped, level = jax.vmap(run)(v, pin, t0, seed)
    assert not bool(jnp.any(tripped))
    assert float(jnp.max(peak)) < 1.2 * RATED, float(jnp.max(peak)) / RATED
    # Most fine-pitch runs meet the supervisor (not all: at 11.4 m/s fine
    # pitch is where the rotor balances).
    assert float(jnp.mean(level[:, :2] > 0.5)) > 0.5


# ---------------------------------------------------------------------------
# The planner's limit (oracle.py, wind_model)
# ---------------------------------------------------------------------------


def _limit_row(p, ratio, hold):
    """The planner's limit quantity one step on from established operation at
    18 m/s with the rotor at ``ratio`` times rated and the move held; the limit
    holds it at or under 0."""
    from target_gym.energy.wind_turbine import oracle as O

    s = _reset(p)[1]
    s = s.replace(omega=jnp.asarray(ratio * RATED))
    model = O.wind_model(ENV, p, hold=hold)
    d = {"task": model.data(s), "widths": jnp.zeros(3)}
    y = model.step(d, model.state_x(s), jnp.zeros(2), 0)[2]
    return float(y[-1])


@pytest.mark.parametrize("hold", [0.0, 0.10])
def test_the_planner_keeps_under_the_supervisor_and_the_trip_s_back_off(hold):
    """The receding planner backs the trip off by K11h's gust term, ``hold``
    (0.10 rad/s on normal), and keeps out of the supervisor's onset, where s
    passes 1e-3, about 1.06 times rated. The hold is the trip's alone: entering
    the supervisor costs production, not a trip. So at 1.04 times rated the plan
    is inside both, whatever the hold, and at 1.08 it is outside the supervisor's.
    Stacked on the supervisor's margin, the hold had put the ceiling at 0.98
    times rated on normal, and the MPC held the rotor under rated (2026-12-03)."""
    p = _quiet(18.0)
    assert _limit_row(p, 1.04, hold) < 0.0
    assert _limit_row(p, 1.08, hold) > 0.0


def test_without_the_supervisor_the_planner_keeps_under_the_trip_less_its_hold():
    p = _quiet(18.0, supervisor=0.0)
    assert _limit_row(p, 1.12, 0.10) < 0.0
    assert _limit_row(p, 1.12, 0.10 + 0.05 * RATED) > 0.0


# ---------------------------------------------------------------------------
# The supervisor reads the rotor in the free wind (owner, 2026-12-04)
# ---------------------------------------------------------------------------
# A turbine's controllers act on a speed with the structure's motion filtered out
# of it: S1 and ROSCO low-pass the generator speed at a quarter of the blade's
# first edgewise mode [S1 Sec. 7.1; S2 Sect. 2.1]. A supervisor that read the
# tower top's velocity through the rotor's relative wind closed a loop through
# the tower: with the pitch held, it swept the pitch at the tower's 0.324 Hz
# mode and swung the base moment by +-300 MN m (normal, seed 209, 2026-12-04).


def test_the_supervisor_does_not_read_the_tower_top_s_motion():
    """Two states the same but for the tower top's velocity, 0.5 m/s either
    way, give the supervisor the same level: near its edge, at 1.08 times
    rated, where the level is between 0 and 1."""
    p = _quiet(18.0)
    s = _reset(p)[1].replace(omega=jnp.asarray(1.08 * RATED))
    levels = [
        float(W.supervisor_level(s.replace(v_tower=jnp.asarray(v)), p))
        for v in (-0.5, 0.0, 0.5)
    ]
    assert 1e-3 < levels[1] < 1.0 - 1e-3
    np.testing.assert_allclose(levels, levels[1], rtol=1e-6)


@pytest.mark.medium
def test_holding_the_pitch_does_not_ring_the_tower():
    """Doing nothing (the reset's pitch and torque held) on the normal window
    of seed 209, as the score runs it: the tower's fatigue stays under 1e-3 $
    a step, fifty times the reference's on normal (about 2e-5). Read through
    the tower's velocity, the supervisor rang the tower there at 11.7 $ a
    step."""
    from target_gym.benchmark import episode_keys
    from target_gym.registry import REGISTRY

    spec = REGISTRY["wind_turbine"]
    p = spec.make_test_params()
    reset_keys, step_keys = episode_keys(jax.random.PRNGKey(209), 1, 2400)
    s = ENV.reset_env(reset_keys[0], p)[1]
    held = ENV.initial_action(s, p)

    def body(st, k):
        _, s1, _, _, info = ENV.step_env(k, st, held, p)
        return s1, info["reward_terms"]["tower"]

    tower = jax.jit(lambda s, ks: jax.lax.scan(body, s, ks)[1])(s, step_keys[:, 0])
    assert float(jnp.mean(tower)) < 1e-3, float(jnp.mean(tower))
