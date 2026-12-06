"""The hold's end energy is charged (owner, 2026-12-05: "Charge the end
energy"; PR 251's open question).

Contract:

- The aircraft's flight energy is a store, valued in kg of fuel
  (``env.stored_value``): ``price * M0 * (g z + V^2 / 2)``, with ``M0`` the
  window's mass (``initial_mass``), ``V`` the true airspeed in the steady wind
  (a gust is the air's, not the aircraft's), and ``price`` the fuel the engines
  burn for a joule of thrust work at the hold's level and assigned speed: the
  A320's fuel per newton-second, ``3.38e-8 V + 1.04e-5 sqrt(T / T0)`` kg/(N s)
  (plane/PHYSICS.md; HAMMAMI eq. 2.1 and 2.2), over that true airspeed.
- The evaluation charges the store's change across the scored window both ways,
  once (``evaluation.Evaluation``, ``edge_charge`` with ``edge_credit``, as pH's
  tanks): energy is what thrust buys and what slowing gives back, at one price,
  so ending slower saves nothing and ending faster costs nothing.
- So a cut to idle over the window's last minute, which the uncharged score
  credited as the fuel it saved (the one-off of 2026-11-24), saves at most a
  fifth of that once charged: the price is the first-order cost of the energy
  the cut spends; what is left is second order (the drag moving as the speed
  falls).

Hand-derived: at 5 000 m, T = 255.65 K, sqrt(T / T0) = 0.941918; the hold's
true airspeed there ``v`` gives ``(3.38e-8 v + 9.79595e-6) / v`` kg/J. Ten
metres more height at one airspeed is worth that price times M0 g 10.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import evaluation, scorecard
from target_gym.registry import get

RACETRACK = "plane3d_racetrack"
G, M0 = 9.81, 73_500.0


def _held(level=5000.0):
    env, params = tg.make(RACETRACK, scenario="calm")
    params = params.replace(target_altitude_range=(level, level))
    _, state = env.reset_env(jax.random.PRNGKey(4), params)
    return env, params, state


def test_the_energy_price_is_the_fuel_for_a_joule_of_thrust_work():
    # At 120 m/s and 5 000 m: 3.38e-8 x 120 + 1.04e-5 x 0.941918 = 1.385195e-5
    # kg/(N s), over 120 m/s 1.154329e-7 kg/J.
    from target_gym.plane3d.hold import energy_price

    _, params = tg.make(RACETRACK, scenario="calm")
    assert float(energy_price(120.0, 5000.0, params)) == pytest.approx(
        1.154329e-7, rel=1e-5
    )


def test_height_at_one_airspeed_is_worth_its_thrust_work_in_fuel():
    from target_gym.plane3d.hold import assigned_tas

    env, params, s = _held()
    v = float(assigned_tas(5000.0, M0, 5000.0, params))
    price = (3.38e-8 * v + 1.04e-5 * 0.941918) / v
    higher = s.replace(z=s.z + 10.0)
    gained = float(env.stored_value(higher, params) - env.stored_value(s, params))
    assert gained == pytest.approx(price * M0 * G * 10.0, rel=1e-4)


def test_a_gust_does_not_move_the_store():
    env, params, s = _held()
    gusty = s.replace(gust_x=jnp.asarray(5.0, s.gust_x.dtype))
    assert float(env.stored_value(gusty, params)) == float(env.stored_value(s, params))


def test_the_evaluation_charges_the_store_both_ways():
    ev = evaluation.of(get(RACETRACK))
    assert ev.edge_charge == "stored_value"
    assert ev.edge_credit is True
    assert ev.unscored_steps >= 1


class _IdleAtTheEnd:
    """The expert, with the throttle at idle over the window's last ``n``
    steps (the observation carries no clock, so the policy counts)."""

    def __init__(self, expert, n, steps):
        self.expert, self.n, self.steps = expert, n, steps

    def reset(self, n_envs=None):
        clock = jnp.zeros(() if n_envs is None else (n_envs,), jnp.int32)
        return (self.expert.reset(n_envs), clock)

    def step(self, memory, obs):
        inner, t = memory
        action, inner = self.expert.step(inner, obs)
        late = t >= self.steps - self.n
        action = jnp.where(late, action.at[0].set(-1.0), action)
        return action, (inner, t + 1)


@pytest.mark.medium
def test_a_cut_to_idle_at_the_end_saves_almost_nothing_once_charged():
    spec = get(RACETRACK)
    _, params = tg.make(RACETRACK, scenario="calm")
    steps = int(params.max_steps_in_episode)
    expert = tg.make_expert(RACETRACK)
    seeds = [200, 201]
    base = scorecard.rollouts(spec, params, expert, seeds)
    cut = scorecard.rollouts(spec, params, _IdleAtTheEnd(expert, 60, steps), seeds)
    charged = scorecard.episode_costs(spec, cut) - scorecard.episode_costs(spec, base)
    window = evaluation.scored_window(spec, steps)
    uncharged = np.asarray(cut["reward"])[:, window].mean(1) - np.asarray(
        base["reward"]
    )[:, window].mean(1)
    uncharged = -uncharged  # cost is minus the reward
    assert np.all(uncharged < 0)  # the cut burns less fuel inside the window
    assert np.all(np.abs(charged) <= 0.2 * np.abs(uncharged))


# Contract (base.canonical_reset; record_v1's doing-nothing line, the hidden
# plants' actuator memory): the hold's actuators start where the reset left
# them, its trim (``trim_action``: the throttle and pitch that hold the
# established level, wings level). So holding them is level flight: a minute
# of it in still air stays inside the 100 ft band.


def test_doing_nothing_holds_the_trim_the_reset_left():
    env, params = tg.make(RACETRACK, scenario="calm")
    _, s = env.reset_env(jax.random.PRNGKey(5), params)
    held = env.initial_action(s, params)
    np.testing.assert_array_equal(np.asarray(s.actuator_held), np.asarray(held))
    np.testing.assert_allclose(held, env.trim_action(s, params))
    level = float(s.target_altitude)
    for t in range(60):
        s = env.step_env(jax.random.PRNGKey(t), s, held, params)[1]
    assert abs(float(s.z) - level) < 100 * 0.3048
