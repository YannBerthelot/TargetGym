"""plane's end energy is charged both ways (owner, 2026-12-06, relayed: protocol
item 1, no gameable end; the racetrack's form, plane3d/hold.py on PR 251).

Contract:

- The aircraft's flight energy is a store (``env.stored_value``) on the score's
  own scale: the economy term charges fuel at ``economy_weight /
  economy_scale`` a kilogram (``plane.dynamics.economy_cost`` at a step of 1 s),
  so the store is that times ``price * M0 * (g z + V^2 / 2)``. ``M0`` is the
  window's mass (``initial_mass``), ``V`` the true airspeed with the gust taken
  out (the gust is the air's, not the aircraft's), and ``price`` the fuel the
  engines burn for a joule of thrust work at the window's level and assigned
  speed: the A320's ``3.38e-8 V + 1.04e-5 sqrt(T / T0)`` kg/(N s)
  (plane/PHYSICS.md, Amendment 5) over that airspeed.
- The evaluation charges the store's change across the scored window both ways,
  once (``edge_charge`` with ``edge_credit``), as the racetrack's and pH's.
- So an end with less energy than the window began with pays for it, and one
  with more is credited; the expert, which ends holding its level and speed,
  pays almost nothing. (A cut to idle does not pay on plane even uncharged: the
  bands and the cost index's time outweigh the fuel, unlike the racetrack.)

Hand-derived: at 10 000 m, ISA T = 288.15 - 6.5 x 10 = 223.15 K, sqrt(T / T0) =
sqrt(0.774423) = 0.880013; at 200 m/s, (3.38e-8 x 200 + 1.04e-5 x 0.880013) /
200 = (6.76e-6 + 9.152135e-6) / 200 = 7.956068e-8 kg/J.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import evaluation, scorecard
from target_gym.registry import get

G = 9.81


def _held(scenario="calm"):
    env, params = tg.make("plane", scenario=scenario)
    _, state = env.reset_env(jax.random.PRNGKey(4), params)
    return env, params, state


def test_the_energy_price_is_the_fuel_for_a_joule_of_thrust_work():
    from target_gym.plane.env import energy_price

    _, params = tg.make("plane", scenario="calm")
    assert float(energy_price(200.0, 10000.0, params)) == pytest.approx(
        7.956068e-8, rel=1e-5
    )


def test_height_at_one_airspeed_is_worth_its_fuel_on_the_scores_scale():
    from target_gym.plane.env import target_airspeed

    env, params, s = _held()
    assert params.wind_shear_x == 0.0  # so 10 m more height leaves the airspeed
    level = float(s.target_altitude)
    v = float(target_airspeed(s.replace(z=s.target_altitude), params))
    root = np.sqrt((288.15 - 0.0065 * level) / 288.15)
    price = (3.38e-8 * v + 1.04e-5 * root) / v
    scale = params.economy_weight / params.economy_scale
    higher = s.replace(z=s.z + 10.0)
    gained = float(env.stored_value(higher, params) - env.stored_value(s, params))
    # float32: each store is about 600, where a float32 step is 6.1e-5, and the
    # gain is the difference of two: 1.2e-4, about 3e-4 of it.
    assert gained == pytest.approx(
        scale * price * params.initial_mass * G * 10.0, abs=1.5e-4
    )


def test_a_gust_does_not_move_the_store():
    env, params, s = _held()
    gusty = s.replace(gust_x=jnp.asarray(5.0, s.gust_x.dtype))
    assert float(env.stored_value(gusty, params)) == float(env.stored_value(s, params))


def test_the_evaluation_charges_the_store_both_ways():
    ev = evaluation.of(get("plane"))
    assert ev.edge_charge == "stored_value"
    assert ev.edge_credit is True
    assert ev.unscored_steps >= 1


class _ThrottleAtTheEnd:
    """The expert, with the throttle held at ``lever`` over the window's last
    ``n`` steps (the observation carries no clock, so the policy counts)."""

    def __init__(self, expert, lever, n, steps):
        self.expert, self.lever, self.n, self.steps = expert, lever, n, steps

    def reset(self, n_envs=None):
        clock = jnp.zeros(() if n_envs is None else (n_envs,), jnp.int32)
        return (self.expert.reset(n_envs), clock)

    def step(self, memory, obs):
        inner, t = memory
        action, inner = self.expert.step(inner, obs)
        late = t >= self.steps - self.n
        action = jnp.where(late, action.at[0].set(self.lever), action)
        return action, (inner, t + 1)


@pytest.mark.medium
@pytest.mark.parametrize("lever, sign", [(-1.0, 1.0), (1.0, -1.0)])
def test_an_end_with_less_energy_pays_and_one_with_more_is_credited(lever, sign):
    # Idle over the last 30 s ends with less energy than the window began
    # with: charged, it costs more than uncharged. Full power ends with more:
    # credited, it costs less (edge_credit, both ways).
    spec = get("plane")
    _, params = tg.make("plane", scenario="calm")
    steps = int(params.max_steps_in_episode)
    policy = _ThrottleAtTheEnd(tg.make_expert("plane"), lever, 30, steps)
    out = scorecard.rollouts(spec, params, policy, [200, 201])
    charged = scorecard.episode_costs(spec, out)
    window = evaluation.scored_window(spec, steps)
    uncharged = -np.asarray(out["reward"])[:, window].mean(1)
    assert np.all(sign * (charged - uncharged) > 0)


@pytest.mark.medium
def test_the_expert_pays_almost_no_end_charge():
    # The expert ends holding its level and speed, as it began: at most the
    # bands' 65 ft and 10 kt apart, 73.5 t x (9.81 x 20 + 230 x 5) J, about
    # 1e8 J, 8 kg of fuel, 6.5 on the score's scale over 1 799 steps: 0.004 a
    # step against a cost near 1.
    spec = get("plane")
    _, params = tg.make("plane", scenario="normal")
    steps = int(params.max_steps_in_episode)
    out = scorecard.rollouts(spec, params, tg.make_expert("plane"), [200, 201, 202])
    charged = scorecard.episode_costs(spec, out)
    window = evaluation.scored_window(spec, steps)
    uncharged = -np.asarray(out["reward"])[:, window].mean(1)
    assert np.all(np.abs(charged - uncharged) <= 0.004 * uncharged)
