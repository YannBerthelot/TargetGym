"""The kiln's score in euros (v1 item 2; owner's picks of 2026-12-05).

Contract, from the owner's picks and the sourced price list
(docs/proposals/v1-cement-kiln.md), never from the code:

- a step costs the kiln burner's coal, the coal's CO2 at the EU allowance
  price, and the clinker made while discharge free lime is over the day's
  limit, at the clinker's whole value; nothing else (process CO2 and kiln
  speed are not charged);
- coal: USD 113/t at 6,000 kcal/kg (25.1208 GJ/t, IEA ARA CIF 2024), at
  1.0824 USD per EUR (ECB, 2024), on the model's 26 MJ/kg coal;
- CO2: 94.6 kg per GJ of coal (EU 2018/2066 Annex VI, IPCC 2006) at EUR 64.8/t
  (EEA, 2024 average);
- clinker: EUR 58.8/t (Eurostat, extra-EU imports 2024), the raw meal less its
  carbonate's CO2 (0.79 x 0.44 of its mass);
- a trip costs 24 h of the kiln's nominal clinker at that value, once;
- each window draws its free-lime limit uniformly in 1.0 to 2.0 %;
- the heat the kiln holds (solids and lining above ambient) is valued at the
  coal's fuel and carbon cost per joule, for the edge charge, with the solids
  at the kiln's design holdup: the value reads the kiln's temperatures, not the
  speed or the feed of the last step, so a last-step speed drop earns nothing
  (audit tasks-energy-1, cement_kiln-v2);
- the window is charged that value both ways (owner, 2026-12-07, "Charge both
  ways"): the heat it ends without against its start, and a fuller kiln
  credited, so a fuel cut in the window's last minutes keeps at most the coal
  that would have left with the exhaust, under 0.1 % of a window.

Expected values are worked by hand from those figures below.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.cement_kiln.env import CementKilnParams
from target_gym.cement_kiln.env_jax import CementKiln

# EUR per kg of the model's 26 MJ/kg coal: 113 / 25.1208 / 1.0824 EUR/GJ x 0.026.
COAL_EUR_PER_KG = 113.0 / 25.1208 / 1.0824 * 0.026  # 0.10805
# EUR of CO2 per kg of that coal: 0.026 GJ x 94.6 kg/GJ x 64.8 EUR / 1000 kg.
CARBON_EUR_PER_KG = 0.026 * 94.6 * 64.8 / 1000.0  # 0.15938
CLINKER_EUR_PER_T = 58.8
CLINKER_SHARE = 1.0 - 0.79 * 0.44  # of the raw meal's mass
DT = 30.0


@pytest.fixture(scope="module")
def env():
    return CementKiln()


@pytest.fixture(scope="module")
def params():
    return CementKilnParams()


@pytest.fixture(scope="module")
def state(env, params):
    return env.reset_env(jax.random.PRNGKey(3), params)[1]


def _terms(env, state, params):
    return {k: float(v) for k, v in env.reward_terms(state, params).items()}


def test_a_step_costs_its_coal_and_the_coals_co2(env, state, params):
    s = state.replace(fuel=jnp.asarray(2.0, state.fuel.dtype))
    terms = _terms(env, s, params)
    coal_kg = 2.0 * DT
    assert terms["fuel"] == pytest.approx(coal_kg * COAL_EUR_PER_KG, rel=1e-5)
    assert terms["carbon"] == pytest.approx(coal_kg * CARBON_EUR_PER_KG, rel=1e-5)


def test_carbon_costs_more_than_the_coal_itself(env, state, params):
    terms = _terms(env, state, params)
    assert terms["carbon"] > terms["fuel"] > 0.0


def _with_discharge_lime(state, lime):
    return state.replace(lime=state.lime.at[-1].set(lime))


def test_clinker_under_the_limit_costs_nothing_more(env, state, params):
    s = _with_discharge_lime(state.replace(target_lime=jnp.asarray(0.015)), 0.0149)
    assert _terms(env, s, params)["off_spec"] == 0.0


def test_clinker_over_the_limit_costs_its_whole_value(env, state, params):
    meal = 50.0
    s = state.replace(
        target_lime=jnp.asarray(0.015), raw_meal=jnp.asarray(meal, state.raw_meal.dtype)
    )
    s = _with_discharge_lime(s, 0.0151)
    clinker_t = meal * CLINKER_SHARE * DT / 1000.0
    want = clinker_t * CLINKER_EUR_PER_T  # about EUR 57.4
    assert _terms(env, s, params)["off_spec"] == pytest.approx(want, rel=1e-5)


def test_the_score_charges_nothing_but_coal_carbon_and_off_spec(env, state, params):
    assert set(_terms(env, state, params)) == {"fuel", "carbon", "off_spec", "failure"}


def test_a_trip_costs_a_day_of_the_kilns_clinker(params):
    nominal_t_per_step = 53.82 * CLINKER_SHARE * DT / 1000.0
    want = 24 * 120 * nominal_t_per_step * CLINKER_EUR_PER_T  # about EUR 178,000
    lump = params.restart_steps * params.failure_cost
    assert lump == pytest.approx(want, rel=1e-4)


def test_each_window_draws_its_limit_between_1_and_2_percent(env, params):
    keys = jax.random.split(jax.random.PRNGKey(0), 512)
    limits = np.asarray(
        jax.vmap(lambda k: env.reset_env(k, params)[1].target_lime)(keys)
    )
    assert limits.min() >= 0.010 and limits.max() <= 0.020
    # Uniform: the whole range is reached, both ends within 2 % of it.
    assert limits.min() < 0.0102 and limits.max() > 0.0198


def test_the_observation_reads_the_limit_in_percent(env, state, params):
    obs = env.get_obs(state.replace(target_lime=jnp.asarray(0.0137)), params)
    assert float(obs[7]) == pytest.approx(1.37, abs=1e-5)


def test_the_lining_s_heat_is_valued_at_the_coals_cost_per_joule(env, state, params):
    """Ten kelvin more in every lining zone is ten times the lining's mass times
    its heat capacity: 16 zones of pi x 4 m x 3.75 m x 0.2 m of brick at 2200
    kg/m3 and 900 J/(kg K), valued at the coal's fuel and carbon cost per joule.
    Tolerance: the store is about EUR 5,000 in float32 (ulp about 5e-4), so the
    difference of two stores carries about 1e-3; 10 K makes that 3e-5 of it."""
    lining_j_per_k = 16 * math.pi * 4.0 * (60.0 / 16) * 0.2 * 2200.0 * 900.0
    eur_per_j = (COAL_EUR_PER_KG + CARBON_EUR_PER_KG) / 26e6
    warmer = state.replace(T_wall=state.T_wall + 10.0)
    gained = float(env.stored_value(warmer, params) - env.stored_value(state, params))
    assert gained == pytest.approx(
        10.0 * lining_j_per_k * eur_per_j, rel=1e-4
    )  # EUR 30.7


def test_the_heat_value_does_not_read_the_last_step_s_speed_or_feed(env, state, params):
    for rpm, meal in ((2.0, 1.0), (4.5, 1.0), (3.0, 1.3)):
        moved = state.replace(
            rpm=jnp.asarray(rpm), raw_meal=state.raw_meal * jnp.asarray(meal)
        )
        assert float(env.stored_value(moved, params)) == float(
            env.stored_value(state, params)
        )


def test_a_colder_kiln_holds_less_value(env, state, params):
    colder = state.replace(T_solid=state.T_solid - 50.0, T_wall=state.T_wall - 50.0)
    assert float(env.stored_value(colder, params)) < float(
        env.stored_value(state, params)
    )


def test_the_window_is_charged_the_heat_it_ends_without_and_credited_more():
    """The score reads the mean cost a step over the scored window, after an
    hour's burn-in (the reset lines the kiln out at its nominal fuel, 1.72 %
    free lime, whatever the day's limit), plus the kiln's heat value lost
    across the window, less the value a fuller kiln gained, so a fuel cut at
    the window's end pays for the heat it takes out wherever the window ends."""
    from types import SimpleNamespace

    from target_gym import evaluation
    from target_gym.registry import REGISTRY

    spec = REGISTRY["cement_kiln"]
    n = 700
    cost = np.full(n, 10.0)
    cost[:120] = 1e6  # the burn-in's hour is not read
    store = np.full(n, 5000.0)
    store[-1] = 5000.0 - 580.0  # the window (steps 120 to 699) ends EUR 580 short
    short = SimpleNamespace(cost=cost, terms={"stored_value": store})
    assert evaluation.episode_cost(spec, short) == pytest.approx(10.0 + 1.0)
    store[-1] = 5000.0 + 580.0  # a fuller kiln is credited EUR 580
    fuller = SimpleNamespace(cost=cost, terms={"stored_value": store})
    assert evaluation.episode_cost(spec, fuller) == pytest.approx(10.0 - 1.0)


class _CutAtEnd:
    """The frozen expert, with its fuel at the minimum over the window's last
    ``steps`` steps of 700."""

    def __init__(self, expert, steps):
        self.expert, self.start = expert, 700 - steps

    def reset(self, n_envs=None):
        t = jnp.zeros(() if n_envs is None else (n_envs,), jnp.int32)
        return (self.expert.reset(n_envs), t)

    def step(self, memory, obs):
        inner, t = memory
        action, inner = self.expert.step(inner, obs)
        cut = jnp.where(t >= self.start, -1.0, action[..., 0])
        return action.at[..., 0].set(cut), (inner, t + 1)


@pytest.mark.medium
@pytest.mark.parametrize("steps", [2, 6])  # 1 and 3 min
def test_a_fuel_cut_at_the_windows_end_keeps_only_the_exhaust_share(steps):
    """Seed 209 is one on which the frozen expert ends the window with more heat
    than it started with (the end probe of 2026-12-06). There a cut's lost heat
    went uncharged and a 1 to 3 min cut kept all the coal it saved, up to 0.5 %
    of the window. Charged both ways, a cut keeps only the coal whose heat the
    kiln would not have stored (the exhaust's and the shell's share): bounded
    here by 15 % of the coal and CO2 it saves (the probe measured 4.5 to 12 %
    over 2 to 6 steps on seeds 200 to 209) and by 0.1 % of the window's cost."""
    import target_gym as tg
    from target_gym import evaluation, scorecard
    from target_gym.registry import REGISTRY

    spec, ref = REGISTRY["cement_kiln"], tg.make_reference("cement_kiln")
    params = ref.params("normal")

    def run(policy):
        r = scorecard.rollouts(spec, params, policy, [209], terms=True)
        w = evaluation.scored_window(spec, r["reward"].shape[1])
        coal = sum(np.asarray(r[f"term:{k}"])[0, w].sum() for k in ("fuel", "carbon"))
        return float(scorecard.episode_costs(spec, r)[0]), float(coal), w

    cost, coal, w = run(ref)
    cost_cut, coal_cut, _ = run(_CutAtEnd(ref, steps))
    scored = w.stop - w.start
    gain = (cost - cost_cut) * scored  # EUR over the window
    saved = coal - coal_cut  # EUR of coal and CO2 the cut did not buy
    assert saved > 0.0
    assert gain <= 0.15 * saved
    assert gain < 1e-3 * cost * scored
