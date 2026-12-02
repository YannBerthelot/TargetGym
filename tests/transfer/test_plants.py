"""Hidden plants through ``transfer.make_plant`` and ``list_plants``.

Contract (docs/proposals/sim-to-real-0.8.0.md, sections 2 and 3, and the
``Entry`` and ``make_plant`` docstrings):

- a plant has the task's observation and action spaces; level 0 is the design
  model bit for bit, with params traced and closed over as constants;
- a plant's reset makes exactly the design model's draws, in order;
- a rollout jits, vmaps over plants and differentiates;
- a plant is fixed by (split, index, level); one draw per entry serves every
  level; ``dev`` and ``test`` plants are disjoint and ``test`` carries a class
  ``dev`` lacks; ``test`` waits for the owner's seed;
- hidden parameters never reach the observation;
- the operators act on the plant as defined: a delay of k steps shifts the
  reading by exactly k, a lag filters what reaches the inner actuator.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, transfer
from target_gym.transfer import plants

from .conftest import CATALOGUES, Leaky, design_fields, entry, rollout


@pytest.mark.parametrize("mode", ["traced", "constant"])
@pytest.mark.parametrize("task", ["first_order", "cstr"])
def test_level_zero_is_the_design_model_bit_for_bit(catalogue, task, mode):
    # The test split carries every fixture entry, delay and noise included.
    catalogue(task, *CATALOGUES[task])
    design_env, design_params = tg.make(task)
    obs, reward, state = rollout(design_env, design_params, mode=mode)
    env, params = transfer.make_plant(task, "test", 3, level=0)
    p_obs, p_reward, p_state = rollout(env, params, mode=mode)
    chex.assert_trees_all_equal((obs, reward), (p_obs, p_reward))
    cls = type(state)
    chex.assert_trees_all_equal(design_fields(state, cls), design_fields(p_state, cls))


@pytest.mark.parametrize("task", ["first_order", "cstr"])
def test_every_plant_resets_with_the_design_models_draws(catalogue, task):
    # What lets the evaluator script the reset and pair plant and design.
    catalogue(task, *CATALOGUES[task])

    def draws(env, params):
        return [(d["kind"], d["size"]) for d in certified.reset_draws(env, params)]

    design = draws(*tg.make(task))
    for plant_id in transfer.list_plants(task, "test", level=2):
        assert draws(*transfer.make_plant(*plant_id)) == design


def test_a_plant_keeps_the_tasks_spaces(first_order):
    design_env, design_params = tg.make("first_order")
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    for space in ("action_space", "observation_space"):
        a, b = getattr(design_env, space)(design_params), getattr(env, space)(params)
        assert (a.shape, a.dtype) == (b.shape, b.dtype)
    obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
    assert obs.shape == design_env.observation_space(design_params).shape


def test_rollouts_vmap_over_plants_and_match_each_plant_alone(first_order):
    pairs = [transfer.make_plant("first_order", "dev", i, level=2) for i in range(4)]
    env = pairs[0][0]
    assert all(e == env for e, _ in pairs)  # one environment: one compilation

    def stack(*xs):
        return jnp.stack([jnp.asarray(x) for x in xs])

    batched = jax.vmap(lambda p: rollout_obs(env, p))(
        jax.tree.map(stack, *[p for _, p in pairs])
    )
    for i, (e, p) in enumerate(pairs):
        # float32 steps, vectorised or not, agree to a few ulps over 30 steps.
        np.testing.assert_allclose(batched[i], rollout_obs(e, p), rtol=1e-5, atol=1e-6)


def rollout_obs(env, params):
    return rollout(env, params)[0]


@pytest.mark.parametrize("level", [0, 2])
def test_gradients_flow_through_a_plant_rollout(first_order, level):
    env, params = transfer.make_plant("first_order", "dev", 2, level=level)

    def cost(env, params, u):
        obs, state = env.reset_env(jax.random.PRNGKey(0), params)

        def body(carry, t):
            obs, state = carry
            obs, state, r, _, _ = env.step_env(
                jax.random.PRNGKey(t), state, u - 0.5 * obs[:1], params
            )
            return (obs, state), r

        return jax.lax.scan(body, (obs, state), jnp.arange(20))[1].sum()

    g = jax.grad(lambda u: cost(env, params, u))(jnp.array([0.3]))
    assert np.isfinite(g).all() and (g != 0).all()
    if level == 0:
        design = jax.grad(lambda u: cost(*tg.make("first_order"), u))(jnp.array([0.3]))
        np.testing.assert_allclose(g, design, rtol=1e-6)


def test_a_plant_is_fixed_by_split_index_and_level(first_order):
    a = transfer.make_plant("first_order", "dev", 5, level=2)[1]
    chex.assert_trees_all_equal(
        a, transfer.make_plant("first_order", "dev", 5, level=2)[1]
    )
    other = transfer.make_plant("first_order", "dev", 6, level=2)[1]
    assert all(a.transfer[n] != other.transfer[n] for n in a.transfer)
    assert (a.tau, a.leak) != (other.tau, other.leak)
    assert transfer.list_plants("first_order", "dev", 2) == [
        transfer.PlantId("first_order", "dev", i, 2) for i in range(8)
    ]


def test_levels_scale_one_draw_per_entry(first_order):
    # v = magnitude[level] * z with the same z: v / magnitude is level-free,
    # and each entry draws its own z.
    design_tau = tg.make("first_order")[1].tau
    ratios = []
    for level in (1, 2, 3):
        p = transfer.make_plant("first_order", "dev", 4, level=level)[1]
        m = {e.name: e.magnitude[level] for e in transfer.catalogue("first_order")}
        z = {n: float(v) / m[n] for n, v in p.transfer.items()}
        z["tau_spread"] = (p.tau / design_tau - 1) / m["tau_spread"]
        z["input_leak"] = p.leak / m["input_leak"]
        ratios.append(z)
    for z in ratios[1:]:
        assert z == pytest.approx(ratios[0], rel=1e-5)
    assert len({round(z, 4) for z in ratios[0].values()}) == len(ratios[0])


def test_dev_and_test_plants_are_disjoint(first_order):
    dev = [transfer.make_plant("first_order", "dev", i, 1)[1] for i in range(8)]
    test = [transfer.make_plant("first_order", "test", i, 1)[1] for i in range(8)]
    for d in dev:
        assert "x_delay" not in d.transfer
        for t in test:
            assert "x_delay" in t.transfer
            assert all(d.transfer[n] != t.transfer[n] for n in d.transfer)
            assert d.tau != t.tau


def test_the_test_split_waits_for_the_owners_seed(first_order, monkeypatch):
    monkeypatch.setattr(plants, "TEST_SEED", None)
    with pytest.raises(RuntimeError):
        transfer.make_plant("first_order", "test", 0, 1)
    with pytest.raises(RuntimeError):
        transfer.list_plants("first_order", "test", 1)


def test_a_catalogue_needs_a_class_dev_lacks():
    with pytest.raises(ValueError):
        transfer.register("first_order", [entry("x_bias", "bias", 0, 0.1)])


def test_hidden_parameters_never_reach_the_observation(catalogue):
    # Plants that differ only in hidden fields read a state alike, and as the
    # design model reads it.
    catalogue(
        "first_order",
        (
            entry("tau_spread", "scale", "tau", 0.3, kind="spread"),
            entry("input_leak", "shift", "leak", 0.2, kind="deviation"),
            entry("x_bias", "bias", 0, 0.1, splits=("test",)),
        ),
        Leaky,
    )
    design_env, design_params = tg.make("first_order")
    _, state = design_env.reset_env(jax.random.PRNGKey(2), design_params)
    state = design_env.step_env(
        jax.random.PRNGKey(3), state, jnp.array([0.5]), design_params
    )[1]
    expected = design_env.get_obs(state, design_params)
    for index in range(3):
        env, params = transfer.make_plant("first_order", "dev", index, level=3)
        assert params.tau != design_params.tau
        np.testing.assert_array_equal(env.get_obs(state, params), expected)


def test_a_delay_of_k_steps_shifts_the_reading_by_exactly_k(catalogue):
    catalogue(
        "first_order",
        (
            entry("x_delay", "delay", 0, 0.5),
            entry("x_bias", "bias", 0, 0.1, splits=("test",)),
        ),
    )
    design_obs = np.asarray(rollout(*tg.make("first_order"))[0])
    dt = tg.make("first_order")[1].delta_t
    for index in range(8):
        env, params = transfer.make_plant("first_order", "dev", index, level=3)
        k = int(np.round(float(params.transfer["x_delay"]) / dt))
        obs = np.asarray(rollout(env, params)[0])
        np.testing.assert_array_equal(obs[k:, 0], design_obs[: len(design_obs) - k, 0])
        np.testing.assert_array_equal(
            obs[:, 1], design_obs[:, 1]
        )  # the target is not read late


def test_plant_noise_is_fresh_each_step_and_absent_from_the_reset(catalogue):
    catalogue(
        "first_order",
        (
            entry("x_noise", "noise", 0, 0.1),
            entry("x_bias", "bias", 0, 0.1, splits=("test",)),
        ),
    )
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    design_env, design_params = tg.make("first_order")
    reset = env.reset_env(jax.random.PRNGKey(0), params)[0]
    np.testing.assert_array_equal(
        reset, design_env.reset_env(jax.random.PRNGKey(0), design_params)[0]
    )
    extra = np.asarray(rollout(env, params)[0] - rollout(design_env, design_params)[0])[
        :, 0
    ]
    assert np.all(extra != 0) and len(np.unique(extra)) == len(extra)


def test_a_lag_filters_what_reaches_the_inner_actuator(catalogue):
    catalogue(
        "first_order",
        (
            entry("valve_lag", "lag", 0, 0.2),
            entry("x_bias", "bias", 0, 0.1, splits=("test",)),
        ),
    )
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    tau, dt = float(params.transfer["valve_lag"]), params.delta_t
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    commands = [0.8, 0.8, -0.4, 0.1, 0.1]
    held, closes = 0.0, 1 - np.exp(-dt / tau)  # the design actuator starts at 0
    for u in commands:
        _, state, _, _, info = env.step_env(
            jax.random.PRNGKey(1), state, jnp.array([u]), params
        )
        held += closes * (u - held)
        assert float(info["applied_action"][0]) == pytest.approx(held, rel=1e-5)
