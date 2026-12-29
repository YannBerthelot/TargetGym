"""Hidden plants, against docs/proposals/sim-to-real-0.8.0.md (sections 2, 3)
and the ``Entry`` and ``make_plant`` docstrings: level 0 is the design model
bit for bit, params traced and constant; a plant resets with the design's
draws, streams on a ``None`` step key, jits, vmaps and differentiates; it is
fixed by (split, index, level) with one draw per entry for every level; dev
and test are disjoint; hidden parameters never reach the observation; the
operators act on the plant as defined."""

import dataclasses

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, registry, scenarios, transfer
from target_gym.stream import StreamEnv
from target_gym.transfer import Entry, plants

from .conftest import CATALOGUES, CSTR, entry, rollout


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
    names = [f.name for f in dataclasses.fields(state)]  # the design's fields
    chex.assert_trees_all_equal(
        *([getattr(s, n) for n in names] for s in (state, p_state))
    )


@pytest.mark.medium  # 48 traced resets: about 10 s
@pytest.mark.parametrize("task", ["first_order", "cstr"])
def test_every_plant_resets_with_the_design_models_draws(catalogue, task):
    # What lets the evaluator script the reset and pair plant and design.
    catalogue(task, *CATALOGUES[task])

    def draws(env, params):
        return [(d["kind"], d["size"]) for d in certified.reset_draws(env, params)]

    design = draws(*tg.make(task))
    for level in (1, 2, 3):
        for plant_id in transfer.list_plants(task, "test", level):
            assert draws(*transfer.make_plant(*plant_id)) == design


def test_a_plant_streams_on_a_none_step_key_as_the_design_does(first_order):
    # scoring_runs.stream steps step_env(None, ...): the world is the stream's.
    def run(env, params):
        stream = StreamEnv(env, params, scenarios.suite(registry.get("first_order")))
        state = stream.reset_env(jax.random.PRNGKey(0), params)[1]

        def body(state, _):
            obs, state, *_ = stream.step_env(None, state, jnp.array([0.3]), params)
            return state, obs

        return jax.jit(lambda s: jax.lax.scan(body, s, None, length=20)[1])(state)

    design = run(*tg.make("first_order"))
    level0 = run(*transfer.make_plant("first_order", "test", 1, 0))
    chex.assert_trees_all_equal(level0, design)
    hidden = run(*transfer.make_plant("first_order", "test", 1, 2))
    assert np.isfinite(hidden).all() and not np.array_equal(hidden, design)


def test_rollouts_vmap_over_plants_and_match_each_plant_alone(first_order):
    pairs = [transfer.make_plant("first_order", "dev", i, level=2) for i in range(4)]
    env = pairs[0][0]
    assert all(e == env for e, _ in pairs)  # one environment: one compilation
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *[p for _, p in pairs])
    batched = jax.vmap(lambda p: rollout(env, p)[0])(stacked)
    for i, (e, p) in enumerate(pairs):
        # float32 steps, vectorised or not, agree to a few ulps over 30 steps.
        np.testing.assert_allclose(batched[i], rollout(e, p)[0], rtol=1e-5, atol=1e-6)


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
    a, again = (transfer.make_plant("first_order", "dev", 5, 2)[1] for _ in "ab")
    chex.assert_trees_all_equal(a, again)
    other = transfer.make_plant("first_order", "dev", 6, level=2)[1]
    assert all(a.transfer[n] != other.transfer[n] for n in a.transfer)
    assert (a.tau, a.leak) != (other.tau, other.leak)
    ids = transfer.list_plants("first_order", "dev", 2)
    assert ids == [transfer.PlantId("first_order", "dev", i, 2) for i in range(8)]


def test_levels_scale_one_draw_per_entry(first_order):
    # v = magnitude[level] * z with the same z: v / magnitude is level-free,
    # and each entry draws its own z.
    ratios = []
    for level in (1, 2, 3):
        p = transfer.make_plant("first_order", "dev", 4, level=level)[1]
        m = {e.name: e.magnitude[level] for e in transfer.catalogue("first_order")}
        z = {n: float(v) / m[n] for n, v in p.transfer.items()}
        z["tau_spread"] = (p.tau / 0.5 - 1) / m["tau_spread"]  # design tau 0.5
        z["input_leak"] = p.leak / m["input_leak"]
        ratios.append(z)
    for z in ratios[1:]:
        assert z == pytest.approx(ratios[0], rel=1e-5)
    assert len({round(z, 4) for z in ratios[0].values()}) == len(ratios[0])


def test_a_range_scales_each_side_and_a_shared_draw_couples_fields(only):
    # tau 0.5 drawn in (0.2, 1.4); K 1.0 in (2.0, 0.5), reversed, on one draw.
    third = (0.0, 1 / 3, 2 / 3, 1.0)
    only(
        Entry("tau", "spread", "range", "tau", third, "s", bounds=(0.2, 1.4), draw="d"),
        Entry("K", "spread", "range", "K", third, "s", bounds=(2.0, 0.5), draw="d"),
    )
    for index in range(8):
        us = []
        for level, share in ((1, 1 / 3), (2, 2 / 3), (3, 1.0)):
            p = transfer.make_plant("first_order", "dev", index, level)[1]
            assert 0.5 - 0.3 * share <= p.tau <= 0.5 + 0.9 * share
            # field = design + share (a + u (b - a) - design), solved for u
            us.append(((p.tau - 0.5) / share + 0.5 - 0.2) / 1.2)
            assert ((p.K - 1.0) / share + 1.0 - 2.0) / -1.5 == pytest.approx(us[-1])
        assert us == pytest.approx([us[0]] * 3)


def test_dev_and_test_are_disjoint_and_test_waits(first_order, monkeypatch):
    dev = [transfer.make_plant("first_order", "dev", i, 1)[1] for i in range(8)]
    test = [transfer.make_plant("first_order", "test", i, 1)[1] for i in range(8)]
    for d in dev:
        assert "x_delay" not in d.transfer
        for t in test:
            assert "x_delay" in t.transfer and d.tau != t.tau
            assert all(d.transfer[n] != t.transfer[n] for n in d.transfer)
    with pytest.raises(ValueError):  # a catalogue needs a class dev lacks
        transfer.register("first_order", [entry("x_bias", "bias", 0, 0.1)])
    monkeypatch.setattr(plants, "TEST_SEED", None)
    for build in (transfer.make_plant, transfer.list_plants):
        with pytest.raises(RuntimeError):
            build("first_order", "test", 0 if build is transfer.make_plant else 1)


def test_a_field_a_scenario_sets_is_refused(catalogue):
    # cstr's feed build-up scenario sets feed_rise: a plant would blur it.
    with pytest.raises(ValueError, match="scenario"):
        catalogue("cstr", (entry("f", "scale", "feed_rise", 0.2), *CSTR))


def test_hidden_parameters_never_reach_the_observation(only):
    # Plants differing in hidden fields read a state as the design does.
    only(
        entry("tau_spread", "scale", "tau", 0.3, kind="spread"),
        entry("input_leak", "shift", "leak", 0.2, kind="deviation"),
    )
    de, dp = tg.make("first_order")
    _, state = de.reset_env(jax.random.PRNGKey(2), dp)
    state = de.step_env(jax.random.PRNGKey(3), state, jnp.array([0.5]), dp)[1]
    expected = de.get_obs(state, dp)
    for index in range(3):
        env, params = transfer.make_plant("first_order", "dev", index, level=3)
        assert params.tau != dp.tau
        for space in ("action_space", "observation_space"):
            a, b = getattr(de, space)(dp), getattr(env, space)(params)
            assert (a.shape, a.dtype) == (b.shape, b.dtype)
        np.testing.assert_array_equal(env.get_obs(state, params), expected)


def test_a_delay_of_k_steps_shifts_the_reading_by_exactly_k(only):
    only(entry("x_delay", "delay", 0, 0.5))
    design_obs = np.asarray(rollout(*tg.make("first_order"))[0])
    dt = tg.make("first_order")[1].delta_t
    for index in range(8):
        env, params = transfer.make_plant("first_order", "dev", index, level=3)
        k = int(np.round(float(params.transfer["x_delay"]) / dt))
        obs = np.asarray(rollout(env, params)[0])
        np.testing.assert_array_equal(obs[k:, 0], design_obs[: len(design_obs) - k, 0])
        np.testing.assert_array_equal(obs[:, 1], design_obs[:, 1])  # target on time


def test_plant_noise_is_fresh_each_step_and_absent_from_the_reset(only):
    only(entry("x_noise", "noise", 0, 0.1))
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    de, dp = tg.make("first_order")
    key = jax.random.PRNGKey(0)
    chex.assert_trees_all_equal(env.reset_env(key, params)[0], de.reset_env(key, dp)[0])
    extra = np.asarray(rollout(env, params)[0] - rollout(de, dp)[0])[:, 0]
    assert np.all(extra != 0) and len(np.unique(extra)) == len(extra)


def test_a_lag_filters_what_reaches_the_inner_actuator(only):
    only(entry("valve_lag", "lag", 0, 0.2))
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    tau, dt = float(params.transfer["valve_lag"]), params.delta_t
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    held, closes = 0.0, 1 - np.exp(-dt / tau)  # the design actuator starts at 0
    for u in [0.8, 0.8, -0.4, 0.1, 0.1]:
        out = env.step_env(jax.random.PRNGKey(1), state, jnp.array([u]), params)
        state, info = out[1], out[4]
        held += closes * (u - held)
        assert float(info["applied_action"][0]) == pytest.approx(held, rel=1e-5)


# Re-audit round 3, item 3 (2026-12-26). Contract: the test seed is data
# (``data/transfer/confirmation/test_seed.json``), outside the operators' fingerprint, and
# a part of its own: a record run on another seed reads stale by
# ``test_seed`` alone. A record stored before the part existed ran on
# 1485577074, the only seed the test split had (commit afb88e3d).
def test_the_test_seed_is_a_record_part_of_its_own(monkeypatch):
    import json

    from target_gym.transfer import report

    stored = json.loads(
        (
            report.SRC / "target_gym/data/transfer/confirmation/test_seed.json"
        ).read_text()
    )
    assert plants.TEST_SEED == stored["seed"]
    monkeypatch.setattr(plants, "TEST_SEED", 1485577074)
    record = {"transfer_parts": report.parts("cstr")}
    legacy = {"transfer_parts": {k: v for k, v in record["transfer_parts"].items()
                                 if k != "test_seed"}}  # fmt: skip
    assert report.stale("cstr", legacy) == report.stale("cstr", record)
    monkeypatch.setattr(plants, "TEST_SEED", 7)
    assert (
        set(report.stale("cstr", record)) - set(report.stale("cstr", legacy)) == set()
    )
    assert "test_seed" in report.stale("cstr", record)
    assert "operators" not in set(report.stale("cstr", record)) - set(
        report.stale("cstr", {"transfer_parts": report.parts("cstr")})
    )
