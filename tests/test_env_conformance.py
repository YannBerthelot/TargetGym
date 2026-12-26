"""Shared conformance contract, run against every registered environment.

Motivation
----------
TargetGym's per-environment tests were thorough about *shapes* and *signs* but
each was written in isolation, so a defect in a shared convention could hide in
one environment while the others were fine. The glass furnace's pull-rate
disturbance is the worked example: it read its randomness from the PRNG key
handed to ``step_env``, but every rollout helper in this repository
(``runners.rollout``, ``save_video``, the ``lax.scan`` bodies in the
runners) passed *the same key at every step*. The "AR(1) noise" was therefore a
deterministic monotone ramp, and 334 passing tests said nothing about it.

Anything asserted here is a claim about *all* environments, so a new
environment inherits the whole battery by adding one line to
``target_gym.registry``. A test in an environment's own folder is for that
plant's physics and bounds: a contract every plant shares goes here, once, and
is not repeated there.

Grouped by concern:
    1. Reset contract
    2. Step contract (incl. the gymnax >= 1.0 six-value API)
    3. Determinism and PRNG hygiene
    4. Numerical health over a full episode
    5. JAX transform compatibility (jit / vmap / scan)
    6. Baseline coverage

The reward, the episode length, the failure cost and the target changes are
also checked on every task, in ``test_reward_contract.py``,
``test_episode_length.py``, ``test_failure_cost_bound.py`` and
``test_target_changes.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import target_gym as tg
from target_gym import registry
from target_gym import reward as R

ALL_SPECS = list(registry.all_specs())
SPEC_IDS = [s.name for s in ALL_SPECS]


@pytest.fixture(params=ALL_SPECS, ids=SPEC_IDS)
def spec(request):
    return request.param


def _zero_action(env, params):
    """A valid mid-range action for this environment."""
    space = env.action_space(params)
    return jnp.zeros(space.shape, dtype=jnp.float32)


def _leaves(state):
    """Flatten a state pytree to finite-checkable arrays."""
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(state)]


def _state_is_finite(state):
    return all(
        np.all(np.isfinite(leaf)) for leaf in _leaves(state) if leaf.dtype.kind == "f"
    )


# ---------------------------------------------------------------------------
# 1. Reset contract
# ---------------------------------------------------------------------------


def test_reset_returns_obs_matching_observation_space(spec):
    env, params = spec.make_env(), spec.make_test_params()
    obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
    space = env.observation_space(params)
    assert obs.shape == space.shape == env.obs_shape
    assert obs.dtype == space.dtype
    assert np.all(np.isfinite(np.asarray(obs)))


def test_reset_obs_is_the_observation_of_the_reset_state(spec):
    env, params = spec.make_env(), spec.make_test_params()
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)
    assert jnp.allclose(obs, env.get_obs(state, params))


def test_get_obs_without_params_reads_the_defaults_or_refuses(spec):
    """An observation that depends on the episode's parameters may refuse to
    guess them (the 2D aircraft does), but must not use something else."""
    env = spec.make_env()
    params = env.default_params
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    try:
        bare = env.get_obs(state)
    except ValueError:
        return
    assert jnp.allclose(bare, env.get_obs(state, params))


def test_a_reset_state_is_neither_terminated_nor_truncated(spec):
    env, params = spec.make_env(), spec.make_test_params()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    assert not bool(env.is_terminated(state, params))
    assert not bool(env.is_truncated(state, params))


def test_env_declares_where_the_value_and_its_target_live(spec):
    """Both index attributes must exist and address finite observations.

    ``runners.rollout`` reads both to know what it is plotting and scoring, so
    an environment missing one cannot be rolled out at all. That is not a
    theoretical failure: ``Plane3DRacetrack`` shipped without
    ``obs_target_index``, and since the gain search scores candidates inside a
    ``try`` it reported every one of them as ``-inf`` and tuned nothing, while
    ``scripts/record_baselines.py`` could not have recorded the environment.
    """
    from target_gym.runners.runners import _as_tuple

    env, params = spec.make_env(), spec.make_test_params()
    for attr in ("obs_value_index", "obs_target_index"):
        assert hasattr(env, attr), (
            f"{spec.name}: no {attr}. Nothing can roll this environment out "
            f"until it says which observation carries its tracked value and "
            f"which carries the setpoint."
        )

    obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
    obs = np.asarray(obs)
    value_idx = _as_tuple(env.obs_value_index)
    target_idx = _as_tuple(env.obs_target_index)
    assert len(value_idx) == len(target_idx), (
        f"{spec.name}: {len(value_idx)} tracked value(s) against "
        f"{len(target_idx)} target(s). Every tracked value needs its setpoint."
    )
    for i in (*value_idx, *target_idx):
        assert 0 <= i < obs.shape[-1], (
            f"{spec.name}: index {i} is outside an observation of "
            f"{obs.shape[-1]} elements."
        )
        assert np.isfinite(obs[i]), f"{spec.name}: observation {i} is not finite."
    # tracked_names labels a generated figure's axes.
    assert len(env.tracked_names) == len(value_idx), spec.name


def test_reset_starts_the_clock_at_zero(spec):
    env, params = spec.make_env(), spec.make_test_params()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    assert int(state.time) == 0


def test_reset_is_deterministic_given_a_seed(spec):
    """Same key must reproduce the same initial condition exactly."""
    env, params = spec.make_env(), spec.make_test_params()
    obs_a, _ = env.reset_env(jax.random.PRNGKey(7), params)
    obs_b, _ = env.reset_env(jax.random.PRNGKey(7), params)
    # The same program on the same input: equal bit for bit (TESTING.md A.7).
    np.testing.assert_array_equal(np.asarray(obs_a), np.asarray(obs_b))


def test_reset_varies_with_seed(spec):
    """Different seeds must give different episodes, or the task is degenerate."""
    obs = [
        spec.make_env().reset_env(jax.random.PRNGKey(s), spec.make_test_params())[0]
        for s in range(8)
    ]
    stacked = jnp.stack(obs)
    assert not jnp.allclose(stacked, stacked[0]), (
        "every seed produced an identical observation"
    )


# ---------------------------------------------------------------------------
# 2. Step contract
# ---------------------------------------------------------------------------


def test_step_env_returns_five_values_with_natural_termination_only(spec):
    """``step_env`` reports natural termination; gymnax owns truncation."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    out = env.step_env(key, state, _zero_action(env, params), params)
    assert len(out) == 5
    obs, new_state, reward, terminated, info = out
    assert obs.shape == env.observation_space(params).shape
    assert type(new_state) is type(state)
    assert jnp.asarray(terminated).dtype == jnp.bool_
    assert np.isfinite(float(reward))
    assert isinstance(info, dict)


def test_step_obs_and_info_describe_the_state_it_returned(spec):
    """``info["last_state"]`` is the only way to read a finished episode's
    state, since gymnax's ``step`` resets it (``base.finish_step``)."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    obs, new_state, _, _, info = env.step_env(
        key, state, _zero_action(env, params), params
    )
    assert jnp.allclose(obs, env.get_obs(new_state, params))
    assert type(info["last_state"]) is type(new_state)
    for reported, returned in zip(_leaves(info["last_state"]), _leaves(new_state)):
        np.testing.assert_array_equal(reported, returned)


def test_gymnax_step_returns_six_values(spec):
    """gymnax >= 1.0: (obs, state, reward, terminated, truncated, info)."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    out = env.step(key, state, _zero_action(env, params), params)
    assert len(out) == 6, f"expected 6-value step, got {len(out)}"
    *_, terminated, truncated, info = out
    assert jnp.asarray(terminated).dtype == jnp.bool_
    assert jnp.asarray(truncated).dtype == jnp.bool_
    assert "terminated" in info and "truncated" in info


def test_each_step_advances_the_clock_by_exactly_one(spec):
    """The clock counts agent decisions, whatever the plant does inside one:
    the reactor's limit once counted physics sub-steps, and its baselines read
    5x too low."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)
    previous = int(state.time)
    _step = jax.jit(env.step_env)
    for _ in range(5):
        _, state, _, terminated, _ = _step(key, state, action, params)
        assert int(state.time) == previous + 1
        previous = int(state.time)
        if bool(terminated):
            break


def test_a_trip_ends_the_episode_unless_continuing(spec):
    """``base.failure_kernel`` through each plant's own ``step_env``: a trip
    sets ``info["tripped"]`` and ``info["trip_cost"]`` in both modes, leaves
    ``terminated`` false in the default continuing mode and raises it with
    ``continuing=False``. A plant that restarts in place never ends."""
    env = spec.env_factory()  # a private instance: the cached one is shared
    env.is_terminated = lambda state, params: jnp.ones((), bool)
    p = spec.make_test_params()
    assert bool(p.continuing)
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, p)
    action = jnp.zeros(env.action_space(p).shape)
    in_place = bool(getattr(p, "restart_in_place", False))
    for params, ends in ((p, False), (p.replace(continuing=False), not in_place)):
        _, _, _, terminated, info = env.step_env(key, state, action, params)
        assert bool(info["tripped"])
        assert float(info["trip_cost"]) == pytest.approx(
            float(R.trip_cost(params)), rel=1e-6
        )
        assert bool(terminated) is ends, (spec.name, bool(params.continuing))


def test_truncation_fires_at_the_step_limit(spec):
    """``is_truncated`` must trigger once the clock reaches the limit."""
    env, params = spec.make_env(), spec.make_test_params()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    at_limit = state.replace(time=params.max_steps_in_episode)
    assert bool(env.is_truncated(at_limit, params))
    if params.max_steps_in_episode > 1:
        before = state.replace(time=params.max_steps_in_episode - 1)
        assert not bool(env.is_truncated(before, params))


def test_action_space_is_the_unit_box(spec):
    env, params = spec.make_env(), spec.make_test_params()
    space = env.action_space(params)
    assert np.all(np.asarray(space.low) == -1.0)
    assert np.all(np.asarray(space.high) == 1.0)


def test_action_space_sample_is_accepted(spec):
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = env.action_space(params).sample(jax.random.PRNGKey(1))
    _, new_state, reward, _, _ = env.step_env(key, state, action, params)
    assert np.isfinite(float(reward))
    assert all(np.all(np.isfinite(x)) for x in _leaves(new_state))


def test_an_action_past_the_box_acts_as_its_bound(spec):
    """Not every learner squashes: an unbounded Gaussian samples past the box,
    and the plant must not read that as a command it could never receive. The
    aircraft once did: a raw stick of 100 asked for 23.6 rad of elevator."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    bound = jnp.ones(env.action_space(params).shape)
    for sign in (-1.0, 1.0):
        obs_at, _, reward_at, _, _ = env.step_env(key, state, sign * bound, params)
        obs_past, _, reward_past, _, _ = env.step_env(
            key, state, 100.0 * sign * bound, params
        )
        assert jnp.allclose(obs_at, obs_past)
        assert jnp.isclose(reward_at, reward_past)


# gymnax's ``state_space`` is called by nothing in this library, so only this
# check keeps it honest. Ten aircraft tasks once raised or returned a placeholder.
def test_state_space_has_one_dimension_per_state_field(spec):
    env, params = spec.make_env(), spec.make_test_params()
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    assert env.state_space(params).shape == len(state.__dataclass_fields__)


def _left_where_it_was(state, new_state):
    ticked = state.replace(time=new_state.time)
    return all(
        np.array_equal(old, new)
        for old, new in zip(_leaves(ticked), _leaves(new_state))
    )


def test_every_integrator_family_steps_the_plant(spec):
    """Each family the constructor accepts gives a finite next state one tick
    on; a plant may refuse one (the compressor is RK4 only) at construction.
    A plant at rest under the zero action (the crane, holding still) shows
    nothing there, so it is stepped at the action space's high bound instead
    (amendment approved by the owner, 2026-12-08)."""
    shipped, params = spec.make_env(), spec.make_test_params()
    substeps = shipped.integration_method.rsplit("_", 1)[1]
    key = jax.random.PRNGKey(0)
    accepted = 0
    for family in ("euler", "rk2", "rk4"):
        try:
            env = type(shipped)(integration_method=f"{family}_{substeps}")
        except ValueError:
            continue
        accepted += 1
        _, state = env.reset_env(key, params)
        action = _zero_action(env, params)
        _, new_state, reward, _, _ = env.step_env(key, state, action, params)
        at_rest = _left_where_it_was(state, new_state)
        if at_rest:
            # The held action moves with any action, so the step is judged by
            # what the instruments read, noise-free.
            high = jnp.asarray(env.action_space(params).high, jnp.float32)
            quiet = params.replace(sensor_noise_scale=0.0)
            _, new_state, reward, _, _ = env.step_env(key, state, high, quiet)
        assert int(new_state.time) == int(state.time) + 1, family
        assert np.isfinite(float(reward)), family
        assert _state_is_finite(new_state), family
        if at_rest:
            moved = env.get_obs(new_state, quiet) != env.get_obs(state, quiet)
            assert bool(jnp.any(moved)), f"{family} left the plant where it was"
        else:
            assert not _left_where_it_was(state, new_state), (
                f"{family} left the state where it was"
            )
    assert accepted, f"{spec.name}: no integrator family was accepted"


def test_gymnasium_view_passes_its_api_checker(spec):
    """Gymnasium's own API check, the contract SB3 and other non-JAX libraries
    rely on. Rendering is checked by tests/test_wrapper.py."""
    check_env(tg.make_gymnasium(spec.name), skip_render_check=True)


# ---------------------------------------------------------------------------
# 3. Determinism and PRNG hygiene
# ---------------------------------------------------------------------------


def test_step_is_deterministic_given_key_state_and_action(spec):
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(3)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)
    obs_a, _, reward_a, _, _ = env.step_env(key, state, action, params)
    obs_b, _, reward_b, _, _ = env.step_env(key, state, action, params)
    np.testing.assert_array_equal(np.asarray(obs_a), np.asarray(obs_b))
    assert float(reward_a) == float(reward_b)


def _terminal_disturbances(spec, seeds, split_key, steps):
    """Disturbance values after ``steps`` for each seed, one key regime.

    The environment, its parameters and the compiled episode are built once and
    reused across every seed, and the episode runs on the device: stepping it
    from Python cost a host round trip per step.
    """
    env = spec.make_env()
    params = spec.make_test_params(**spec.disturbance_overrides)
    action = _zero_action(env, params)

    @jax.jit
    def terminal(key):
        _, state = env.reset_env(key, params)

        def step(carry):
            t, state, rolling, _ = carry
            if split_key:
                rolling, sub = jax.random.split(rolling)
            else:
                sub = key  # constant, as save_video passes it
            _, state, _, terminated, _ = env.step_env(sub, state, action, params)
            return t + 1, state, rolling, terminated

        _, state, _, _ = jax.lax.while_loop(
            lambda c: (c[0] < steps) & ~c[3], step, (0, state, key, jnp.array(False))
        )
        return [getattr(state, f) for f in spec.disturbance_fields]

    # An array field (glass_furnace's walks) counts each component.
    return [
        [float(x) for v in terminal(jax.random.PRNGKey(seed)) for x in np.ravel(v)]
        for seed in seeds
    ]


def test_disturbance_magnitude_is_independent_of_key_splitting(spec):
    """A disturbance must not depend on whether the *caller* splits the key.

    A caller may drive ``step_env`` with the same key at every step:
    ``save_video`` does, the runners did before they moved onto
    ``benchmark.run_policy``, and so does gymnax's own ``Environment.step``
    when handed a constant key. An environment that draws its per-step noise
    directly from that key then redraws the *identical* innovation forever,
    collapsing a zero-mean process into a deterministic ramp toward
    ``innovation / (1 - rho)``. Randomness must instead be derived from the
    state, e.g. ``jax.random.fold_in(state.some_key, state.time)``.

    Comparing realised RMS under constant vs split keys is the general form of
    that check. A correct environment gives the same magnitude either way; a
    broken one inflates by roughly ``1 / (1 - rho)``.

    Note a monotonicity check is *not* sufficient: a fast-reverting process
    (the aircraft gusts, theta = 0.2) converges to a fixed point and plateaus,
    so its increments stop being monotone while the value is still wrong.
    """
    if not spec.disturbance_fields:
        pytest.skip(f"{spec.name} declares no stochastic disturbance")

    steps, seeds = 200, range(6)
    constant = np.array(_terminal_disturbances(spec, seeds, False, steps))
    split = np.array(_terminal_disturbances(spec, seeds, True, steps))
    rms_constant = float(np.sqrt((constant**2).mean()))
    rms_split = float(np.sqrt((split**2).mean()))

    if rms_split < 1e-9:
        pytest.skip(f"{spec.name} disturbance inactive under test params")

    assert rms_constant < 2.5 * rms_split, (
        f"{spec.name}{list(spec.disturbance_fields)}: RMS is {rms_constant:.3f} "
        f"with a constant key vs {rms_split:.3f} with split keys "
        f"({rms_constant / rms_split:.1f}x). The per-step noise is drawn from "
        "the passed key rather than derived from the state, so under the "
        "repo's own rollout helpers this disturbance is a deterministic offset "
        "rather than a zero-mean process."
    )


def test_a_task_that_declares_no_disturbance_does_not_read_its_step_keys(spec):
    """``disturbance_fields`` (registry.EnvSpec) is what puts a task under the
    two disturbance checks here, so a task that leaves it empty promises that
    its plant draws nothing as it runs. Two runs from one reset on different
    step keys then walk the same states, up to the first trip: a restart is a
    fresh draw of the plant and may differ. patrol, patrol_range_bearing and
    wake_surf drew gusts and declared none until 2026-11-23, which skipped
    both checks for them."""
    if spec.disturbance_fields:
        pytest.skip(f"{spec.name} declares its disturbance: checked above")
    env, params = spec.make_env(), spec.make_test_params()
    _, start = env.reset_env(jax.random.PRNGKey(0), params)
    action = _zero_action(env, params)

    @jax.jit
    def run(seed):
        def body(state, key):
            _, state, _, _, info = env.step_env(key, state, action, params)
            leaves = jax.tree_util.tree_leaves(state)
            return state, (leaves, info.get("tripped", jnp.bool_(False)))

        keys = jax.random.split(jax.random.PRNGKey(seed), 40)
        return jax.lax.scan(body, start, keys)[1]

    (one, tripped_one), (two, tripped_two) = run(1), run(2)
    tripped = np.asarray(tripped_one) | np.asarray(tripped_two)
    before = int(np.argmax(tripped)) if tripped.any() else len(tripped)
    assert before > 0, "tripped on the first step: nothing to compare"
    for a, b in zip(one, two):
        np.testing.assert_array_equal(np.asarray(a)[:before], np.asarray(b)[:before])


def test_distinct_keys_give_distinct_stochastic_trajectories(spec):
    """Where an env is stochastic, the key must actually influence the outcome."""
    if not spec.disturbance_fields:
        pytest.skip(f"{spec.name} declares no stochastic disturbance")
    env = spec.make_env()
    params = spec.make_test_params(**spec.disturbance_overrides)
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    action = _zero_action(env, params)

    finals = []
    for seed in (0, 1, 2):
        s, k = state, jax.random.PRNGKey(100 + seed)
        _step = jax.jit(env.step_env)
        for _ in range(20):
            k, sub = jax.random.split(k)
            _, s, _, terminated, _ = _step(sub, s, action, params)
            if bool(terminated):
                break
        fields = spec.disturbance_fields
        finals.append(tuple(float(x) for f in fields for x in np.ravel(getattr(s, f))))
    assert len(set(finals)) > 1, "PRNG key had no effect on the disturbance"


# ---------------------------------------------------------------------------
# 4. Numerical health
# ---------------------------------------------------------------------------


def test_full_episode_stays_finite(spec):
    """No NaN or Inf anywhere in state, obs or reward over a whole episode, at
    zero action or saturated at either limit. Saturation may trip the plant,
    but a trip is a restart, not a number that stops being one."""
    env, params = spec.make_env(), spec.make_test_params()
    shape = env.action_space(params).shape

    @jax.jit
    def episode(action, key):
        _, state = env.reset_env(key, params)

        def step(carry, _):
            state, key = carry
            key, sub = jax.random.split(key)
            obs, state, reward, _, _ = env.step_env(sub, state, action, params)
            finite = [
                jnp.all(jnp.isfinite(leaf))
                for leaf in jax.tree_util.tree_leaves((obs, state, reward))
                if jnp.issubdtype(leaf.dtype, jnp.floating)
            ]
            return (state, key), jnp.stack(finite).all()

        return jax.lax.scan(
            step, (state, key), None, length=int(params.max_steps_in_episode)
        )[1]

    for level in (-1.0, 0.0, 1.0):
        finite = np.asarray(episode(jnp.full(shape, level), jax.random.PRNGKey(0)))
        assert finite.all(), (
            f"{spec.name}: non-finite at step {int(np.argmin(finite))} under a "
            f"constant action of {level:+.0f}"
        )


def test_reward_is_finite_and_a_cost_over_an_episode(spec):
    """Version 2: every per-step reward is finite and non-positive (a cost);
    the failure charge is the only step that may exceed the envelope's cost."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)
    _step = jax.jit(env.step_env)
    for _ in range(120):
        key, sub = jax.random.split(key)
        _, state, reward, terminated, _ = _step(sub, state, action, params)
        assert np.isfinite(float(reward)) and float(reward) <= 0.0, float(reward)
        if bool(terminated):
            break


def test_a_step_never_costs_more_than_a_trip(spec):
    """The scored reward (version 2, docs/reward-shaping.md) is minus a step's
    cost. Assumed contract, from base.failure_kernel and the rule that tripping
    never pays: every step's cost is finite and non-negative, a trip step costs
    exactly the trip charge (``reward.trip_cost``: restart_steps x
    failure_cost), and a step inside the envelope never costs more than that
    charge, or tripping would pay at once. A task with no trip charge has no
    such bound: its steps are held finite and non-negative. 120 steps at the
    zero action, on the test params (audit tests-9; on 2026-12-26 the dearest
    step inside the envelope was 3.3e-5 of the charge, plane3d_circle's)."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)
    _step = jax.jit(env.step_env)
    costs = []
    for _ in range(120):
        key, sub = jax.random.split(key)
        _, state, reward, _, _ = _step(sub, state, action, params)
        costs.append(-float(reward))
    costs = np.asarray(costs)
    assert np.isfinite(costs).all() and (costs >= 0.0).all(), costs
    charge = float(R.trip_cost(params))
    if charge > 0.0:
        # float32 rounding of the charge itself: a trip step equals it.
        assert costs.max() <= charge * (1.0 + 1e-6), (costs.max(), charge)


# ---------------------------------------------------------------------------
# 5. JAX transform compatibility
# ---------------------------------------------------------------------------


def test_step_env_is_jittable(spec):
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)

    jitted = jax.jit(lambda k, s, a: env.step_env(k, s, a, params))
    obs_j, _, reward_j, _, _ = jitted(key, state, action)
    obs_e, _, reward_e, _, _ = env.step_env(key, state, action, params)
    # Float32 under jit reorders sums; an observation formed as a difference
    # of kilometre-scale positions (the racetrack's cross-track) can move by
    # an ulp of those positions, so the tolerance follows the vector's scale.
    scale = float(jnp.max(jnp.abs(obs_e)))
    assert jnp.allclose(obs_j, obs_e, atol=1e-4 + 1e-6 * scale)
    assert float(reward_j) == pytest.approx(float(reward_e), rel=1e-4, abs=1e-4)


#: The reward's vmap-against-single gap, where a task's cost amplifies float32
#: rounding past the default 1e-4 (owner, 2026-12-14): plane3d_circle's path cost
#: (d / e_floor_path)^2 reads d = |x - c| - R, a cancellation at R 8 to 12 km,
#: where float32's step in |x - c| is 2^-10 m. The two programs' states agree to
#: that step; two steps' disagreement at d up to e_floor_path, 3 m, move the cost
#: by at most 2 * 3 * (2 * 2^-10) / 3^2 = 1.3e-3 (seed 1: one step at d = 1.547 m,
#: 3.4e-4). Per step, so no episode length enters: each step recomputes it from
#: the state.
REWARD_VMAP_ATOL = {"plane3d_circle": 1.3e-3}


def test_env_is_vmappable_over_seeds(spec):
    """Batched rollout is the point of a JAX env: reset+step must vmap."""
    env, params = spec.make_env(), spec.make_test_params()
    n = 4
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    obs, states = jax.vmap(lambda k: env.reset_env(k, params))(keys)
    assert obs.shape[0] == n
    # One row per seed, and rows that differ, or the batch is one episode n times.
    assert not jnp.allclose(obs, obs[0])

    action = jnp.broadcast_to(
        _zero_action(env, params), (n,) + env.action_space(params).shape
    )
    obs2, states2, rewards, terminated, _ = jax.vmap(
        lambda k, s, a: env.step_env(k, s, a, params)
    )(keys, states, action)
    assert obs2.shape[0] == n
    assert all(leaf.shape[0] == n for leaf in _leaves((states, states2)))
    assert rewards.shape == (n,)
    assert np.all(np.isfinite(np.asarray(rewards)))
    assert jnp.asarray(terminated).shape == (n,)

    # Each row is that seed's own episode: the batch gives what one seed at a
    # time gives. Tolerances as in the jit test above, for the same reordering.
    one = jax.jit(lambda k, s, a: env.step_env(k, s, a, params))
    for i in range(n):
        state_i = jax.tree_util.tree_map(lambda leaf: leaf[i], states)
        obs_i, _, reward_i, terminated_i, _ = one(keys[i], state_i, action[i])
        scale = float(jnp.max(jnp.abs(obs_i)))
        np.testing.assert_allclose(
            obs2[i], obs_i, atol=1e-4 + 1e-6 * scale, err_msg=f"seed row {i}"
        )
        atol = REWARD_VMAP_ATOL.get(spec.name, 1e-4)
        assert float(rewards[i]) == pytest.approx(float(reward_i), rel=1e-4, abs=atol)
        assert bool(terminated[i]) == bool(terminated_i)


def test_env_runs_under_lax_scan(spec):
    """The env must compose with ``lax.scan``, which is how rollouts are done."""
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = _zero_action(env, params)

    def body(carry, _):
        s, k = carry
        k, sub = jax.random.split(k)
        _, s2, r, _, _ = env.step_env(sub, s, action, params)
        return (s2, k), r

    (last, _), rewards = jax.lax.scan(body, (state, key), None, length=10)
    assert rewards.shape == (10,)
    assert np.all(np.isfinite(np.asarray(rewards)))

    # The scanned rollout is the rollout: ten steps taken one call at a time,
    # on the same keys, cost the same. The jit tolerance per step, times ten
    # for the steps the reordering can compound over.
    one = jax.jit(lambda k, s: env.step_env(k, s, action, params))
    s, k = state, key
    for i in range(10):
        k, sub = jax.random.split(k)
        _, s, r, _, _ = one(sub, s)
        assert float(rewards[i]) == pytest.approx(float(r), rel=1e-3, abs=1e-3), i
    assert int(last.time) == int(s.time)


# ---------------------------------------------------------------------------
# 6. Baseline coverage
# ---------------------------------------------------------------------------


def test_baselines_are_present_or_documented(spec):
    """Every env ships PID + MPC, or explains in the registry why it does not.

    The README promises both for every environment. Where that is not yet true
    the gap must be explicit, so it stays visible instead of being discovered
    by a user.
    """
    if spec.has_pid and spec.has_mpc:
        return
    assert spec.baselines_note, (
        f"{spec.name} is missing a "
        f"{'PID' if not spec.has_pid else ''}"
        f"{' and ' if not spec.has_pid and not spec.has_mpc else ''}"
        f"{'MPC' if not spec.has_mpc else ''} baseline "
        "and has no baselines_note explaining why"
    )


def test_pid_baseline_produces_valid_actions(spec):
    if not spec.has_pid:
        pytest.skip(f"{spec.name}: {spec.baselines_note}")
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, params)
    pid = spec.make_pid()
    pid.reset()
    space = env.action_space(params)
    _step = jax.jit(env.step_env)
    for _ in range(10):
        action = jnp.asarray(pid(obs))
        assert np.all(np.isfinite(np.asarray(action)))
        assert action.shape == space.shape or action.size == int(
            np.prod(space.shape)
        ), f"PID emitted shape {action.shape}, env expects {space.shape}"
        obs, state, reward, terminated, _ = _step(key, state, action, params)
        assert np.isfinite(float(reward))
        if bool(terminated):
            break


def test_registry_matches_group_vocabulary(spec):
    assert spec.group in registry.GROUPS


# ---------------------------------------------------------------------------
# 7. Controller effectiveness
#
# The gap this section closes: ``test_pid_baseline_produces_valid_actions``
# checks that a PID emits finite, correctly-shaped actions -- and it passed a
# glass-furnace PID that was tracking *fuel percentage* as its temperature
# setpoint, because the observation vector gained fields and the controller's
# hardcoded indices did not follow. A controller can be entirely well-formed
# and still not control. These tests assert that it does.
# ---------------------------------------------------------------------------


# Envs and params are cached per spec. Building them fresh per episode forces
# JIT recompilation every time -- ``get_obs`` takes ``params`` as a *static*
# argname, so each new params instance is a new compilation unit, and the
# recompiles dominated this contract's runtime.
_EFFECTIVENESS_CACHE: dict[str, tuple] = {}


def _effectiveness_env(spec):
    """Cached (env, params, jitted_step) for the effectiveness contract.

    ``step_env`` is jitted once per environment. Unjitted, every call
    re-traces -- for the reactor that means re-tracing a 10-substep stiff
    integrator scan on each control step, which dominated the runtime.
    """
    if spec.name not in _EFFECTIVENESS_CACHE:
        env = spec.make_env()
        params = spec.make_test_params(**spec.effectiveness_overrides)
        step = jax.jit(lambda k, st, a: env.step_env(k, st, a, params))
        _EFFECTIVENESS_CACHE[spec.name] = (env, params, step)
    return _EFFECTIVENESS_CACHE[spec.name]


def _episode_return(spec, policy, seed, params=None):
    env, p, step = _effectiveness_env(spec)
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset_env(key, p)
    total = 0.0
    # Loop on the *clock*, as ``runners.rollout`` does, so the episode ends
    # exactly when the environment says it does.
    while int(state.time) < int(p.max_steps_in_episode):
        key, sub = jax.random.split(key)
        obs, state, reward, terminated, _ = step(sub, state, jnp.asarray(policy(obs)))
        total += float(reward)
        if bool(terminated):
            break
    return total


# Kept deliberately small: this contract runs one full episode per (policy,
# seed) pair across every registered environment, so the product dominates the
# slow suite's runtime. Three constants bracketing the action range and two
# seeds is enough to catch a controller that is not controlling -- the failure
# it exists to detect (a mis-indexed setpoint) is not a marginal one.
CONSTANT_ACTIONS = (-0.5, 0.0, 0.5)
EFFECTIVENESS_SEEDS = 2
# No extra episode cap: the scored configuration already sizes each episode to
# that environment's own dynamics. A flat cap is meaningless across envs whose
# characteristic times differ by orders of magnitude -- 150 steps is 25 min
# for the reactor, whose xenon transient runs for hours, so the PID had no time
# to demonstrate anything and lost to a constant.


#: Experts a plant change left behind, strict, so a retune removes the line.
#: None is left: the aircraft, formation and patrol experts marked here beat
#: every constant on the large tier of 2026-12-02.
STALE_EXPERTS: dict[str, str] = {}


@pytest.mark.large
def test_pid_outperforms_the_best_constant_action(spec, request):
    """The shipped PID must beat every open-loop constant action.

    A deliberately weak bar -- a constant action is the most trivial policy
    there is -- but it is exactly the bar a mis-wired controller fails, and it
    needs no per-environment threshold, so every environment inherits it.
    """
    if not spec.has_pid:
        pytest.skip(f"{spec.name}: {spec.baselines_note}")
    if spec.name in STALE_EXPERTS:
        request.applymarker(
            pytest.mark.xfail(strict=True, reason=STALE_EXPERTS[spec.name])
        )

    env, eff_params, _ = _effectiveness_env(spec)
    action_shape = env.action_space(eff_params).shape

    pid = spec.make_pid()
    pid_returns = []
    for seed in range(EFFECTIVENESS_SEEDS):
        pid.reset()
        pid_returns.append(_episode_return(spec, lambda o: pid(o), seed))
    pid_mean = float(np.mean(pid_returns))

    best_constant, best_value = -np.inf, None
    for c in CONSTANT_ACTIONS:
        mean = float(
            np.mean(
                [
                    _episode_return(
                        spec, lambda o, c=c: jnp.full(action_shape, c), seed
                    )
                    for seed in range(EFFECTIVENESS_SEEDS)
                ]
            )
        )
        if mean > best_constant:
            best_constant, best_value = mean, c

    assert pid_mean > best_constant, (
        f"{spec.name}: PID scores {pid_mean:.2f}, worse than holding a constant "
        f"action of {best_value:+.1f} ({best_constant:.2f}). The controller is "
        "well-formed but not controlling -- check that its observation indices "
        "still match the environment's get_obs layout."
    )


@pytest.mark.large
def test_pid_is_deterministic_across_resets(spec):
    """Resetting the controller must reproduce the run exactly.

    A stateful controller that leaks integrator state between episodes makes
    every benchmark number order-dependent.
    """
    if not spec.has_pid:
        pytest.skip(f"{spec.name}: {spec.baselines_note}")
    pid = spec.make_pid()
    pid.reset()
    first = _episode_return(spec, lambda o: pid(o), 0)
    pid.reset()
    second = _episode_return(spec, lambda o: pid(o), 0)
    assert first == pytest.approx(second, rel=1e-5, abs=1e-5)


# ---------------------------------------------------------------------------
# The model must stay physical wherever an optimiser can drive it
# ---------------------------------------------------------------------------

# Attitude *rates*, not attitude. "alpha" is deliberately absent from the angle
# list: it is angle of attack on the aircraft but residual calcination extent on
# the cement kiln, where it is a fraction in [0, 1] and an array.
ANGLE_RATE_FIELDS = ("theta_dot", "phi_dot", "psi_dot")

# Half a rotation per second. No transport aircraft sustains this, and no
# process plant has an attitude at all, so exceeding it means the state is
# running away rather than manoeuvring.
MAX_RATE_DEG_S = 180.0


def test_attitude_rates_stay_bounded_under_extreme_actions(spec):
    """A state that runs away means the model has no damping for that axis.

    This began as a check on the *angle*, which was wrong: held at full nose-up
    elevator an aircraft loops, and a looping aircraft accumulates pitch angle
    forever with a perfectly bounded rate. The measurement showed it plainly --
    7 to 14 deg/s of pitch rate while altitude cycled between 3000 and 5400 m.
    That is a manoeuvre, not a divergence.

    The rate is the quantity that distinguishes them, and it is the one the
    original defect broke: with a separated wing producing no drag and no
    damping, pitch rate reached 270 deg/s and was still climbing.

    The contract is stated over the reachable state space rather than the design
    point, because a benchmark is where that distinction bites: an optimiser
    goes looking for the corner nobody modelled.
    """
    env = spec.make_env()
    params = spec.make_test_params()
    probe = env.reset_env(jax.random.PRNGKey(0), params)[1]
    fields = [
        f
        for f in ANGLE_RATE_FIELDS
        if hasattr(probe, f) and np.ndim(np.asarray(getattr(probe, f))) == 0
    ]
    if not fields:
        pytest.skip(f"{spec.name} has no scalar attitude rate")

    space = env.action_space(params)
    shape = space.shape or (1,)
    low = np.broadcast_to(np.asarray(space.low, float), shape)
    high = np.broadcast_to(np.asarray(space.high, float), shape)
    step = jax.jit(env.step_env)

    worst, where = 0.0, None
    for frac in (0.0, 1.0):
        action = jnp.asarray(low + frac * (high - low))
        key = jax.random.PRNGKey(0)
        _, state = env.reset_env(key, params)
        for _ in range(int(params.max_steps_in_episode)):
            _, state, _, terminated, _ = step(key, state, action, params)
            for f in fields:
                rate = abs(np.rad2deg(float(getattr(state, f))))
                if rate > worst:
                    worst, where = rate, f
            if bool(terminated):
                break

    assert worst < MAX_RATE_DEG_S, (
        f"{spec.name}: {where} reached {worst:.0f} deg/s under extreme actions. "
        "A rate that large is a state running away, not a manoeuvre -- the axis "
        "has no damping."
    )


# ---------------------------------------------------------------------------
# 7. Model review checks
#
# Promoted from docs/model-review-checklist.md, which was a page of prose and a
# set of scratch scripts. Each check below found something real once, and each
# is cheap enough to keep. The allowlists exist so that a check reports *new*
# defects rather than re-reporting the known-benign findings every run -- and
# so that adding an entry to one is a deliberate act with a reason attached.
# ---------------------------------------------------------------------------


# Check 3. Fields written into state and never read back. All four are records
# of a commanded or diagnostic quantity: the local variable of that name carries
# the value into the dynamics, and the state field only reports it.
KNOWN_WRITE_ONLY_STATE_FIELDS = {
    ("HVACState", "T_surface"),
    ("HVACState", "Q_command"),
    ("GlassFurnaceState", "T_stack"),
    ("WindTurbineState", "torque_cmd"),
}


def test_no_new_write_only_state_fields():
    """Check 3: a field written but never read hides a disagreement.

    ``state.m`` was once set to 92 588 kg, above the aircraft's maximum takeoff
    weight, while the dynamics integrated ``initial_mass`` directly. Nothing
    read the field, so a 20-tonne error sat there until fuel burn made mass
    load-bearing.
    """
    import ast
    import pathlib
    import re

    src = pathlib.Path("src/target_gym")
    texts = {f: f.read_text() for f in sorted(src.rglob("*.py"))}
    everything = "\n".join(texts.values())

    found = set()
    for path, text in texts.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:  # pragma: no cover - not expected
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ClassDef) and node.name.endswith("State")):
                continue
            for item in node.body:
                if not (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                ):
                    continue
                name = item.target.id
                if not re.search(rf"\.{re.escape(name)}\b", everything):
                    found.add((node.name, name))

    new = found - KNOWN_WRITE_ONLY_STATE_FIELDS
    assert not new, (
        f"state fields written but never read: {sorted(new)}. Either the "
        "dynamics meant to use one and do not, or it is a diagnostic record -- "
        "read it before adding it to KNOWN_WRITE_ONLY_STATE_FIELDS."
    )


# Check 4. Tuple unpacks that discard a component. The two dynamics discard
# position coordinates the equations of motion genuinely do not depend on. The
# three oracles' steps discard the target from their task data: no plant depends
# on its target, and the cost reads it from ``task[0]`` itself. The reactor's
# reactivity reads four of its slow states; ``_slow_rates`` takes all six.
# hvac's oracle prices the lost work P(edge) - P(edge -+ d) by the performance
# curve's Taylor terms at each edge, and the curve's constant cancels in that
# difference. The planner's-rows tests in tests/hvac/test_hvac_observing_mpc.py
# check the terms against the whole curve, constant included. glass_furnace's
# particle filter carries its PRNG key, not env state, which the weighted mean
# and the shown draw (with a key of its own) do not need (owner, 2026-12-14).
KNOWN_DISCARDED_UNPACKS = {
    ("hvac/oracle.py", "c1, c2, c3, _ = PERFORMANCE_CURVE"),
    ("plane/dynamics.py", "_, z, theta = positions"),
    ("plane/env.py", "_, z, theta = positions"),
    ("plane/oracle.py", "_, z, theta = positions"),
    ("plane3d/dynamics.py", "_, _, z, theta, phi = positions"),
    ("plane3d/env.py", "_, _, z, theta, phi = positions"),
    ("energy/wind_turbine/oracle.py", "_, v_mean, v_turb, now, gust_t0, _ = task"),
    ("compressor_surge/oracle.py", "_, demand, clock, drift, ramp, shift = task"),
    ("reactor/env.py", "T_f, T_h, T_c, _, _, Xe = slow"),
    ("glass_furnace/oracle.py", "states, logw, _ = carry"),
}


def test_no_state_component_is_silently_discarded():
    """Check 4: ``x_dot, z_dot, _ = velocities`` threw away the pitch rate.

    That one line is why the aircraft had no pitch damping and a departed
    airframe tumbled indefinitely.
    """
    import pathlib
    import re

    src = pathlib.Path("src/target_gym")
    found = set()
    for path in sorted(src.rglob("*.py")):
        rel = str(path.relative_to(src))
        for line in path.read_text().splitlines():
            m = re.match(r"\s*([\w\s,]+)=\s*([\w\.\[\]]+)\s*$", line)
            if not m:
                continue
            lhs = [x.strip() for x in m.group(1).split(",")]
            if len(lhs) >= 2 and "_" in lhs:
                found.add((rel, line.strip()))

    new = found - KNOWN_DISCARDED_UNPACKS
    assert not new, (
        f"tuple unpacks discarding a component: {sorted(new)}. Confirm the "
        "physics genuinely does not depend on it before allowlisting."
    )


@pytest.mark.large
def test_actuator_can_move_the_tracked_variable(spec):
    """Check 8: an actuator whose authority was written down, not derived.

    The aileron moment once applied the wing's lift-curve slope to the control
    deflection, rolling the aircraft at 84 deg/s against a transport's 25-30.
    The plant-agnostic form is weaker but catches the opposite failure: an
    actuator that cannot move its own tracked variable is decorative, and every
    score against it measures the initial condition.
    """
    from target_gym.runners.runners import _as_tuple

    env, params = spec.make_env(), spec.make_test_params()
    idx = list(_as_tuple(env.obs_value_index))
    space = env.action_space(params)
    shape = space.shape or (1,)
    low = np.broadcast_to(np.asarray(space.low, float), shape)
    high = np.broadcast_to(np.asarray(space.high, float), shape)
    step = jax.jit(env.step_env)

    excursion = 0.0
    for action in (jnp.asarray(low), jnp.asarray(high)):
        key = jax.random.PRNGKey(0)
        obs, state = env.reset_env(key, params)
        start = np.asarray(obs)[idx]
        for _ in range(min(int(params.max_steps_in_episode), 400)):
            key, sub = jax.random.split(key)
            obs, state, _, terminated, _ = step(sub, state, action, params)
            excursion = max(
                excursion, float(np.abs(np.asarray(obs)[idx] - start).max())
            )
            if bool(terminated):
                break

    assert excursion > 0.0, (
        f"{spec.name}: full actuator travel in both directions never moved the "
        "tracked variable. The actuator has no authority over the thing the "
        "environment scores."
    )


# Environments whose terminal guard cannot fire, and why that is known rather
# than suspected. A guard that can never trip is harmless as defence and
# actively misleading as documentation -- it reads as a failure mode the plant
# has, and it makes ``mpc_terminated_early`` a structural zero rather than an
# earned one. The four-tank's PHYSICS.md already records its dead ``h_max`` in
# this spirit; this pins the rest so none of them can silently become reachable
# after a parameter change without somebody noticing it had not been.
KNOWN_UNREACHABLE_TERMINALS = {
    "first_order": (
        "x is first-order toward K*u, which the action bounds cap at +/-2, "
        "from a start inside +/-0.5, so |x| never approaches the +/-3 trip"
    ),
}


def test_unreachable_terminals_are_still_unreachable(spec):
    """Check 8: a guard that cannot fire must be known not to fire.

    Only the listed environments are asserted unreachable. Everything else is
    left alone: most trips here are reachable and several are the point of the
    task.
    """
    reason = KNOWN_UNREACHABLE_TERMINALS.get(spec.name)
    if reason is None:
        pytest.skip(f"{spec.name} is not claimed unreachable")

    env = spec.make_env()
    params = spec.make_test_params()
    space = env.action_space(params)
    shape = space.shape or (1,)
    low = np.broadcast_to(np.asarray(space.low, float), shape)
    high = np.broadcast_to(np.asarray(space.high, float), shape)
    step = jax.jit(env.step_env)

    for frac in (0.0, 0.5, 1.0):
        action = jnp.asarray(low + frac * (high - low))
        key = jax.random.PRNGKey(0)
        _, state = env.reset_env(key, params)
        for _ in range(int(params.max_steps_in_episode)):
            _, state, _, terminated, _ = step(key, state, action, params)
            assert not bool(terminated), (
                f"{spec.name}: terminated under a constant action, but is "
                f"listed as unreachable because {reason}. Either the guard is "
                "now live and the entry should go, or something moved."
            )


def test_plant_does_not_accelerate_without_input(spec):
    """Check 7: can the energy budget be bounded from outside?

    Energy may only enter through the actuator, so with the actuator at zero
    nothing may grow without bound. Growth alone proves nothing -- position
    grows because an aircraft flies forward, and cumulative fade grows because
    it counts -- so what is asserted is that growth does not *accelerate*: the
    mean increment over the last fifth of an unforced run against the first.
    An integrator holds near 1; an unstable mode runs away.

    A disturbance supplies energy too, so the spec's ``noise_fields`` are
    zeroed: a turbulence zone that opens late in the run (``plane3d_heading``'s
    from 309 s) otherwise reads as the plant accelerating, 22x on its load
    factor, against 0.001x in still air.
    """
    env = spec.make_env()
    params = spec.make_test_params()
    params = params.replace(**{f: 0.0 for f in spec.noise_fields})
    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, params)
    fields = [
        f
        for f in state.__dataclass_fields__
        if f != "time"
        and np.ndim(getattr(state, f, None)) == 0
        and np.issubdtype(np.asarray(getattr(state, f)).dtype, np.floating)
    ]
    if not fields:
        pytest.skip(f"{spec.name} has no scalar float state")

    step = jax.jit(env.step_env)
    action = _zero_action(env, params)
    traj = [np.array([float(getattr(state, f)) for f in fields])]
    for _ in range(min(int(params.max_steps_in_episode), 600)):
        key, sub = jax.random.split(key)
        _, state, _, terminated, info = step(sub, state, action, params)
        # A trip restarts the plant from a fresh draw under the continuing
        # default; that jump is a reset, not growth, so the run ends there.
        if bool(info["tripped"]):
            break
        traj.append(np.array([float(getattr(state, f)) for f in fields]))
        if bool(terminated):
            break

    tr = np.stack(traj)
    assert np.isfinite(tr).all(), f"{spec.name}: non-finite state under zero input"
    if spec.name in KNOWN_OPEN_LOOP_UNSTABLE:
        pytest.skip(
            f"{spec.name}: open-loop unstable by design; "
            f"{KNOWN_OPEN_LOOP_UNSTABLE[spec.name]}"
        )
    if len(tr) < 10:
        pytest.skip(f"{spec.name} terminates too early to measure a trend")

    inc = np.abs(np.diff(tr, axis=0))
    fifth = max(len(inc) // 5, 1)
    early = inc[:fifth].mean(axis=0)
    late = inc[-fifth:].mean(axis=0)

    # Only fields that actually move are measurable. The floor has to scale
    # with the field, because JAX computes in float32 and a stationary field
    # still jitters in its last bits: ``plane3d_figure8`` flies wings level
    # under zero input, so its heading is constant at 1.4296085 rad, and the
    # increments are 1e-9 early against 1.5e-8 late -- both far below the
    # 1.7e-7 that is one float32 ULP at that magnitude. An absolute 1e-12 floor
    # admitted that as a 15x acceleration and failed the check on round-off.
    noise = 32.0 * np.finfo(np.float32).eps * np.maximum(np.abs(tr).mean(axis=0), 1.0)
    measurable = early > np.maximum(noise, 1e-12)
    ratio = np.where(measurable, late / np.maximum(early, 1e-12), 0.0)
    j = int(np.argmax(ratio))

    assert ratio[j] < ACCELERATION_LIMIT, (
        f"{spec.name}: {fields[j]} grows {ratio[j]:.1f}x faster at the end of an "
        "unforced run than at the start. With the actuator at zero nothing is "
        "supplying it, so the plant is producing it."
    )


# Measured worst over the eighteen tasks registered when this limit was set:
# the glass furnace's T_work at 3.25x over 3000 unforced steps. 8x leaves room
# for the shorter run used here without admitting a genuinely unstable mode.
ACCELERATION_LIMIT = 8.0

# Check 7. Plants whose unforced mode grows by design, with the measured growth
# rate and the test in the plant's own suite that asserts it. This check cannot
# score them: a trip restarts the plant (base.failure_kernel), so the unforced
# run becomes a runaway-and-restart sawtooth whose ratio depends on where the
# restarts fall.
KNOWN_OPEN_LOOP_UNSTABLE: dict[str, str] = {
    "unstable_cstr": (
        "a saddle at every target: lambda+ 1.39 to 3.16 /min (43 to 19 s), "
        "derived and asserted from the Jacobian by tests/pc_gym/unstable_cstr/"
        "test_unstable_cstr_physics.py::test_every_target_is_a_saddle and, by "
        "stepping the env, test_unstable_cstr_env.py::"
        "test_unforced_error_grows_at_the_saddle_rate"
    ),
    "reactor": (
        "an uncontrolled axial xenon transient (owner, 2026-11-27): at baseload, "
        "its default, the unforced axial offset drifts from the reset's xenon "
        "tilt, and over 600 steps the iodine estimate I_hat's increments grow "
        "28x and the offset clock ao_far's 72x, against 2.8x and 0 on edf_daily, "
        "whose early load ramp hid it; the release plan's 0.10.0 realism batch "
        "reviews axial damping across the fuel cycle"
    ),
}


# Check 5. Environments with a known seam that survives refinement, and what it
# is. Everything else must join smoothly.
KNOWN_SEAMS = {
    "plane": "shock-stall model near 308 m/s, outside the reachable envelope",
    # The same aircraft, flying a moving setpoint: same plant, same seam.
    "plane_steps": "shock-stall model near 308 m/s, unreachable (same plant as plane)",
    "plane_sine": "shock-stall model near 308 m/s, unreachable (same plant as plane)",
    "plane_energy": "shock-stall model near 308 m/s, unreachable (same plant as plane)",
    "plane3d_racetrack": "shock-stall model near 308 m/s, unreachable (same airframe)",
    "plane3d_heading": "shock-stall model near 308 m/s, unreachable",
    "plane3d_circle": "shock-stall model near 308 m/s, unreachable",
    "plane3d_figure8": "shock-stall model near 308 m/s, unreachable",
    "battery": "state-of-charge-dependent power limit binding near soc 0.115",
    "reactor": "fuel-temperature feedback near 718 K",
    "glass_furnace": "advance_blanket: mass floored at 0 -- the blanket running out",
    # Not a seam: established operation sits on the map's 10 % control line,
    # where the machine's fade to its own surge line ends (``on_the_map``), so
    # d m_c / d line_shift there is float32 noise of about 1e-8 either side,
    # which the jump ratio reads as 1.0 (2026-11-24 diagnosis).
    "compressor_surge": "line_shift -> m_c at the established point, the end of "
    "the map's fade: float32 noise, not a join",
    # v_mean -> x_tower, jump 1.00 at a mean wind of 4.58 m/s from the reset's
    # 13.1, the rotor still at rated speed and pitched for 13 m/s: the effective
    # tip-speed ratio passes 14.5, where ROSCO's tables end (owner, 2026-11-29).
    "wind_turbine": "Cp/Ct table held flat past tip-speed ratio 14.5, unreachable "
    "above rated",
}
SEAM_LIMIT = 0.5


@pytest.mark.large
def test_regimes_join_smoothly(spec):
    """Check 5: do the regimes join?

    Past the stall the aircraft collapsed lift, and because drag was
    ``cd0 + k*CL**2`` it collapsed drag with it, so a separated wing had *less*
    drag than in cruise.

    Sampling cannot test this: comparing the largest step to the typical step
    flags any function whose derivative grows, which ranks Arrhenius above every
    real seam. These dynamics are differentiable, so compare the two one-sided
    Jacobians of a single step instead --

        jump = |J(x+eps) - J(x-eps)| / (|J(x+eps)| + |J(x-eps)|)

    -- which goes to zero for any smooth function however steep, and holds
    across a kink. Both sides must be active: where one Jacobian is exactly zero
    the ratio is 1 by construction, and that is a saturation, not two physical
    descriptions failing to join.
    """
    env, params = spec.make_env(), spec.make_test_params()
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    fields = [
        f
        for f in state.__dataclass_fields__
        if f != "time"
        and np.ndim(getattr(state, f, None)) == 0
        and np.issubdtype(np.asarray(getattr(state, f)).dtype, np.floating)
    ]
    if not fields:
        pytest.skip(f"{spec.name} has no scalar float state")
    action = _zero_action(env, params)

    worst, where = 0.0, None
    for f in fields:
        base = float(getattr(state, f))
        span = abs(base) if abs(base) > 1e-6 else 1.0
        xs = jnp.linspace(base - 0.75 * span, base + 0.75 * span, 121)
        eps = 1e-3 * span

        def one(x, _f=f):
            s = state.replace(**{_f: x})
            _, s2, _, _, _ = env.step_env(key, s, action, params)
            return jnp.stack([getattr(s2, g) for g in fields])

        try:
            jac = jax.jit(jax.vmap(jax.jacfwd(one)))
            Jm, Jp = jac(xs - eps), jac(xs + eps)
        except Exception:  # pragma: no cover - a plant that will not linearise
            continue
        num, den = jnp.abs(Jp - Jm), jnp.abs(Jp) + jnp.abs(Jm)
        peak = jnp.max(den, axis=0, keepdims=True)
        both = jnp.minimum(jnp.abs(Jp), jnp.abs(Jm)) > 0.05 * jnp.maximum(peak, 1e-30)
        jump = np.nan_to_num(
            np.asarray(jnp.where(both & (den > 0), num / jnp.maximum(den, 1e-30), 0.0))
        )
        if jump.size and jump.max() > worst:
            worst = float(jump.max())
            k = int(np.argmax(jump.max(axis=0)))
            where = f"{f} -> {fields[k]}"

    if spec.name in KNOWN_SEAMS:
        pytest.skip(f"{spec.name}: known seam -- {KNOWN_SEAMS[spec.name]}")
    assert worst < SEAM_LIMIT, (
        f"{spec.name}: the dynamics have a seam at {where} (jump {worst:.2f}). "
        "Two descriptions of this plant meet there and do not join. A rapid "
        "transition is fine; a discontinuous derivative is a modelling error "
        "unless it is a physical limit -- document it in KNOWN_SEAMS if so."
    )
