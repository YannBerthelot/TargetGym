"""``target_gym.autoreset.step``: gymnax's ``step``, its auto-reset run only
when an episode ends.

Contract, from gymnax's ``Environment.step`` (gymnax 1.0, which the package requires),
which it replaces:

- it splits ``key`` into a step key and a reset key, steps with ``step_env``,
  and returns ``(obs, state, reward, terminated, truncated, info)``, with
  ``terminated``, ``truncated`` and ``final_observation`` (the step's own
  observation) added to ``info``;
- where the episode ended (``terminated`` or ``is_truncated``), ``obs`` and
  ``state`` are ``reset_env``'s on the reset key; elsewhere ``step_env``'s;
- this holds unbatched, under ``vmap`` (with the key, the state or the params
  batched or not) and under nested ``vmap``, and it can be differentiated;
- the performance contract, the reason it exists: under ``vmap``, on a step
  where no episode of the batch ended, ``reset_env`` does not run.

The comparison with gymnax's own ``step`` on every registered task is in
``test_autoreset_matches_gymnax_on_every_task`` (medium).
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import environment, spaces

from target_gym import autoreset

RESETS = []


@struct.dataclass
class _State(environment.EnvState):
    x: jax.Array
    time: int


@struct.dataclass
class _Params(environment.EnvParams):
    limit: float = 3.0
    max_steps_in_episode: int = 4


class _Counter(environment.Environment):
    """``x`` grows by the action; the episode ends past ``limit`` or after
    ``max_steps_in_episode`` steps. Every executed reset is counted."""

    @property
    def default_params(self):
        return _Params()

    def step_env(self, key, state, action, params):
        x = state.x + action
        state = _State(x=x, time=state.time + 1)
        return x[None], state, -x, x > params.limit, {"x": x}

    def reset_env(self, key, params):
        jax.debug.callback(lambda: RESETS.append(1))
        x = jax.random.uniform(key)
        return x[None], _State(x=x, time=0)

    def action_space(self, params=None):
        return spaces.Box(-1.0, 2.0, ())

    def step(self, key, state, action, params=None):
        return autoreset.step(self, key, state, action, params)


ENV = _Counter()
PARAMS = ENV.default_params


def _batch(n=3, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    _, state = jax.vmap(ENV.reset_env, in_axes=(0, None))(keys, PARAMS)
    return keys, state


def test_where_no_episode_ends_the_step_is_step_envs():
    key = jax.random.PRNGKey(1)
    state = _State(x=jnp.float32(0.5), time=0)
    obs, new, reward, terminated, truncated, info = jax.jit(ENV.step)(
        key, state, jnp.float32(1.0), PARAMS
    )
    # 0.5 + 1.0, hand-computed; the limit is 3 and the episode 4 steps long.
    assert float(new.x) == 1.5 and int(new.time) == 1
    np.testing.assert_array_equal(obs, [1.5])
    assert float(reward) == -1.5
    assert not bool(terminated) and not bool(truncated)
    np.testing.assert_array_equal(info["final_observation"], [1.5])
    assert not bool(info["terminated"]) and not bool(info["truncated"])


def test_where_an_episode_ends_the_state_is_the_reset_on_the_reset_key():
    key = jax.random.PRNGKey(1)
    state = _State(x=jnp.float32(2.5), time=0)
    obs, new, reward, terminated, _, info = jax.jit(ENV.step)(
        key, state, jnp.float32(1.0), PARAMS
    )
    # gymnax: key_step, key_reset = split(key); the reset draws on key_reset.
    want = float(jax.random.uniform(jax.random.split(key)[1]))
    assert float(new.x) == want and int(new.time) == 0
    np.testing.assert_array_equal(obs, [want])
    assert bool(terminated)
    np.testing.assert_array_equal(info["final_observation"], [3.5])  # 2.5 + 1.0
    assert float(reward) == -3.5


def test_truncation_resets_too():
    state = _State(x=jnp.float32(0.0), time=3)  # the 4th step ends the episode
    _, new, _, terminated, truncated, _ = jax.jit(ENV.step)(
        jax.random.PRNGKey(2), state, jnp.float32(0.0), PARAMS
    )
    assert bool(truncated) and not bool(terminated)
    assert int(new.time) == 0


@pytest.mark.parametrize(
    "in_axes",
    [(0, 0, 0, None), (None, 0, 0, None), (0, 0, 0, 0)],
    ids=["batched-key", "one-key", "batched-params"],
)
def test_batched_steps_reset_exactly_the_episodes_that_ended(in_axes):
    """Of three environments only the second ends (2.5 + 1.0 > 3): it holds
    its reset, the others their step, as one environment at a time would."""
    keys, _ = _batch()
    state = _State(x=jnp.array([0.0, 2.5, 1.0]), time=jnp.array([0, 0, 0]))
    action = jnp.array([1.0, 1.0, 1.0])
    params = PARAMS
    if in_axes[3] == 0:
        params = jax.tree.map(lambda v: jnp.full((3,), v), PARAMS)
    key_arg = keys if in_axes[0] == 0 else keys[0]
    obs, new, *_ = jax.jit(jax.vmap(ENV.step, in_axes=in_axes))(
        key_arg, state, action, params
    )
    one_key = [key_arg[i] if in_axes[0] == 0 else key_arg for i in range(3)]
    reset_x = float(jax.random.uniform(jax.random.split(one_key[1])[1]))
    np.testing.assert_array_equal(new.x, np.float32([1.0, reset_x, 2.0]))
    np.testing.assert_array_equal(new.time, [1, 0, 1])
    np.testing.assert_array_equal(obs[:, 0], new.x)


def test_nested_vmap_resets_exactly_the_episodes_that_ended():
    keys = jax.random.split(jax.random.PRNGKey(3), 4).reshape(2, 2, -1)
    state = _State(x=jnp.array([[0.0, 2.5], [2.9, 0.1]]), time=jnp.zeros((2, 2), int))
    action = jnp.ones((2, 2))
    step = jax.vmap(
        jax.vmap(ENV.step, in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, None)
    )
    _, new, _, terminated, *_ = jax.jit(step)(keys, state, action, PARAMS)
    np.testing.assert_array_equal(terminated, [[False, True], [True, False]])
    np.testing.assert_array_equal(new.time, [[1, 0], [0, 1]])
    for i, j in [(0, 1), (1, 0)]:
        want = jax.random.uniform(jax.random.split(keys[i, j])[1])
        assert float(new.x[i, j]) == float(want)
    np.testing.assert_array_equal(
        np.asarray(new.x)[[0, 1], [0, 1]], np.float32([1.0, 1.1])
    )


def test_under_vmap_the_reset_runs_only_on_a_step_where_an_episode_ends():
    """Three steps of three environments; only the third step ends an episode
    (every episode is 4 steps long and starts at time 1). ``reset_env`` runs on
    that step alone: once, for the batch, not on the first two."""
    keys, _ = _batch()
    state = _State(x=jnp.zeros(3), time=jnp.ones(3, int))
    step = jax.jit(jax.vmap(ENV.step, in_axes=(0, 0, 0, None)))
    RESETS.clear()
    for t in range(2):
        _, state, *_ = step(keys, state, jnp.zeros(3), PARAMS)
        jax.effects_barrier()
    assert RESETS == [], "reset_env ran on a step where no episode ended"
    _, state, *_ = step(keys, state, jnp.zeros(3), PARAMS)
    jax.effects_barrier()
    assert RESETS, "reset_env did not run on the step that ended the episodes"
    np.testing.assert_array_equal(state.time, [0, 0, 0])


def test_the_step_can_be_differentiated_through_the_action():
    """d reward / d action = -1 where the episode goes on (reward = -(x + a))."""
    keys, _ = _batch()
    state = _State(x=jnp.array([0.0, 0.5, 1.0]), time=jnp.zeros(3, int))

    def total(a):
        out = jax.vmap(ENV.step, in_axes=(0, 0, 0, None))(keys, state, a, PARAMS)
        return jnp.sum(out[2])

    np.testing.assert_array_equal(jax.grad(total)(jnp.zeros(3)), [-1.0, -1.0, -1.0])


# --- every registered task -----------------------------------------------------

_COMPARE = r"""
import sys
import jax, jax.numpy as jnp, numpy as np
from gymnax.environments.environment import Environment
from target_gym import autoreset
from target_gym.registry import all_specs

def rollout(stepper, env, params, traced, steps=12, batch=4):
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(3), 3)
    _, s = jax.vmap(env.reset_env, in_axes=(0, None))(jax.random.split(k0, batch), params)
    space = env.action_space(params)
    keys = jax.random.split(k1, steps * batch).reshape(steps, batch, -1)
    acts = jax.random.uniform(k2, (steps, batch) + tuple(space.shape),
                              minval=space.low, maxval=space.high)
    def run(s, keys, acts, p):
        f = jax.vmap(lambda k, s, a: stepper(k, s, a, p))
        def body(s, xs):
            out = f(xs[0], s, xs[1])
            return out[1], out
        return jax.lax.scan(body, s, (keys, acts))
    if traced:
        return jax.jit(run)(s, keys, acts, params)
    return jax.jit(lambda s, k, a: run(s, k, a, params))(s, keys, acts)

differ = []
for spec in [s for s in all_specs() if s.name == sys.argv[1]]:
    env = spec.make_env()
    # Episodes of 5 steps, so the 12-step rollout resets every environment twice.
    params = spec.make_test_params(max_steps_in_episode=5)
    for traced in (True, False):
        ref = rollout(lambda k, s, a, p: Environment.step(env, k, s, a, p), env, params, traced)
        new = rollout(lambda k, s, a, p: autoreset.step(env, k, s, a, p), env, params, traced)
        pairs = [(np.asarray(a), np.asarray(b))
                 for a, b in zip(jax.tree.leaves(ref), jax.tree.leaves(new))]
        if not traced:  # see the test's docstring
            pairs = [(a, b) for a, b in pairs if not np.issubdtype(a.dtype, np.floating)]
        if not all(np.array_equal(a, b, equal_nan=True) for a, b in pairs):
            differ.append(f"{spec.name}/{'traced' if traced else 'constant'}")
print("DIFFER:", differ)
sys.exit(1 if differ else 0)
"""


def _task_names():
    from target_gym.registry import all_specs

    return [s.name for s in all_specs()]


@pytest.mark.medium
@pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"), reason="needs an x86 XLA ISA flag"
)
@pytest.mark.parametrize("task", _task_names())
def test_autoreset_matches_gymnax_on_every_task(task):
    """On every registered task, a vmapped, scanned rollout through
    ``autoreset.step`` gives what one through gymnax's ``step`` gives.

    With the params traced, every output is bit-identical. XLA:CPU contracts
    ``a * b + c`` into a fused multiply-add inside one kernel, so where two
    programs fuse the same arithmetic differently a value can round one ulp
    apart; the ISA is held at SSE4.2, which has no FMA instruction, so the
    comparison is exact: the same operations on the same values.

    With the params closed over as constants, XLA simplifies the expressions
    that hold them, and does so differently once the reset sits in a branch:
    on 25 of 26 tasks a float rounds apart, at the reset or, on some, from the
    first step (measured on bob, 2026-12-26, with FMA off, and again with
    constant folding off). No change to the enclosing program is bit-stable
    in that mode, so there the integer and boolean outputs are compared
    exactly: which environments end and reset, and on which step.
    """
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_cpu_max_isa=SSE4_2",
        "JAX_PLATFORMS": "cpu",
    }
    run = subprocess.run(
        [sys.executable, "-c", _COMPARE, task], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
