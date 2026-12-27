"""The null policies, compiled (``null_policies.compiled``).

Contract: ``compiled(name)`` holds every null policy ``null_policies(name)``
holds, by name, in the experts' form (``memory = p.reset()``, then
``action, memory = p.step(memory, obs)``) and pure JAX, so they run compiled
beside a scored line. Stepped on the same observations, each gives the actions
its ``Null`` gives. Oracle: the NumPy ``Null`` itself, the reference
implementation; float32 against float64, hence the tolerance.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import null_policies as N
from target_gym import records
from target_gym.benchmark import task_info
from target_gym.registry import REGISTRY

#: Every task with stored null policies (audit tests-8), battery's echo among them.
TASKS = sorted(n for n in REGISTRY if records.load_row("null_policies", n))


def _observations(name, n_steps=6):
    """Observations a run reads: the expert's own episode on one seed."""
    spec = REGISTRY[name]
    env, params = spec.make_env(), spec.make_test_params()
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)
    expert = spec.make_pid_controller()
    memory, out = expert.init_state, []
    for t in range(n_steps):
        out.append(np.asarray(obs, float))
        action, memory = expert.act(memory, obs)
        obs, state, *_ = env.step_env(jax.random.PRNGKey(t + 1), state, action, params)
    return np.stack(out)


@pytest.mark.parametrize("name", TASKS)
def test_compiled_nulls_act_as_the_nulls_do(name):
    spec = REGISTRY[name]
    info = task_info(name, spec.make_env(), spec.make_test_params(), 1)
    obs = _observations(name)
    want = {p.name: p for p in N.null_policies(name)}
    got = N.compiled(name)
    assert set(got) == set(want)
    for k, null in want.items():
        carry = null.reset(None, obs[:1], info)
        policy, memory = got[k], got[k].reset()
        step = jax.jit(policy.step)
        for t in range(len(obs)):
            a_np, carry = null.act(carry, obs[t : t + 1], t)
            a_jx, memory = step(memory, jnp.asarray(obs[t], jnp.float32))
            np.testing.assert_allclose(
                np.asarray(a_jx), a_np[0], rtol=2e-5, atol=1e-5, err_msg=f"{k} {t}"
            )
