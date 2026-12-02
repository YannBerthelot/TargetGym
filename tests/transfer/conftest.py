"""Fixture catalogues for the transfer core: ``first_order`` with one entry of
every op and a deviation, and a minimal list on the frozen ``cstr``.

Magnitudes are fixture values, not sourced: the tests check what the core does
with an entry, not the entry."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from flax import struct

from target_gym import transfer
from target_gym.pc_gym.first_order.env import FirstOrderParams
from target_gym.pc_gym.first_order.env_jax import FirstOrderSystem
from target_gym.transfer import Entry, plants


@struct.dataclass
class LeakyParams(FirstOrderParams):
    #: An offset on the input the design model omits, in raw action units.
    leak: float = 0.0


class Leaky(FirstOrderSystem):
    """first_order with a deviation, off at ``leak = 0``."""

    @property
    def default_params(self):
        return LeakyParams()

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        action = jnp.where(params.leak != 0, action + params.leak, action)
        return super().step_env(key, state, action, params)


def entry(name, op, target, top, kind="generic", splits=("dev", "test")):
    """An entry whose magnitude doubles from ``top / 4`` at level 1."""
    m = (0.0, top / 4, top / 2, top)
    return Entry(name, kind, op, target, m, "fixture", splits=splits)


FIRST_ORDER = (
    entry("valve_dead_band", "dead_band", 0, 0.08),
    entry("valve_lag", "lag", 0, 0.2),
    entry("valve_stroke", "rate", 0, 2.0),
    entry("x_bias", "bias", 0, 0.08),
    entry("x_drift", "drift", 0, 0.04),
    entry("x_noise", "noise", 0, 0.04),
    entry("tau_spread", "scale", "tau", 0.3, kind="spread"),
    entry("input_leak", "shift", "leak", 0.2, kind="deviation"),
    entry("x_delay", "delay", 0, 0.4, splits=("test",)),
)
CSTR = (
    entry("T_bias", "bias", 0, 2.0),
    entry("water_valve_lag", "lag", 0, 2.0),
    entry("UA_fouling", "scale", "UA", 0.2, kind="spread"),
    entry("T_noise", "noise", 0, 0.2, splits=("test",)),
)
CATALOGUES = {"first_order": (FIRST_ORDER, Leaky), "cstr": (CSTR, None)}


@pytest.fixture
def catalogue(monkeypatch):
    """``catalogue(task, entries, hidden_env=None)`` installs a catalogue for
    this test; the test split gets a seed, as the owner's tag will give it."""
    monkeypatch.setattr(plants, "TEST_SEED", 7)
    installed = []

    def install(task, entries, hidden_env=None):
        transfer.register(task, entries, hidden_env)
        installed.append(task)
        return task

    yield install
    for task in installed:
        transfer.register(task, None)


@pytest.fixture
def first_order(catalogue):
    return catalogue("first_order", FIRST_ORDER, Leaky)


def rollout(env, params, steps=30, mode="traced", seed=0):
    """``(obs, reward, state)`` at every step of an open-loop sine, the same
    actions on any plant. ``mode``: params traced, or closed over as constants."""
    n = env.action_space(params).shape[0]

    def run(p):
        obs, state = env.reset_env(jax.random.PRNGKey(seed), p)

        def body(carry, t):
            obs, state = carry
            action = 0.8 * jnp.sin(0.3 * t) * jnp.ones(n)
            key = jax.random.fold_in(jax.random.PRNGKey(seed + 1), t)
            obs, state, reward, _, _ = env.step_env(key, state, action, p)
            return (obs, state), (obs, reward, state)

        return jax.lax.scan(body, (obs, state), jnp.arange(steps))[1]

    return jax.jit(run)(params) if mode == "traced" else jax.jit(lambda: run(params))()


def design_fields(state, design_cls):
    """The fields of ``state`` the design model's state class has."""
    return {f.name: getattr(state, f.name) for f in dataclasses.fields(design_cls)}
