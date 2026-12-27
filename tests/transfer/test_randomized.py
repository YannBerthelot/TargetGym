"""Domain randomisation on the dev split (``transfer.randomized``).

Contract (audit item s2r-15 and the owner's answer "Rebuild as transfer v2",
2026-12-25; ``transfer.randomized``'s docstring):

- ``randomized(task, level)`` gives a plant environment and ``sample(key)``,
  a fresh plant's params drawn inside ``jax.jit`` and ``jax.vmap``;
- a sampled plant carries the dev split's entries and no other: an error
  class only the test split holds is never drawn;
- each entry's value follows the dev plants' law: ``u`` uniform on [0, 1],
  the value ``m (2u - 1)`` for a signed op, ``m u`` otherwise, a field
  moved by it (a range to ``x + m (a + u (b - a) - x)``), an integer field
  rounded to a whole number; entries naming one ``draw`` share their ``u``;
- at level 0 every sampled plant is the design model;
- one key gives one plant, and two keys two plants.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import transfer
from target_gym.transfer import catalogue

from .conftest import FIRST_ORDER, Leaky, entry, rollout

#: Samples drawn for the law's checks: the mean of u is then within
#: 4 sd / sqrt(N) = 4 * 0.2887 / 64 = 0.018 of 1/2 but for a 6e-5 chance.
N = 4096


def _many(sample, n=N, seed=0):
    return jax.jit(jax.vmap(sample))(jax.random.split(jax.random.PRNGKey(seed), n))


def test_a_sampled_plant_carries_the_dev_entries_and_no_other(first_order):
    _, sample, _ = transfer.randomized("first_order", level=2)
    params = sample(jax.random.PRNGKey(0))
    # x_delay is test-only; tau_spread and input_leak move fields.
    assert set(params.transfer) == {
        "valve_dead_band", "valve_lag", "valve_stroke", "x_bias", "x_drift", "x_noise"
    }  # fmt: skip


def test_each_value_follows_the_dev_plants_law(first_order):
    level = 2
    _, sample, _ = transfer.randomized("first_order", level=level)
    params = _many(sample)
    for e in FIRST_ORDER:
        if e.name not in params.transfer:
            continue
        u = np.asarray(params.transfer[e.name]) / e.magnitude[level]
        u = (u + 1) / 2 if e.signed else u  # back to the uniform
        assert 0.0 <= u.min() and u.max() <= 1.0, e.name
        assert abs(u.mean() - 0.5) < 0.018, e.name
        assert u.min() < 0.01 and u.max() > 0.99, e.name  # the whole range
    # tau_spread: a signed scale, tau = tau0 (1 + m (2u - 1)) with m = 0.15
    tau0 = transfer.make_plant("first_order", "dev", 0, 0)[1].tau
    u = (np.asarray(params.tau) / tau0 - 1) / 0.15
    assert -1.0 - 1e-6 <= u.min() and u.max() <= 1.0 + 1e-6
    assert abs(u.mean()) < 0.036


def test_entries_naming_one_draw_move_together(catalogue):
    # Two signed errors on one draw take one u: v / m is the same for both.
    a = dataclasses.replace(entry("bias_a", "bias", 0, 0.08), draw="common")
    b = dataclasses.replace(entry("drift_b", "drift", 0, 0.04), draw="common")
    held_out = entry("x_noise", "noise", 0, 0.1, splits=("test",))
    catalogue("first_order", (a, b, held_out), Leaky)
    _, sample, draws = transfer.randomized("first_order", level=3)
    assert draws == ("common",)
    params = _many(sample, n=64)
    np.testing.assert_allclose(
        np.asarray(params.transfer["bias_a"]) / 0.08,
        np.asarray(params.transfer["drift_b"]) / 0.04,
        rtol=1e-6,
    )


@pytest.mark.medium  # two compilations of a 30-step first_order rollout
def test_at_level_zero_every_sampled_plant_is_the_design_model(first_order):
    env, sample, _ = transfer.randomized("first_order", level=0)
    design_env, design = transfer.make_plant("first_order", "dev", 0, 0)
    sampled = rollout(env, sample(jax.random.PRNGKey(3)))
    base = rollout(design_env, design)
    np.testing.assert_allclose(np.asarray(sampled[1]), np.asarray(base[1]), rtol=1e-6)


def test_one_key_gives_one_plant_and_two_keys_two(first_order):
    _, sample, _ = transfer.randomized("first_order", level=1)
    k1, k2 = jax.random.PRNGKey(1), jax.random.PRNGKey(2)
    same = sample(k1), sample(k1)
    assert jax.tree.all(jax.tree.map(lambda x, y: jnp.all(x == y), *same))
    assert sample(k1).transfer["x_bias"] != sample(k2).transfer["x_bias"]


def test_an_integer_field_is_drawn_as_a_whole_number_in_its_range():
    # The reactor's boron line delay: a range over 10 to 30 control steps
    # from the design's 20, a whole number of steps on every plant.
    [e] = [x for x in catalogue("reactor") if x.name == "boron_line_delay"]
    _, sample, _ = transfer.randomized("reactor", level=3)
    delay = np.asarray(_many(sample, n=512).boron_delay)
    assert np.issubdtype(delay.dtype, np.integer)
    a, b = e.bounds
    lo, hi = 20 + e.magnitude[3] * (a - 20), 20 + e.magnitude[3] * (b - 20)
    assert lo <= delay.min() and delay.max() <= hi
    assert len(np.unique(delay)) > 5  # spread over the range, not one value
