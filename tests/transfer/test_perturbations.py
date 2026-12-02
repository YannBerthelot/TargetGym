"""The generic operators against their definitions (``perturbations.Entry``).

Contract, from the 0.8.0 plan (docs/proposals/sim-to-real-0.8.0.md, section 3)
and the ``Entry`` docstring: each operator is a pure JAX function, the identity
bit for bit at value 0, and otherwise:

- dead band of width w (fraction of span): holds while the command is within
  ``w * span / 2`` of the output, else follows it that far behind;
- lag tau: closes ``1 - exp(-dt / tau)`` of the gap a step;
- rate (full-stroke time S): moves at most ``span * dt / S`` a step;
- delay d: reports the reading ``round(d / dt)`` steps ago;
- bias b: reads b high; drift r: reads ``r * t * dt`` high at step t;
- noise s: adds s times a standard normal fixed by key and step.
Expected values are worked out by hand in the comments.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.transfer import Entry
from target_gym.transfer.perturbations import actuator, noise_draw, push, sensor

KEY = jax.random.PRNGKey(0)
# Includes -0.0, which ``x + 0.0`` would turn into +0.0.
READINGS = jnp.array([-0.0, 0.0, 1.5, -3.25, 1e30, -1e-30], jnp.float32)


@pytest.mark.parametrize("op", ["dead_band", "lag", "rate"])
def test_actuator_at_zero_passes_the_command_bit_for_bit(op):
    held = jnp.full_like(READINGS, 0.7)
    out = jax.vmap(lambda u, y: actuator(op, 0.0, u, y, 2.0, 0.25))(READINGS, held)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint32), np.asarray(READINGS).view(np.uint32)
    )


@pytest.mark.parametrize("op", ["delay", "bias", "drift", "noise"])
def test_sensor_at_zero_reports_the_reading_bit_for_bit(op):
    def report(x):
        line = push(jnp.full(4, 9.0), x)
        return sensor(op, 0.0, x, line=line, time=17, dt=0.25, eps=0.7)

    out = jax.vmap(report)(READINGS)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint32), np.asarray(READINGS).view(np.uint32)
    )


def test_dead_band_holds_inside_half_its_width_and_trails_outside():
    # Width 0.2 of a span of 2: half-width 0.2.
    def out(command, held):
        return float(actuator("dead_band", 0.2, command, held, 2.0, 1.0))

    assert out(0.1, 0.0) == pytest.approx(0.0)  # gap 0.1 < 0.2: held
    assert out(0.5, 0.0) == pytest.approx(0.3)  # 0.5 - 0.2
    assert out(0.4, 0.3) == pytest.approx(0.3)  # gap 0.1: held
    assert out(-0.1, 0.3) == pytest.approx(0.1)  # reversal, -0.1 + 0.2


def test_lag_closes_its_share_of_the_gap_each_step():
    # tau = dt: one step closes 1 - e^-1 of a unit step, two 1 - e^-2.
    y1 = actuator("lag", 0.5, 1.0, 0.0, 2.0, 0.5)
    y2 = actuator("lag", 0.5, 1.0, y1, 2.0, 0.5)
    assert float(y1) == pytest.approx(1 - np.exp(-1), rel=1e-6)
    assert float(y2) == pytest.approx(1 - np.exp(-2), rel=1e-6)


def test_rate_limit_moves_at_most_span_times_dt_over_stroke_time():
    # Stroke 4 s, span 2, dt 1 s: 0.5 a step, so 0 -> 1 takes two steps.
    y, path = 0.0, []
    for _ in range(3):
        y = actuator("rate", 4.0, 1.0, y, 2.0, 1.0)
        path.append(float(y))
    assert path == pytest.approx([0.5, 1.0, 1.0])


@pytest.mark.parametrize("k", [1, 3, 5])
def test_delay_of_k_steps_reports_the_reading_k_steps_ago(k):
    dt, line, reports = 0.25, jnp.zeros(6), []
    for t in range(12):
        line = push(line, float(t))
        reports.append(float(sensor("delay", k * dt, float(t), line=line, dt=dt)))
    assert reports[k:] == [float(t - k) for t in range(k, 12)]


def test_delay_longer_than_its_line_reports_the_oldest_reading():
    line = push(push(jnp.zeros(2), 1.0), 2.0)  # newest first: [2, 1]
    assert float(sensor("delay", 9.0, 2.0, line=line, dt=1.0)) == 1.0


def test_bias_and_drift_offset_the_reading():
    assert float(sensor("bias", 0.5, 1.0)) == 1.5
    # 0.2 per unit of time, 10 steps of 0.5: +1.0.
    assert float(sensor("drift", 0.2, 1.0, time=10, dt=0.5)) == pytest.approx(2.0)


def test_noise_scales_a_standard_normal_fixed_by_key_salt_and_step():
    n, s = 4000, 0.3
    eps = jax.vmap(lambda t: noise_draw(KEY, 11, t))(jnp.arange(n))
    reads = jax.vmap(lambda e: sensor("noise", s, 1.0, eps=e))(eps)
    np.testing.assert_allclose(reads, 1.0 + s * eps, rtol=1e-6)
    # The sample std's standard error is 1 / sqrt(2n) ~ 1.1 %: 5 % is > 4 se.
    assert float(jnp.std(eps)) == pytest.approx(1.0, rel=0.05)
    assert abs(float(jnp.mean(eps))) < 4 / np.sqrt(n)
    assert float(noise_draw(KEY, 11, 3)) == float(eps[3]) != float(eps[4])
    assert float(noise_draw(KEY, 12, 3)) != float(eps[3])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(magnitude=(0.1, 0.2, 0.3, 0.4)),  # level 0 is not the design model
        dict(magnitude=(0.0, 0.3, 0.2, 0.4)),  # a level below the one before it
        dict(magnitude=(0.0, -0.1, 0.0, 0.1)),
        dict(op="lag", signed=True),  # a lag has no sign
        dict(op="scale", target=0),  # a field op needs a field name
        dict(target="x"),  # a sensor op needs a channel
        dict(splits=("prod",)),
        dict(kind="hunch"),
    ],
)
def test_an_entry_refuses_what_its_definition_rules_out(kwargs):
    fields = dict(name="e", kind="generic", op="bias", target=0)
    fields.update(magnitude=(0.0, 0.1, 0.2, 0.4), source="s")
    with pytest.raises((ValueError, TypeError)):
        Entry(**{**fields, **kwargs})
