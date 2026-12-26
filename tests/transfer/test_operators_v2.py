"""Transfer v2's actuator and sensor operators, as a plant applies them.

Contract (audit items s2r-2, s2r-3 and s2r-12 with the owner's answers of
2026-12-25; ``Entry``'s docstring; ``base.actuate`` for the actuator rules):

- An actuator acts on the command clipped to the action's box (s2r-3): a
  command past the box drives a lag or a rate limit only as far as the box's
  end, so nothing winds up, and a dead band lets a command at the end of the
  range reach that end, as ``base.actuate`` does. At value 0 the command
  passes as it is, bit for bit (the design model).
- ``split_dead_band`` (s2r-2): one channel drives two valves, the one below
  zero and the one above. Each has a pure dead band of the value's width as a
  share of its own stroke, each closes fully on a command of zero or of the
  other sign, and each opens fully on a command at its end of the range. The
  output is the upper valve's opening less the lower's.
- ``response`` on a reading (s2r-12, a sensor's response time): the reading closes
  ``1 - exp(-dt / tau)`` of its gap to the true value each step.

Expected values are worked out by hand in the comments.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.transfer.perturbations import actuate, response_step, sensor

READINGS = jnp.array([-0.0, 0.0, 1.5, -3.25, 1e30, -1e-30], jnp.float32)


def _scalar(op, v, command, held, dt=1.0):
    out, memory = actuate(op, v, command, held, -1.0, 1.0, dt)
    return float(out), memory


@pytest.mark.parametrize("op", ["dead_band", "lag", "rate", "split_dead_band"])
def test_an_actuator_at_zero_passes_any_command_bit_for_bit(op):
    held = jnp.zeros(2) if op == "split_dead_band" else jnp.float32(0.7)

    def out(u):
        return actuate(op, 0.0, u, held, -1.0, 1.0, 0.25)[0]

    got = jax.vmap(out)(READINGS)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(READINGS).view(np.uint32)
    )


def test_a_lag_driven_past_the_box_does_not_wind_up():
    # tau = dt: a step closes 1 - e^-1 = 0.632 of the gap to the CLIPPED
    # command. From 0 a command of 3 moves to 0.632 (not 1.896), and after
    # 20 steps the output sits at 1 - e^-20, within 1e-8 of the box's end. A
    # command of -1 then closes 0.632 of the gap 2: 1 - 1.264 = -0.264.
    y = jnp.float32(0.0)
    first, y = _scalar("lag", 1.0, 3.0, y)
    assert first == pytest.approx(1 - np.exp(-1), rel=1e-6)
    for _ in range(19):
        _, y = _scalar("lag", 1.0, 3.0, y)
    assert float(y) == pytest.approx(1.0, abs=1e-6)
    back, _ = _scalar("lag", 1.0, -1.0, y)
    assert back == pytest.approx(1 - 2 * (1 - np.exp(-1)), abs=1e-5)


def test_a_rate_limit_driven_past_the_box_stops_at_its_end():
    # Stroke 4 s, span 2, dt 1 s: 0.5 a step toward the clipped command 1.
    y, path = jnp.float32(0.0), []
    for _ in range(3):
        out, y = _scalar("rate", 4.0, 5.0, y)
        path.append(out)
    assert path == pytest.approx([0.5, 1.0, 1.0])
    # Back down from the end at once: 1 - 0.5, not 5 - 0.5 clipped late.
    assert _scalar("rate", 4.0, 0.0, y)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("command", [1.0, 1.08, 7.0])
def test_a_dead_band_lets_a_command_at_the_end_of_the_range_reach_it(command):
    # Width 0.08 of span 2: half-width 0.08. From 0.5 a command of 1 (or
    # past it) reaches 1, where inside the range it would trail at 1 - 0.08.
    assert _scalar("dead_band", 0.08, command, jnp.float32(0.5))[0] == 1.0
    assert _scalar("dead_band", 0.08, 0.9, jnp.float32(0.5))[0] == pytest.approx(0.82)


def test_two_valves_close_on_a_zero_command():
    # The one-valve band left a command of 0 after dilution at -v: a standing
    # flow. Two valves: the dilution valve seats at 0.
    memory = jnp.zeros(2)
    out, memory = actuate("split_dead_band", 0.08, -0.5, memory, -1.0, 1.0, 1.0)
    assert float(out) == pytest.approx(-0.46)  # opens to 0.5 - 0.04 on its stroke 1
    out, memory = actuate("split_dead_band", 0.08, 0.0, memory, -1.0, 1.0, 1.0)
    assert float(out) == 0.0
    np.testing.assert_array_equal(memory, [0.0, 0.0])


def test_each_valves_band_is_its_width_of_its_own_stroke():
    # v = 0.08 on strokes of 1 (each side of a [-1, 1] channel): half-width
    # 0.04, not the one-valve 0.08 on the channel's span of 2.
    memory = jnp.array([0.0, 0.3])  # boration open 0.3
    out, memory = actuate("split_dead_band", 0.08, 0.33, memory, -1.0, 1.0, 1.0)
    assert float(out) == pytest.approx(0.3)  # gap 0.03 < 0.04: held
    out, memory = actuate("split_dead_band", 0.08, 0.40, memory, -1.0, 1.0, 1.0)
    assert float(out) == pytest.approx(0.36)  # 0.40 - 0.04
    out, _ = actuate("split_dead_band", 0.08, 0.20, memory, -1.0, 1.0, 1.0)
    assert float(out) == pytest.approx(0.24)  # reversal: 0.20 + 0.04


def test_a_command_of_the_other_sign_closes_one_valve_and_opens_the_other():
    # From boration 0.6 to a dilution command of -0.5: boration seats, and
    # dilution opens to 0.5 - 0.04 from closed. Uneven strokes: on [-2, 1] the
    # dilution valve's stroke is 2, so its half-width is 0.08.
    memory = jnp.array([0.0, 0.6])
    out, memory = actuate("split_dead_band", 0.08, -0.5, memory, -1.0, 1.0, 1.0)
    assert float(out) == pytest.approx(-0.46)
    np.testing.assert_allclose(memory, [0.46, 0.0], rtol=1e-6)
    out, _ = actuate("split_dead_band", 0.08, -1.0, jnp.zeros(2), -2.0, 1.0, 1.0)
    assert float(out) == pytest.approx(-0.92)


@pytest.mark.parametrize("command,end", [(1.0, 1.0), (3.0, 1.0), (-1.0, -1.0)])
def test_a_valve_commanded_to_its_end_opens_fully(command, end):
    out, _ = actuate("split_dead_band", 0.08, command, jnp.zeros(2), -1.0, 1.0, 1.0)
    assert float(out) == end


def test_a_reading_through_a_response_closes_its_share_of_the_gap_each_step():
    # tau = 2 dt: each step closes 1 - e^-0.5 = 0.3935 of the gap. From a
    # reset reading of 0, a true reading of 1 reports 0.3935 then 0.6321.
    y = jnp.float32(0.0)
    reports = []
    for _ in range(2):
        y = response_step(2.0, y, 1.0, 1.0)
        reports.append(float(sensor("response", 2.0, 1.0, line=y)))
    assert reports == pytest.approx([1 - np.exp(-0.5), 1 - np.exp(-1.0)], rel=1e-6)


def test_a_response_at_zero_reports_the_reading_bit_for_bit():
    held = jnp.full_like(READINGS, 9.0)
    stepped = jax.vmap(lambda y, x: response_step(0.0, y, x, 0.25))(held, READINGS)
    out = jax.vmap(lambda y, x: sensor("response", 0.0, x, line=y))(stepped, READINGS)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint32), np.asarray(READINGS).view(np.uint32)
    )
