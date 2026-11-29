"""The dispatch's hours ahead (observations 8 and 9) read a day ahead at most.

Contract, from the owner's decision of 2026-11-29 ("Cap at 24 h in the plant"):
the dispatch is day-ahead, as an operator gets it, so each of the hours until the
planned ramp down and the ramp up reads its true value up to 24 h and 24 h past
that. Below the cap the reading is unchanged: the hours from now to the ramp's
start, 0 once it has started.

Expected values by hand. A day ramps 0.5 of rated load at 2 % a minute, so each
ramp lasts 0.5 / (0.02 / 60) = 1500 s; its ramp up starts that ramp and its hold
after the ramp down. The tolerance is float32's on a time of up to 1e6 s, read in
hours: 1e6 * 6e-8 / 3600, about 2e-5 h; 1e-4 h bounds it.
"""

import jax
import pytest

from target_gym.reactor import Reactor
from target_gym.reactor.env import ReactorParams

HOUR = 3600.0
RAMP_H = 1500.0 / HOUR
TOL_H = 1e-4


def _hours_ahead(**day):
    params = ReactorParams(**day)
    obs, _ = Reactor().reset_env(jax.random.PRNGKey(0), params)
    return float(obs[8]), float(obs[9])


def test_a_day_whose_ramps_are_far_off_reads_a_day_ahead():
    """The default, baseload, window: its ramp is 1e6 s (278 h) away."""
    down, up = _hours_ahead()
    assert down == pytest.approx(24.0, abs=TOL_H)
    assert up == pytest.approx(24.0, abs=TOL_H)


def test_a_day_inside_the_dispatch_reads_its_hours():
    down, up = _hours_ahead(
        ramp_down_range=(2.0 * HOUR, 2.0 * HOUR), hold_range=(3.0 * HOUR, 3.0 * HOUR)
    )
    assert down == pytest.approx(2.0, abs=TOL_H)
    assert up == pytest.approx(2.0 + RAMP_H + 3.0, abs=TOL_H)


def test_a_return_past_the_day_ahead_reads_the_cap():
    """The ramp down 20 h off, the ramp up 20 + 0.42 + 8 = 28.4 h off."""
    down, up = _hours_ahead(
        ramp_down_range=(20.0 * HOUR, 20.0 * HOUR),
        hold_range=(8.0 * HOUR, 8.0 * HOUR),
    )
    assert down == pytest.approx(20.0, abs=TOL_H)
    assert up == pytest.approx(24.0, abs=TOL_H)
