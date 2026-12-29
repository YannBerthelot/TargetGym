"""Transfer v2's plants, through ``make_plant`` and ``PlantEnv``.

Contract (audit items s2r-2, s2r-3, s2r-12, s2r-18 and s2r-23, with the
owner's answers of 2026-12-25; ``Entry`` and ``make_plant``'s docstrings):

- A plant's actuators act on the clipped command (s2r-3): on a plant with a
  valve lag, a command of +3 drives the applied action toward +1 only.
- A two-valve dead band (s2r-2) closes on a zero command: no flow is left
  standing after the command returns to zero.
- A reading's ``response`` (s2r-12) is a first-order filter of what the design
  model reads, starting at the reset's reading; a channel takes a delay or a
  lag, not both.
- A spread on an integer field (s2r-18) gives an integer, rounded to the
  nearest: a delay of 29.6 steps is 30, not the 29 a cast to int gives.
- A record knows the operators it ran on (s2r-23 extended): their source is
  fingerprinted, comments and docstrings aside, and a record without the
  fingerprint reads stale.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import signal

import target_gym as tg
from target_gym import transfer
from target_gym.transfer import Entry, report

from .conftest import entry


def _applied(env, params, commands):
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    out = []
    for u in commands:
        step = env.step_env(jax.random.PRNGKey(1), state, jnp.array([u]), params)
        state = step[1]
        out.append(float(step[4]["applied_action"][0]))
    return out


def test_a_valve_lag_driven_past_the_box_moves_toward_its_end_only(only):
    # The audit's check: +3.0 for 20 steps, then -1.0. Each step closes
    # c = 1 - exp(-dt / tau) of the gap to the clipped command (+1, then -1),
    # from the design actuator's 0.
    only(entry("valve_lag", "lag", 0, 0.2))
    env, params = transfer.make_plant("first_order", "dev", 0, level=3)
    c = 1 - np.exp(-params.delta_t / float(params.transfer["valve_lag"]))
    got = _applied(env, params, [3.0] * 20 + [-1.0])
    assert got[0] == pytest.approx(c, rel=1e-5)
    assert got[19] == pytest.approx(1 - (1 - c) ** 20, rel=1e-5)
    assert got[20] == pytest.approx(got[19] + c * (-1.0 - got[19]), rel=1e-5)
    assert max(got) <= 1.0


def test_a_two_valve_dead_band_leaves_no_flow_at_a_zero_command(only):
    only(entry("makeup_valves", "split_dead_band", 0, 0.08))
    env, params = transfer.make_plant("first_order", "dev", 3, level=3)
    assert float(params.transfer["makeup_valves"]) > 0
    got = _applied(env, params, [-0.5, -0.5, 0.0, 0.4, 0.0])
    assert got[2] == 0.0 and got[4] == 0.0
    assert got[0] < 0 < got[3]


def test_a_reading_through_a_response_filters_the_design_models_reading(only):
    only(entry("x_lag", "response", 0, 0.2))
    env, params = transfer.make_plant("first_order", "dev", 1, level=3)
    design_env, design_params = tg.make("first_order")
    tau = float(params.transfer["x_lag"])
    assert tau > 0
    c = 1 - np.exp(-params.delta_t / tau)
    commands = 0.8 * np.sin(0.3 * np.arange(25))

    def readings(e, p):
        obs, state = e.reset_env(jax.random.PRNGKey(4), p)
        out = [np.asarray(obs)]
        for u in commands:
            obs, state, *_ = e.step_env(jax.random.PRNGKey(5), state, jnp.array([u]), p)
            out.append(np.asarray(obs))
        return np.stack(out)

    true, read = readings(design_env, design_params), readings(env, params)
    # y_k = c x_k + (1 - c) y_{k-1} with y_0 = x_0 (scipy's filter, not ours).
    want, _ = signal.lfilter([c], [1, c - 1], true[1:, 0], zi=[(1 - c) * true[0, 0]])
    assert read[0, 0] == true[0, 0]
    np.testing.assert_allclose(read[1:, 0], want, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(read[:, 1], true[:, 1])  # other channels on time


def test_a_channel_takes_a_delay_or_a_response_not_both(catalogue):
    both = (
        entry("x_delay", "delay", 0, 0.2),
        entry("x_lag", "response", 0, 0.2, splits=("test",)),
    )
    with pytest.raises(ValueError, match="channel"):
        catalogue("first_order", both)


@pytest.mark.parametrize("bound,want", [(29.6, 30), (10.4, 10), (25.5, 26)])
def test_a_spread_on_an_integer_field_rounds_to_the_nearest(catalogue, bound, want):
    # The reactor's boron_delay is an int (20 steps). A range with equal
    # bounds moves it all the way to the bound at level 3.
    catalogue(
        "reactor",
        (
            Entry(
                "delay",
                "spread",
                "range",
                "boron_delay",
                (0.0, 1 / 3, 2 / 3, 1.0),
                "fixture",
                bounds=(bound, bound),
            ),  # fmt: skip
            entry("filler", "bias", 0, 0.1, splits=("test",)),
        ),
    )
    params = transfer.make_plant("reactor", "dev", 0, level=3)[1]
    assert isinstance(params.boron_delay, int) and params.boron_delay == want


SOURCE = '''
def f(x):
    """Doc."""
    return x + 1  # one
'''


def test_the_operators_fingerprint_follows_code_not_comments():
    same = SOURCE.replace("# one", "# two").replace("Doc.", "Other doc.")
    moved = SOURCE.replace("x + 1", "x + 2")
    digest = report.operators_digest
    assert digest({"a.py": SOURCE}) == digest({"a.py": same})
    assert digest({"a.py": SOURCE}) != digest({"a.py": moved})


def test_a_record_without_the_operators_fingerprint_reads_stale():
    parts = report.parts("cstr")
    assert "operators" in parts
    record = {"transfer_parts": {k: v for k, v in parts.items() if k != "operators"}}
    assert "operators" in report.stale("cstr", record)
    assert "operators" not in report.stale("cstr", {"transfer_parts": parts})


def test_a_record_run_on_another_environment_version_reads_stale(monkeypatch):
    # A task with no v1 freeze has no manifest to tell its environment moved:
    # its record names the environment version it ran on (EnvSpec.version,
    # which tests/test_env_versions.py makes a behaviour change bump).
    from target_gym import registry

    parts = report.parts("four_tank")
    assert parts["env"] == f"four_tank-v{registry.get('four_tank').version}"
    fresh = {"transfer_parts": parts}
    assert report.stale("four_tank", fresh) == []
    get, spec = registry.get, registry.get("four_tank")
    bumped = dataclasses.replace(spec, version=spec.version + 1)
    monkeypatch.setattr(
        registry, "get", lambda n: bumped if n == "four_tank" else get(n)
    )
    assert report.stale("four_tank", fresh) == ["env"]
