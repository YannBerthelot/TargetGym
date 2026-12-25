"""``transfer.evaluate`` as a researcher calls it on their own policy.

Contract (``transfer.evaluate``'s docstring, docs/transfer-track.md, audit
items s2r-6, s2r-19 and tests-1, 2026-12-25):

- it takes ``scenario``, ``method``, ``episodes``, ``replicates``, ``seed``,
  ``reference`` and ``oracle``, and refuses any other keyword at the call,
  before it runs anything;
- a ``FullState`` policy reads the plant's true state: it is refused unless
  ``oracle=True``, and then runs;
- each plant's value is that plant's cost, the same as running the policy on
  ``make_plant``'s environment and params episode by episode, and its gap is
  that less the design model's on the same seeds;
- with ``reference="record"`` and a record that is not stale, the reference's
  values are the record's, read rather than run.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, registry, scorecard, transfer
from target_gym.api import FullState
from target_gym.transfer import Entry, report
from target_gym.transfer.catalogues import RANGE

from .conftest import entry


class Ran(Exception):
    """Raised by a policy the moment anything calls it."""


def _never(obs):
    raise Ran


def _never_full(obs, state):
    raise Ran


def test_a_keyword_evaluate_does_not_take_is_refused_before_anything_runs():
    # certified.value takes seeds=, certified.gap does not: forwarding both
    # failed only after the values had run.
    with pytest.raises(TypeError, match="seeds"):
        transfer.evaluate(
            "cstr", _never, scenario="normal", method="mc", episodes=2, seeds=[1, 2]
        )


def test_a_full_state_policy_is_refused_unless_it_is_flagged_an_oracle():
    kw = dict(scenario="normal", method="mc", episodes=2)
    with pytest.raises(TypeError, match="oracle=True"):
        transfer.evaluate("cstr", FullState(_never_full), **kw)
    with pytest.raises(TypeError, match="oracle=True"):  # in a mapping too
        transfer.evaluate("cstr", {"normal": FullState(_never_full)}, **kw)
    with pytest.raises(Ran):  # flagged, it runs
        transfer.evaluate("cstr", FullState(_never_full), oracle=True, **kw)


@pytest.mark.medium  # two compilations and 20 host episodes of 400 steps
def test_each_plants_value_is_that_plant_run_on_its_own(catalogue):
    # One spread every dev plant carries: the relative volatility drawn a third
    # of the way from the design's 1.5 toward 1.30 to 1.35, a harder split. A
    # constant policy reads nothing, so only the plant's dynamics move its
    # cost. The oracle is scorecard.host_episode, one episode at a time on the
    # plant's own environment and params, a path apart from the evaluator's.
    harder = Entry(
        "alpha_low", "spread", "range", "alpha", RANGE, "fixture", bounds=(1.30, 1.35)
    )
    biased = entry("x_bias", "bias", 0, 0.01, splits=("test",))
    catalogue("distillation", (harder, biased))

    def policy(obs):
        return jnp.zeros(2)

    out = transfer.evaluate(
        "distillation", policy, "dev", 1, scenario="normal", method="seed_set",
        reference=None,
    )  # fmt: skip
    assert not out["reads_state"] and out["reference_source"] is None
    seeds = certified.seed_set("distillation")  # its v1 record's scoring seeds
    spec = registry.get("distillation")
    params = tg.make_reference("distillation").params("normal")

    def cost(params, env=None):
        runs = [scorecard.host_episode(spec, params, policy, s, env=env) for s in seeds]
        return float(np.mean([r["cost"] for r in runs]))

    row = out["plants"][0]
    env, _ = transfer.make_plant(*row["plant"])
    design, hidden = cost(params), cost(transfer.apply(row["plant"], params), env)
    # The plant is far from the design model, past the comparisons' tolerance,
    # so a value that ignored the plant (the design's) would fail them.
    assert abs(hidden - design) > 0.01 * abs(design)
    # float32 rewards summed in a scan and step by step: a few ulps apart.
    assert row["value"].mean == pytest.approx(hidden, rel=1e-5)
    assert out["design"].mean == pytest.approx(design, rel=1e-5)
    assert row["gap"].mean == pytest.approx(hidden - design, rel=1e-4)


@pytest.mark.medium  # two compilations of one cstr scenario
@pytest.mark.records  # reads data/transfer/cstr.json, fresh on this tree
def test_the_reference_is_read_from_a_fresh_record():
    assert report.stale("cstr") == []
    record = report.load("cstr")

    def policy(obs):
        return jnp.zeros(2)

    out = transfer.evaluate("cstr", policy, scenario="normal", method="mc", episodes=2)
    assert out["reference_source"] == "record"
    recorded = record["splits"]["dev"]["1"]["reference"]["plants"]
    for row, rec in zip(out["plants"], recorded):
        assert row["plant"].index == rec["index"]
        for got, want in ((row["reference"], rec["value"]),
                          (row["reference_gap"], rec["gap"])):  # fmt: skip
            want = want["scenarios"]["normal"]
            assert (got.mean, got.se, got.trip_rate) == (
                want["mean"], want["se"], want["trip_rate"]
            )  # fmt: skip
    assert (
        out["reference_design"].mean
        == record["design"]["reference"]["scenarios"]["normal"]["mean"]
    )
