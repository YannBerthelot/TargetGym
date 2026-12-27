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
- its settings are by default the record's; a policy run on the host takes
  mc or seed_set, so with no method named it runs on certified's ``"auto"``
  when the record's method is another;
- with ``reference="record"``, a record that is not stale and was run on the
  call's method, episodes, replicates and seed gives the reference's values,
  read rather than run; on other settings the reference runs on the call's.
"""

import json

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


class Remembers:
    """A policy that keeps its own memory (``reset`` and no ``step``), so it
    runs on the host, one episode at a time; ``Remembers(Ran)`` raises at its
    first step."""

    def __init__(self, raises=None):
        self.raises = raises

    def reset(self):
        self.steps = 0

    def __call__(self, obs):
        if self.raises:
            raise self.raises
        self.steps += 1
        return jnp.zeros(2)


# cstr's record runs RQMC, which scripts its draws inside a compiled rollout. A
# policy run on the host takes mc or seed_set, so with no method named it runs
# on certified's "auto", which is mc for a host policy on cstr, rather than
# being refused before its first episode.


@pytest.mark.parametrize(
    "policy, kw",
    [(Remembers(Ran), {}), (FullState(_never_full), {"oracle": True})],
    ids=["own memory", "full state"],
)
def test_a_host_policy_is_not_refused_with_no_method_named(policy, kw):
    with pytest.raises(Ran):  # it reached its first step
        transfer.evaluate("cstr", policy, scenario="normal", episodes=2, **kw)


@pytest.mark.medium  # 50 host episodes of one cstr scenario, design and 8 plants
def test_a_host_policy_runs_on_mc_with_no_method_named():
    out = transfer.evaluate(
        "cstr", Remembers(), scenario="normal", episodes=2, reference=None
    )
    assert out["methods"] == {"normal": "mc"}
    assert [row["value"].episodes for row in out["plants"]] == [2] * 8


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


def _cstr_record_as(tmp_path, monkeypatch, **settings):
    """cstr's record as if run on this tree and on ``settings``: a copy in a
    data directory of the test's own, where ``report.load`` then reads it. The
    copy carries this tree's transfer parts, so it is fresh whether or not the
    shipped record waits for a re-record (``KNOWN_STALE`` in
    test_record_pages.py checks the shipped one)."""
    record = report.load("cstr")
    record["transfer_parts"] = report.parts("cstr")
    assert report.stale("cstr", record) == []
    record.update(settings)
    for name in ("transfer", "v1"):
        (tmp_path / name).mkdir()
    (tmp_path / "transfer" / "cstr.json").write_text(json.dumps(record))
    v1 = report.DATA / "v1" / "cstr.json"
    (tmp_path / "v1" / "cstr.json").write_text(v1.read_text())
    monkeypatch.setattr(report, "DATA", tmp_path)
    return record


def _zeros(obs):
    return jnp.zeros(2)


@pytest.mark.medium  # two compilations of one cstr scenario
@pytest.mark.records  # reads data/transfer/cstr.json, fresh on this tree
def test_the_reference_is_read_from_a_fresh_record_run_on_the_same_settings(
    tmp_path, monkeypatch
):
    # The record as if run on mc with 2 episodes, so the policy's run is small.
    # A call naming no settings takes the record's, so the record's reference
    # rows are the run the reference would make: they are read, not run.
    record = _cstr_record_as(tmp_path, monkeypatch, method="mc", episodes=2)
    out = transfer.evaluate("cstr", _zeros, scenario="normal")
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


@pytest.mark.medium  # four compilations of one cstr scenario
@pytest.mark.records  # reads data/transfer/cstr.json, fresh on this tree
def test_a_seed_set_record_is_not_read_for_a_policy_run_on_other_settings(
    tmp_path, monkeypatch
):
    # A seed-set row is exact on its ten seeds: its se is 0 and its sampling
    # error sits in sample_se (wind_turbine's record). Read beside a policy run
    # on mc, the saving's interval would leave the reference's sampling error
    # out. Run on the policy's settings instead, the reference has its own.
    record = _cstr_record_as(tmp_path, monkeypatch, method="seed_set")
    for line in (record["design"]["reference"],
                 *record["splits"]["dev"]["1"]["reference"]["plants"]):  # fmt: skip
        rows = [line] if "scenarios" in line else [line["value"], line["gap"]]
        for row in rows:
            for r in (row, *row["scenarios"].values()):
                r["sample_se"], r["se"] = r["se"], 0.0
    (tmp_path / "transfer" / "cstr.json").write_text(json.dumps(record))

    out = transfer.evaluate("cstr", _zeros, scenario="normal", method="mc", episodes=2)
    assert out["reference_source"] == "run"
    assert [row["reference"].method for row in out["plants"]] == ["mc"] * 8
    assert all(row["reference"].se > 0 for row in out["plants"])


# Re-audit round 2, item 5 (2026-12-26). Contract: a host policy's saving is
# paired with the reference on the same points: the reference runs on the
# method the policy's run resolved to (MC here, where cstr's record is
# RQMC), so each plant's saving carries the aligned blocks' error, not the
# bound.
@pytest.mark.medium  # 18 host episodes of one cstr scenario and the reference's MC
def test_a_host_policys_saving_pairs_with_the_reference_on_its_method():
    out = transfer.evaluate("cstr", Remembers(), scenario="normal", episodes=2)
    assert out["methods"] == {"normal": "mc"}
    assert out["reference_source"] == "run"
    for row in out["plants"]:
        assert row["reference"].method == "mc"
        assert row["saving"].ratio.blocks is not None  # paired, not the bound


# Re-audit round 2, item 4 (2026-12-26). Contract: where the reference costs
# exactly 0 on a plant (boiler_drum's low_load, on which the reference often
# runs at no cost), that plant's saving is None, the six figures over the
# plants are None, and ``saving_note`` says why; a plant whose reference costs
# something keeps its saving.
@pytest.mark.medium  # 18 episodes of boiler_drum's low_load, twice
def test_a_reference_that_costs_nothing_on_a_plant_leaves_no_saving_over_the_plants():
    out = transfer.evaluate(
        "boiler_drum", tg.make_reference("boiler_drum"), scenario="low_load",
        method="mc", episodes=2,
    )  # fmt: skip
    zero = [row for row in out["plants"] if row["reference"].mean == 0]
    assert zero, "the fixture needs a plant the reference runs at no cost"
    assert all(row["saving"] is None for row in zero)
    assert all(row["saving"] is not None for row in out["plants"] if row not in zero)
    keys = (
        "saving",
        "saving_conditional",
        "saving_median",
        "saving_worst",
        "shared",
        "saturated",
    )
    assert all(out[k] is None for k in keys)
    assert "costs exactly 0" in out["saving_note"]
