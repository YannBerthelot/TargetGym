"""``scripts/certified_compare.py``: the factors behind ``certified.AUTO``
carry their uncertainty, and the pick follows the rule the docs state.

Contract (the script's docstring, docs/certified-evaluation.md "How many
episodes"):

- a factor ``(se_slow / se_fast)^2`` comes with the 95 % interval of the true
  factor, from the F law on the two errors' degrees of freedom;
- the pick starts at MC; RQMC replaces it when RQMC's interval over MC lies
  above 1; a refinement then replaces the pick when the refinement's interval
  over the pick lies above 1 (the best such by estimate). The first rule, which
  looked at refinements only once RQMC had beaten MC, dropped hvac's KL weather
  and distillation's pairs on their first measurement (2026-12-25), so it was
  amended before any pick was made from those numbers.

Oracles: an F table (F_{0.975}(30, 30) = 2.074, any statistics text's table)
and hand-built rows.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

SCRIPT = pathlib.Path(__file__).parents[2] / "scripts" / "certified_compare.py"
spec = importlib.util.spec_from_file_location("certified_compare", SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def test_a_factor_carries_its_f_interval():
    f = compare.factor(2.0, 30, 1.0, 30)
    assert f["estimate"] == pytest.approx(4.0)
    # Equal df: F_lo = 1 / F_hi, so the interval is [4 / 2.074, 4 x 2.074].
    lo, hi = f["interval"]
    assert lo == pytest.approx(4.0 / 2.074, rel=2e-3)
    assert hi == pytest.approx(4.0 * 2.074, rel=2e-3)


def _row(rqmc, anti_mc, anti_rqmc):
    """Factors of a hand-built scenario: each a 95 % interval (the estimate,
    which only orders qualifying methods, is the interval's midpoint)."""

    def f(i):
        return {"estimate": sum(i) / 2, "interval": i}

    return {"factors": {"rqmc over mc": f(rqmc), "rqmc+anti over mc": f(anti_mc),
                        "rqmc+anti over rqmc": f(anti_rqmc)}}  # fmt: skip


@pytest.mark.parametrize(
    "rqmc, anti_mc, anti_rqmc, want",
    [
        ([1.5, 9.0], [2.0, 50.0], [1.2, 7.0], "rqmc+anti"),  # each step clear of 1
        ([1.5, 9.0], [1.4, 40.0], [0.8, 7.0], "rqmc"),  # pairs straddle 1 over RQMC
        ([0.7, 9.0], [0.9, 7.0], [1.2, 7.0], "mc"),  # nothing clears 1 over MC
        # RQMC alone gains nothing, but pairs on it clear 1 over MC (distillation
        # on normal days, hvac's KL weather): the refinement is taken.
        ([0.5, 1.5], [2000.0, 8000.0], [2000.0, 8000.0], "rqmc+anti"),
    ],
)
def test_a_method_replaces_the_pick_only_when_its_interval_over_it_clears_one(
    rqmc, anti_mc, anti_rqmc, want
):
    assert compare.pick(_row(rqmc, anti_mc, anti_rqmc), ["mc", "rqmc", "rqmc+anti"]) == want
