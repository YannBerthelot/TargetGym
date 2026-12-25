"""``scripts/certified_compare.py``: the factors behind ``certified.AUTO``
carry their uncertainty, and the pick follows the rule the docs state.

Contract (the script's docstring, docs/certified-evaluation.md "How many
episodes"):

- a factor ``(se_slow / se_fast)^2`` comes with the 95 % interval of the true
  factor, from the F law on the two errors' degrees of freedom;
- a refinement is picked only when its whole interval lies above 1, the best
  such by estimate; RQMC only when its interval over MC lies above 1.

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


def _row(rqmc, anti):
    return {"factors": {"rqmc over mc": {"interval": rqmc},
                        "rqmc+anti over rqmc": {"estimate": 3.0, "interval": anti}}}  # fmt: skip


@pytest.mark.parametrize(
    "rqmc, anti, want",
    [
        ([1.5, 9.0], [1.2, 7.0], "rqmc+anti"),  # both clear of 1
        ([1.5, 9.0], [0.8, 7.0], "rqmc"),  # the refinement straddles 1
        ([0.7, 9.0], [1.2, 7.0], "mc"),  # RQMC itself straddles 1
    ],
)
def test_a_method_is_picked_only_when_its_interval_clears_one(rqmc, anti, want):
    assert compare.pick(_row(rqmc, anti), ["mc", "rqmc", "rqmc+anti"]) == want
