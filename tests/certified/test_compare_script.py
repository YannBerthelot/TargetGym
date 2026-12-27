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

- ``certified.AUTO`` is the rule's pick on the committed outputs
  (evidence/certified_compare), but where the owner decided otherwise ahead of
  the data: wind_turbine runs MC once MC reaches 1 % within minutes (owner,
  2026-12-25, audit item oracle-7);
- the docs' table of gains is the script's table of those outputs, so the
  page cannot drift from the evidence.

Oracles: an F table (F_{0.975}(30, 30) = 2.074, any statistics text's table),
hand-built rows, and the committed outputs themselves.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "certified_compare.py"
EVIDENCE = ROOT / "evidence" / "certified_compare"
DOCS = ROOT / "docs" / "certified-evaluation.md"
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


def test_identical_blocks_give_a_bootstrap_factor_of_one_inside_its_interval():
    blocks = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    f = compare.boot_factor(blocks, blocks)
    assert f["estimate"] == pytest.approx(1.0)
    lo, hi = f["interval"]
    assert lo < 1.0 < hi


def test_a_rare_large_cost_widens_the_bootstrap_interval_past_the_f_law():
    # 31 equal-spaced costs and one 100 times larger: the F law, which takes
    # the costs as normal, holds the slow error's variance far tighter than
    # resampling the blocks, which often leaves the large one out.
    import numpy as np

    slow = list(np.linspace(-1.0, 1.0, 31)) + [100.0]
    fast = list(np.linspace(-1.0, 1.0, 32))
    se = lambda b: float(np.std(b, ddof=1) / np.sqrt(len(b)))  # noqa: E731
    f = compare.factor(se(slow), 31, se(fast), 31)
    boot = compare.boot_factor(slow, fast)
    assert boot["estimate"] == pytest.approx(f["estimate"])
    assert boot["interval"][0] < f["interval"][0] / 10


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
    assert (
        compare.pick(_row(rqmc, anti_mc, anti_rqmc), ["mc", "rqmc", "rqmc+anti"])
        == want
    )


#: Where AUTO departs from the rule's pick, and the decision taken before the
#: data that sets it instead.
DECIDED = {"wind_turbine": "mc"}  # owner, 2026-12-25 (oracle-7): MC within minutes


def test_auto_is_the_rules_pick_on_the_committed_evidence():
    from target_gym import certified

    outputs = sorted(EVIDENCE.glob("*.json"))
    assert outputs
    wrong = []
    for path in outputs:
        d = json.loads(path.read_text())
        for s, row in d["scenarios"].items():
            want = DECIDED.get(d["task"]) or compare.pick(row, list(d["runs"]))
            got = certified._method(d["task"], "auto", s)
            if got != want:
                wrong.append(f"{d['task']}:{s} auto {got}, evidence {want}")
    assert not wrong, wrong


def test_the_docs_table_of_gains_is_the_committed_evidence():
    text = DOCS.read_text()
    start, end = compare.MARKERS
    shown = text[text.index(start) + len(start) : text.index(end)]
    assert shown == compare.table(EVIDENCE), (
        "regenerate: python scripts/certified_compare.py --table "
        "evidence/certified_compare --write docs/certified-evaluation.md"
    )
