"""The confirmation of the test split's exploratory figures (re-audit items
reaudit-s2r-2 and -3, owner answers "Claims + Holm" and "drand beacon round",
2026-12-26; docs/transfer-track.md, "The test results are exploratory, for
now").

Contract:
- ``stats.one_sided_p(estimate)``: the p-value of "the saving is above 0"
  from the t on the estimate's ``df`` (normal when None): ``1 - F(mean / se)``.
- ``stats.holm(ps, alpha)``: Holm's step-down procedure. Sort the p-values;
  the k-th smallest (from 1) is rejected while ``p <= alpha / (m - k + 1)``,
  and once one is not, no larger one is. Returns, in the input order,
  whether each null is rejected.
- ``confirmation.claims(figures)``: a claim for each (task, level, line) whose
  current 95 % interval lies above 0, and only those.
- ``confirmation.beacon_round(t)``: the first drand quicknet round published
  more than 24 h after ``t`` (genesis 1692803367, a round every 3 s: round
  ``r`` is published at ``genesis + (r - 1) * 3``).
- ``confirmation.seed(beacon)``: the first 32 bits of the round's randomness,
  after checking that the randomness is SHA-256 of the signature (the drand
  rule for an unchained chain) and that two relays agree.
"""

import hashlib

import pytest

from target_gym.transfer import confirmation, stats


def _estimate(mean, se, df):
    return stats.Estimate(mean, se, df, mean - 2 * se, mean + 2 * se)


def test_one_sided_p_reads_the_t_on_the_estimates_df():
    # t = 0.1 / 0.05 = 2 on 7 df. The closed form for odd df, with theta =
    # atan(2 / sqrt 7) and c = cos theta: P(T > 2) = (1 - A) / 2, A = (2 / pi)
    # (theta + sin theta c (1 + 2 c^2 / 3 + 8 c^4 / 15)) = 0.0428097.
    assert stats.one_sided_p(_estimate(0.1, 0.05, 7)) == pytest.approx(
        0.0428097, rel=1e-5
    )
    # Normal when df is None: P(Z > 2) = 0.0227501.
    assert stats.one_sided_p(_estimate(0.1, 0.05, None)) == pytest.approx(
        0.0227501, rel=1e-4
    )


def test_holm_steps_down_and_stops_at_the_first_kept_null():
    # m = 4, alpha 0.05: 0.005 <= 0.0125 rejected, 0.01 <= 0.016667 rejected,
    # 0.03 > 0.025 kept, so 0.04 is kept too, whatever its own bound.
    assert stats.holm([0.01, 0.04, 0.03, 0.005], 0.05) == [True, False, False, True]


def test_holm_rejects_nothing_when_the_smallest_p_misses_its_bound():
    # m = 2: 0.03 > 0.05 / 2 = 0.025, so neither is rejected.
    assert stats.holm([0.03, 0.9], 0.05) == [False, False]


def test_holm_on_the_bound_rejects():
    assert stats.holm([0.025, 0.05], 0.05) == [
        True,
        True,
    ]  # 0.025 <= 0.025, 0.05 <= 0.05


def test_a_claim_is_entered_only_where_the_interval_lies_above_zero():
    figures = {
        ("cstr", 1, "expert"): {"low": 0.01, "high": 0.2},
        ("cstr", 2, "expert"): {"low": -0.01, "high": 0.2},
        ("glass_furnace", 1, "mpc"): {"low": -0.3, "high": -0.1},
    }
    assert [c["key"] for c in confirmation.claims(figures)] == [["cstr", 1, "expert"]]


def test_the_beacon_round_is_the_first_one_a_day_after_the_commit():
    genesis = 1692803367
    # A commit at genesis + 1000 s: the round must be published after
    # genesis + 1000 + 86400 = genesis + 87400. Round r is published at
    # genesis + 3 (r - 1); 3 (r - 1) > 87400 first at r - 1 = 29134, r = 29135.
    assert confirmation.beacon_round(genesis + 1000) == 29135
    # A day after the commit falls exactly on round 6's time (genesis + 15):
    # round 6 is not after it, so the first round after it is 7.
    assert confirmation.beacon_round(genesis - 86400 + 15) == 7


def _relay(signature: bytes, round_: int = 7):
    return {"round": round_, "signature": signature.hex(),
            "randomness": hashlib.sha256(signature).hexdigest()}  # fmt: skip


def test_the_seed_is_the_first_32_bits_of_the_rounds_randomness():
    sig = bytes(range(48))
    want = int(hashlib.sha256(sig).hexdigest()[:8], 16)
    assert confirmation.seed([_relay(sig), _relay(sig)], 7) == want


def test_the_seed_refuses_disagreeing_relays_a_forged_randomness_or_another_round():
    good, other = _relay(bytes(range(48))), _relay(bytes(range(1, 49)))
    with pytest.raises(ValueError, match="relays disagree"):
        confirmation.seed([good, other], 7)
    forged = dict(good, randomness="00" * 32)
    with pytest.raises(ValueError, match="SHA-256"):
        confirmation.seed([forged, forged], 7)
    with pytest.raises(ValueError, match="round"):
        confirmation.seed([good, good], 8)
    with pytest.raises(ValueError, match="two relays"):
        confirmation.seed([good], 7)


def _saving(mean, se, df=7):
    return {
        "mean": mean,
        "se": se,
        "df": df,
        "low": mean - 2.5 * se,
        "high": mean + 2.5 * se,
    }


def test_test_figures_read_every_line_but_the_reference_and_the_studies_cells():
    # Contract: one figure per (task, level, line) of a record's test split,
    # the reference left out (it has no saving over itself); one per (task,
    # level, line) of a study's test split, from its suite cell, the
    # scenarios' cells being reports (owner, "Approve both", re-audit round
    # 3, item 6). Dev figures never count.
    rec = {"splits": {
        "test": {"1": {"reference": {"saving": None}, "expert": {"saving": _saving(0.1, 0.02)}}},
        "dev": {"1": {"expert": {"saving": _saving(0.3, 0.02)}}},
    }}  # fmt: skip
    study = {"splits": {"test": {"2": {"normal": {"saving": _saving(0.2, 0.05)},
                                       "suite": {"saving": _saving(0.2, 0.04)}}}}}  # fmt: skip
    out = confirmation.test_figures({"cstr": rec}, {("mpc", "glass_furnace"): study})
    assert sorted(out) == [("cstr", 1, "expert"), ("glass_furnace", 2, "mpc")]


def test_judging_applies_holm_to_the_claims_one_sided_p_values():
    # Two claims. On the new plants: t = 2 on 7 df, p = 0.0428097, and t = 4
    # on 7 df, p = 0.0025950 (the odd-df closed form). Holm at 0.05, m = 2:
    # 0.0025950 <= 0.025 rejected, then 0.0428097 <= 0.05 rejected.
    claims = [{"key": ["a", 1, "expert"]}, {"key": ["b", 1, "expert"]}]
    new = {
        ("a", 1, "expert"): _saving(0.1, 0.05),
        ("b", 1, "expert"): _saving(0.2, 0.05),
    }
    out = confirmation.judge(claims, new, 0.05)
    assert [r["p"] for r in out] == [
        pytest.approx(0.0428097, rel=1e-5),
        pytest.approx(0.0025950, rel=1e-4),
    ]
    assert [r["holds"] for r in out] == [True, True]
    # At 0.04 the larger p misses its bound 0.04 and only b holds.
    assert [r["holds"] for r in confirmation.judge(claims, new, 0.04)] == [False, True]


def test_judging_refuses_a_claim_the_confirmation_did_not_record():
    with pytest.raises(ValueError, match="no figure"):
        confirmation.judge([{"key": ["a", 1, "expert"]}], {}, 0.05)


# Re-audit round 4, item 6. Contract: level 0 is the design model, the same
# on every seed, so a level-0 figure is never claimed, whatever its interval.
def test_no_claim_is_entered_at_level_zero():
    figures = {("cstr", 0, "expert"): {"low": 0.1, "high": 0.2},
               ("cstr", 1, "expert"): {"low": 0.1, "high": 0.2}}  # fmt: skip
    assert [c["key"] for c in confirmation.claims(figures)] == [["cstr", 1, "expert"]]


# Re-audit round 4, item 7: the calibration check of the plan. Contract: for
# each task and level the reference's median gap on the new test plants is
# reported beside the current plants' interval for it (second to seventh
# plant), and whether the new median lies inside.
def test_the_calibration_check_compares_the_reference_median_gap():
    old = {"cstr": {"1": (0.01, 0.05)}}
    new = {"cstr": {"splits": {"test": {"1": {"reference": {"gap_median": 0.03}}}}},
           "hvac": {"splits": {"test": {"1": {"reference": {"gap_median": 0.5}}}}}}  # fmt: skip
    assert confirmation.calibration(old, new) == [
        {"task": "cstr", "level": 1, "low": 0.01, "high": 0.05, "median": 0.03,
         "inside": True},
    ]  # fmt: skip


def test_the_reference_interval_spans_its_second_to_seventh_plant():
    rec = {"splits": {"test": {"1": {"reference": {"plants": [
        {"gap": {"mean": g}} for g in (0.8, 0.1, 0.7, 0.2, 0.6, 0.3, 0.5, 0.4)]}}}}}  # fmt: skip
    assert confirmation.reference_intervals({"cstr": rec}) == {
        "cstr": {"1": (0.2, 0.7)}
    }


# Re-audit round 5 (owner, "Optional extra"). Contract: verify_signature says
# whether a signature is quicknet's for a round, checked against the chain's
# public key with the ``confirm`` extra, and None without the extra. The
# oracle is a real round as both public relays served it (2026-12-27).
_ROUND = 35199393
_SIGNATURE = (
    "81b0217464208b975ed35e26263244c241590a9955e6f00b47562e6523a9a4c1"
    "5681d4d56b747442acef388f262ccbb8"
)


def test_the_signature_check_accepts_quicknets_round_and_no_other():
    pytest.importorskip("py_ecc")
    assert confirmation.verify_signature(_ROUND, _SIGNATURE) is True
    assert confirmation.verify_signature(_ROUND + 1, _SIGNATURE) is False
    assert confirmation.verify_signature(_ROUND, "00" * 48) is False


def test_without_the_extra_the_signature_check_says_it_did_not_run(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "py_ecc", None)
    assert confirmation.verify_signature(_ROUND, _SIGNATURE) is None
