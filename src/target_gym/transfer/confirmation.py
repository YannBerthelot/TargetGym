"""The confirmation of the test split's exploratory figures (re-audit items
reaudit-s2r-2 and -3, owner answers "Claims + Holm" and "drand beacon round",
2026-12-26). docs/transfer-track.md, "The test results are exploratory, for
now", gives the plan; ``scripts/record_transfer.py claims``, ``beacon`` and
``confirm`` run it. No record part hashes this module; the claims store a
digest of this module and ``stats`` instead, so ``confirm`` judges them with
the code they were made with.

A claim is "this line's family saving over the reference is above 0" for one
task, level and line (a study's over the task's suite), entered only where the current test plants' 95 %
interval already lies above 0. The new test seed comes from a public drand
round that the claims fix when written, published more than a day later
and only after the claims' commit, so nobody sees the new seed while the
claims can still change by mistake. The guards are against such honest
slips, not a determined cheater (owner, 2026-12-28). The claims are
judged together by Holm's procedure at family-wise ``ALPHA``.
"""

from __future__ import annotations

import hashlib
import math

#: The family-wise error rate the claims are judged at.
ALPHA = 0.05
#: The League of Entropy's quicknet chain: its hash, first round's time and
#: period in seconds (https://drand.love). Its rounds are unchained, so a
#: round's randomness is SHA-256 of its signature.
QUICKNET = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS, PERIOD = 1692803367, 3
#: How long after the claims the round is published.
DELAY = 86400
#: The public relays ``scripts/record_transfer.py beacon`` reads, in order.
RELAYS = ("https://api.drand.sh", "https://drand.cloudflare.com")


def claims(figures: dict) -> list[dict]:
    """The claims from ``figures``, ``{(task, level, line): {"low", "high"}}``
    the current test plants' family saving intervals: one for each whose
    interval lies above 0, in sorted order, at levels 1 to 3 (level 0 is the
    design model, which no seed changes)."""
    return [
        {"key": list(key), "low": f["low"], "high": f["high"]}
        for key, f in sorted(figures.items())
        if f["low"] > 0 and key[1] != 0  # level 0 is the design model, on any seed
    ]


def beacon_round(t: float) -> int:
    """The first quicknet round published more than ``DELAY`` after ``t``:
    round ``r`` is published at ``GENESIS + (r - 1) * PERIOD``."""
    return math.floor((t + DELAY - GENESIS) / PERIOD) + 2


def seed(relays: list[dict], round_: int) -> int:
    """The new test seed from ``round_`` as one or more relays served it:
    the first 32 bits of its randomness, after checking that each relay
    served ``round_``, that the relays agree and that the randomness is
    SHA-256 of the signature. A determined forger is out of scope (owner,
    2026-12-28): the check catches a wrong or corrupted round."""
    if not relays:
        raise ValueError("the seed needs the round from a relay")
    if any(int(r["round"]) != round_ for r in relays):
        raise ValueError(f"a relay served another round than {round_}")
    if len({(r["signature"], r["randomness"]) for r in relays}) != 1:
        raise ValueError(f"the relays disagree on round {round_}")
    r = relays[0]
    if hashlib.sha256(bytes.fromhex(r["signature"])).hexdigest() != r["randomness"]:
        raise ValueError("the randomness is not SHA-256 of the signature")
    return int(r["randomness"][:8], 16)


def test_figures(records: dict, studies: dict | None = None) -> dict:
    """The test split's family saving figures: ``(task, level, line)`` for
    each line of a record but the reference, and the same for each level of
    a study (``studies`` keyed ``(line, task)``), from the study's suite
    cell: one claim per task and level, the scenarios' cells being reports."""
    out = {}
    for task, rec in sorted(records.items()):
        for level, rows in rec["splits"].get("test", {}).items():
            for line, row in rows.items():
                s = row.get("saving")
                if line != "reference" and isinstance(s, dict):
                    out[(task, int(level), line)] = s
    for (line, task), st in sorted((studies or {}).items()):
        for level, cells in st["splits"].get("test", {}).items():
            s = cells.get("suite", {}).get("saving")
            if not isinstance(s, dict):
                continue
            key = (task, int(level), line)
            if key in out:
                raise ValueError(f"{key} is both a record's line and a study's")
            out[key] = s
    return out


def judge(claims: list[dict], figures: dict, alpha: float = ALPHA) -> list[dict]:
    """Each claim with its one-sided p-value on the new test plants'
    ``figures`` and whether it holds under Holm's procedure at ``alpha``."""
    from target_gym.transfer import stats

    ps = []
    for c in claims:
        f = figures.get(tuple(c["key"]))
        if f is None:
            raise ValueError(f"claim {c['key']} has no figure on the new test plants")
        e = stats.Estimate(f["mean"], f["se"], f["df"], f["low"], f["high"])
        ps.append(stats.one_sided_p(e))
    holds = stats.holm(ps, alpha)
    return [dict(c, p=p, holds=h) for c, p, h in zip(claims, ps, holds, strict=True)]


def reference_intervals(records: dict) -> dict:
    """``{task: {level: (low, high)}}``: the second and seventh of the
    reference's eight test plants' gaps, the interval the median gap on new
    plants is checked against (the plan's calibration check)."""
    out = {}
    for task, rec in sorted(records.items()):
        for level, rows in rec.get("splits", {}).get("test", {}).items():
            plants = rows.get("reference", {}).get("plants")
            if plants and len(plants) == 8:
                gaps = sorted(p["gap"]["mean"] for p in plants)
                out.setdefault(task, {})[level] = (gaps[1], gaps[6])
    return out


def calibration(intervals: dict, records: dict) -> list[dict]:
    """For each task and level of ``intervals`` (the current plants'), the
    reference's median gap on the new test plants of ``records`` and whether
    it lies inside. For eight plants drawn alike, the second and seventh of
    one draw hold the family's median 238/256 = 93 % of the time, but a new
    draw's median about 83 % of the time (the rate a pass reads here; 400,000
    simulated pairs, re-audit round 5, item 4), so the check is a calibration
    report, not a test."""
    out = []
    for task, levels in sorted(intervals.items()):
        for level, (low, high) in sorted(levels.items()):
            row = records.get(task, {}).get("splits", {}).get("test", {}).get(level)
            if not row or "reference" not in row:
                continue
            median = row["reference"]["gap_median"]
            out.append({"task": task, "level": int(level), "low": low, "high": high,
                        "median": median, "inside": low <= median <= high})  # fmt: skip
    return out
