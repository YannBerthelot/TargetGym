"""The confirmation of the test split's exploratory figures (re-audit items
reaudit-s2r-2 and -3, owner answers "Claims + Holm" and "drand beacon round",
2026-12-26). docs/transfer-track.md, "The test results are exploratory, for
now", gives the plan; ``scripts/record_transfer.py claims``, ``beacon`` and
``confirm`` run it. Not hashed into any fingerprint.

A claim is "this line's family saving over the reference is above 0" for one
task, level and line (a study's over the task's suite), entered only where the current test plants' 95 %
interval already lies above 0. The new test seed comes from a public drand
round fixed by the pushed commit of the claims and published a day after
that commit, so nobody can know it, or choose it, while the claims can still
change. The claims are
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
#: The public relays ``scripts/record_transfer.py beacon`` and ``confirm`` read.
RELAYS = ("https://api.drand.sh", "https://drand.cloudflare.com")
#: quicknet's group public key (a G2 point) and its signature scheme
#: (``bls-unchained-g1-rfc9380``), as its relays serve them at ``/info``: a
#: round's signature is a G1 point on SHA-256 of the round, 8 bytes big-endian.
PUBLIC_KEY = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3a"
    "c6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5"
    "a6e9c76a4bc09e76eae8991ef5ece45a"
)
DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"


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
    """The new test seed from ``round_`` as at least two relays served it:
    the first 32 bits of its randomness, after checking that the relays
    agree, that each served ``round_`` and that the randomness is SHA-256 of
    the signature. :func:`verify_signature` checks the signature itself
    against the chain's public key where the ``confirm`` extra is installed."""
    if len(relays) < 2:
        raise ValueError("the seed needs the round from two relays")
    if any(int(r["round"]) != round_ for r in relays):
        raise ValueError(f"a relay served another round than {round_}")
    if len({(r["signature"], r["randomness"]) for r in relays}) != 1:
        raise ValueError(f"the relays disagree on round {round_}")
    r = relays[0]
    if hashlib.sha256(bytes.fromhex(r["signature"])).hexdigest() != r["randomness"]:
        raise ValueError("the randomness is not SHA-256 of the signature")
    return int(r["randomness"][:8], 16)


def verify_signature(round_: int, signature: str) -> bool | None:
    """Whether ``signature`` (hex) is quicknet's BLS signature of ``round_``,
    None without the ``confirm`` extra (py_ecc; owner, "Optional extra",
    re-audit round 5). About 3 s a check, in pure Python."""
    try:
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.bls.point_compression import decompress_G1, decompress_G2
        from py_ecc.optimized_bls12_381 import G2, pairing
    except ImportError:
        return None
    key = bytes.fromhex(PUBLIC_KEY)
    try:
        sig = decompress_G1(int.from_bytes(bytes.fromhex(signature), "big"))
        pk = decompress_G2(
            (int.from_bytes(key[:48], "big"), int.from_bytes(key[48:], "big"))
        )
    except ValueError:  # not a point on the curve
        return False
    msg = hashlib.sha256(int(round_).to_bytes(8, "big")).digest()
    return pairing(G2, sig) == pairing(pk, hash_to_G1(msg, DST, hashlib.sha256))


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
