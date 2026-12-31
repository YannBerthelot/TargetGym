"""Audit every re-stamp made on an identity proof (pilot, 2026-12-31): how many
programs and episodes each proof compared for each part the proof stamped.

1. Each proof in data/identity_proofs: for each task proven, each part in the
   task's ``parts`` and the count of compared names of that part.
2. Each v1 record line that carries a stamp: every proof hop where the line's
   stamp moved (by today's hasher, at the proof's base and head), and how many
   of the line's own programs (``mpc_line/*`` for the MPC line, ``expert/*`` for
   the expert's) that proof compared for the task. The hops are the proofs
   whose base follows the line's commit (backfill.py's carry), and the line's
   ``restamped`` proofs from evidence/line_stamps.

A hop that moved a line's stamp and compared 0 of the line's programs leaves the
line unproven.

    python evidence/line_stamps/audit.py REPO SCRATCH PYTHON > audit.json"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
_stdout, sys.stdout = sys.stdout, open("/dev/null", "w")
import backfill as B  # noqa: E402

sys.stdout = _stdout
sys.path.insert(0, str(B.ROOT / "scripts"))
from prove_identity import PART_OF  # noqa: E402

HERE = pathlib.Path(__file__).parent
LINE_PART = {"mpc": "mpc_line", "expert": "expert"}


def counts(compared: dict) -> dict:
    out = {}
    for name in compared:
        part = PART_OF.get(name.split("/")[0])
        out[part] = out.get(part, 0) + 1
    return out


report = {"proofs": {}, "lines": {}}
for p in B.proofs:
    rows = {}
    for t, r in p["tasks"].items():
        if r["proven"] and r["moved"]:
            c = counts(r["compared"])
            rows[t] = {part: c.get(part, 0) for part in r["parts"]}
    report["proofs"][p["label"]] = rows

evidence = {}
for path in sorted(HERE.glob("*.json")):
    if path.name in ("backfill.json", "audit.json"):
        continue
    d = json.loads(path.read_text())
    evidence[d["label"]] = d

for t, rec in B.recs.items():
    for line in LINE_PART:
        got = rec["lines"].get(line)
        if not got or "fingerprint" not in got:
            continue
        hops = []
        for p in B.proofs:
            if not B.ancestor(got["commit"], p["base"]):
                continue
            b, h = B.stamps(p["base"])[t][line], B.stamps(p["head"])[t][line]
            if b != h:
                r = p["tasks"].get(t, {})
                n = counts(r.get("compared", {})).get(LINE_PART[line], 0)
                hops.append(
                    {"proof": p["label"], "compared": n, "proven": r.get("proven")}
                )
        for label in (got.get("restamped") or {}).get("proofs", []):
            d = evidence.get(label)
            if d is None:
                continue
            r = d["tasks"][t] if "tasks" in d else d
            n = counts(r.get("compared", {})).get(LINE_PART[line], 0)
            hops.append({"proof": label, "compared": n, "proven": r.get("proven")})
        report["lines"][f"{t}.{line}"] = {
            "commit": got["commit"][:8],
            "hops": hops,
            "unproven": [h["proof"] for h in hops if h["compared"] == 0],
        }
print(json.dumps(report, indent=1))
