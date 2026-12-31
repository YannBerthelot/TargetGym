"""Stamp the expert and MPC lines of records made before lines carried stamps
(#472), when their code is today's (pilot, 2026-12-29).

A line with no ``fingerprint`` is stamped as backfill.py stamps one: its stamp
at the commit it was recorded at, by today's hasher, carried through the
identity proofs whose base follows that commit, must be today's. Such a line
gets today's fingerprint. Any other line is listed with its reason and left
unstamped, so it reads stale until a proof or a re-record.

    python evidence/line_stamps/stamp_unstamped.py REPO SCRATCH PYTHON TASK...

SCRATCH holds a worktree per commit; remove the worktrees after."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
TASKS = sys.argv[4:]
del sys.argv[4:]
# Importing backfill.py runs it over every record; its report is not needed.
_stdout, sys.stdout = sys.stdout, open("/dev/null", "w")
import backfill as B  # noqa: E402

sys.stdout = _stdout

for task in TASKS:
    path = B.ROOT / "src/target_gym/data/v1_records" / f"{task}.json"
    rec = json.loads(path.read_text())
    for line in B.KIND:
        got = rec["lines"].get(line)
        if got is None or "fingerprint" in got:
            continue
        r = B.out[task][line]
        if r.get("current"):
            got["fingerprint"] = r["now"]
            print(
                f"{task} {line}: stamped {r['now']} (recorded at {got['commit'][:8]})"
            )
        else:
            print(f"{task} {line}: left unstamped: {r.get('why') or r.get('err')}")
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
