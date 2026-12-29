"""Re-stamp a v1 record's MPC line in place on a chain of identity proofs (owner,
2026-12-29, "Re-stamp on proof").

The MPC lines of overhead_crane, reactor and wind_turbine were stale only because
oracles/aircraft_setpoint.py joined the shared solver folder, which every
oracle stamp hashes, though only the aircraft lines import it. A chain proof
(chain-TASK.json beside this script, from chain_proof.py on bob) compares the
task at the line's commit with 63bbaeaf, the base of proof digest-v2, using
scripts/prove_identity.py's own dump and verdict on two archived trees that
both carry today's hasher. The proofs in data/identity_proofs carry the stamp on
from 63bbaeaf to today, as backfill.py does.

The line is re-stamped when every check holds:

- the chain proof's base is the line's commit, and its head is 63bbaeaf;
- the MPC line's and the oracle's episodes were compared, and nothing differs;
- every refusal names only a derived stamp (charter, v1), which no line stamp
  includes;
- the chain proof's head stamp is the line's stamp at 63bbaeaf, by today's hasher;
- carried through the proofs, that stamp is today's.

    python evidence/line_stamps/chain_restamp.py REPO SCRATCH PYTHON TASK...

SCRATCH holds a worktree per commit; remove the worktrees after."""

import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
TASKS = sys.argv[4:]
del sys.argv[4:]
# backfill.py computes the stamps by commit and orders the proofs; importing it
# runs it, so its report goes to a file nobody reads.
_stdout, sys.stdout = sys.stdout, open("/dev/null", "w")
import backfill as B  # noqa: E402

sys.stdout = _stdout

HEAD_OF_CHAIN = "63bbaeaf7f513e12f5bb66c0a95fbe49dbf27bc7"
HERE = pathlib.Path(__file__).parent
DERIVED = ("charter.", "v1.")


def checked(task: str) -> tuple[str, str, list[str]]:
    """``(old stamp, new stamp, proof labels)`` for ``task``'s MPC line, or
    SystemExit naming the check that failed."""
    proof = json.loads((HERE / f"chain-{task}.json").read_text())
    line = B.recs[task]["lines"]["mpc"]
    r = proof["tasks"][task]
    fail = []
    if proof["base"] != line["commit"] or proof["head"] != HEAD_OF_CHAIN:
        fail.append("the chain proof does not run from the line's commit to 63bbaeaf")
    if not {"mpc_line/episode", "oracle/episode"} <= set(r["compared"]) or r["differs"]:
        fail.append(f"compared {sorted(r['compared'])}, differs {r['differs']}")
    for reason in filter(None, (r["reason"] or "").split("; ")):
        if not reason.startswith(DERIVED):
            fail.append(f"refused: {reason}")
    at = B.stamps(line["commit"])[task]["mpc"]
    if r["moved"]["mpc_line"] != [at, B.stamps(HEAD_OF_CHAIN)[task]["mpc"]]:
        fail.append(f"chain proof moved {r['moved']['mpc_line']}, not from {at}")
    cur, labels = r["moved"]["mpc_line"][1], [proof["label"]]
    for p in B.proofs:
        if not B.ancestor(HEAD_OF_CHAIN, p["base"]):
            continue
        b, h = B.stamps(p["base"])[task]["mpc"], B.stamps(p["head"])[task]["mpc"]
        pr = p["tasks"].get(task)
        if cur != b or (h != b and not (pr and pr["proven"])):
            fail.append(f"the stamp does not carry through proof {p['label']}")
            break
        cur = h
        labels.append(p["label"])
    if cur != B.now[task]["mpc"]:
        fail.append(f"carried to {cur}, today's is {B.now[task]['mpc']}")
    if fail:
        raise SystemExit(f"{task}: " + "; ".join(fail))
    return line.get("fingerprint"), cur, labels


for task in TASKS:
    old, new, labels = checked(task)
    path = B.ROOT / "src/target_gym/data/v1_records" / f"{task}.json"
    rec = json.loads(path.read_text())
    rec["lines"]["mpc"]["fingerprint"] = new
    rec["lines"]["mpc"]["restamped"] = {
        "on": datetime.date.today().isoformat(),
        "from": old,
        "proofs": labels,
        "note": "owner, 2026-12-29: re-stamp on proof. The line moved only by "
        "oracles/aircraft_setpoint.py joining the shared solver folder; the line's "
        "episodes and programs are identical along the chain "
        "(evidence/line_stamps/chain_restamp.py).",
    }
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"{task}: mpc {old} -> {new} by {' + '.join(labels)}")
