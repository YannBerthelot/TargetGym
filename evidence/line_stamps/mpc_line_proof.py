"""Identity proof of one task's observation-only MPC line between two commits,
for a task whose spec has no ``make_mpc`` (plane): scripts/prove_identity.py
stamps and compares ``mpc_line`` only beside an oracle, so its proof of such a
task never looks at the line.

Both commits are archived with today's hasher (provenance.py) and
prove_identity.py. In each tree this takes the line's stamp
(``provenance.mpc_line_fingerprint``) and the files that stamp hashes, and runs
prove_identity's ``episodes`` for the ``mpc_line`` part: the line's cold solve,
then warm ones, from the reset on the heaviest scenario, as bytes. The line is
proven when its episode digests are equal and error-free on both trees, and
every file that moved its stamp is one the line hashes.

    mpc_line_proof.py REPO SCRIPT_TREE TASK BASE HEAD OUT"""

import datetime
import json
import os
import pathlib
import subprocess
import sys
import tempfile

repo, script_tree, task, base, head, out = sys.argv[1:7]
script_tree = pathlib.Path(script_tree)
HASHER = "src/target_gym/provenance.py"
SCRIPT = "scripts/prove_identity.py"

DUMP = """
import json, pathlib, sys
src = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src)); sys.path.insert(0, str(src.parent / "scripts"))
import target_gym
assert pathlib.Path(target_gym.__file__).resolve().is_relative_to(src)
import prove_identity as P
from target_gym import provenance, registry
spec = registry.get(sys.argv[2])
fed = set()
original = provenance._digest_paths
def recording(paths):
    paths = list(paths)
    fed.update(str(pathlib.Path(p).resolve().relative_to(src.parent)) for p in paths)
    return original(paths)
provenance._digest_paths = recording
stamp = provenance.mpc_line_fingerprint(spec)
provenance._digest_paths = original
print("JSON" + json.dumps({"stamp": stamp, "feeds": sorted(fed),
                           "programs": P.episodes(spec, {"mpc_line"})}))
"""


def git(*a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True).stdout


sha = {
    k: git("rev-parse", v).decode().strip() for k, v in (("base", base), ("head", head))
}
changed = sorted(
    set(git("diff", "--name-only", sha["base"], sha["head"]).decode().split())
    - {HASHER}
)
row = {}
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    tmp = pathlib.Path(tmp)
    for k in ("base", "head"):
        (tmp / k).mkdir()
        tar = git("archive", sha[k], "src", "scripts")
        subprocess.run(["tar", "-x", "-C", str(tmp / k)], input=tar, check=True)
        for rel in (HASHER, SCRIPT):
            (tmp / k / rel).write_bytes((script_tree / rel).read_bytes())
        r = subprocess.run(
            [sys.executable, "-c", DUMP, str(tmp / k / "src"), task],
            capture_output=True,
            text=True,
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
        )
        got = [line for line in r.stdout.splitlines() if line.startswith("JSON")]
        if not got:
            raise SystemExit(f"{k}: {r.stderr[-800:]}")
        row[k] = json.loads(got[0][4:])
b, h = row["base"], row["head"]
names = sorted(set(b["programs"]) | set(h["programs"]))
values = [b["programs"].get(n) for n in names] + [h["programs"].get(n) for n in names]
reasons = []
if not names or any(v is None or str(v).startswith("error") for v in values):
    reasons.append("no clean mpc_line episodes to compare")
differs = [n for n in names if b["programs"].get(n) != h["programs"].get(n)]
if differs:
    reasons.append(f"{differs} differ")
moved_by = [f for f in changed if f in set(b["feeds"]) | set(h["feeds"])]
if b["stamp"] != h["stamp"] and not moved_by:
    reasons.append("the stamp moved, but no changed file feeds it")
proof = {
    "label": f"mpc-line-{task}",
    "base": sha["base"],
    "head": sha["head"],
    "hasher": "today's provenance.py and prove_identity.py in both trees",
    "date": datetime.date.today().isoformat(),
    "task": task,
    "moved": [b["stamp"], h["stamp"]],
    "moved_by": moved_by,
    "compared": {n: h["programs"].get(n) for n in names},
    "differs": differs,
    "proven": not reasons,
    "reason": "; ".join(reasons) or None,
}
pathlib.Path(out).write_text(json.dumps(proof, indent=1, sort_keys=True) + "\n")
print(
    json.dumps(
        {k: proof[k] for k in ("moved", "moved_by", "compared", "proven", "reason")},
        indent=1,
    )
)
