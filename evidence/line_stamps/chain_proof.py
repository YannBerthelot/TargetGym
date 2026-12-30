"""Identity proof of one task between two commits, base and head, neither the
working tree: scripts/prove_identity.py's own dump, verdict and second_round,
run on two archived trees that both carry today's hasher (provenance.py), so
the stamps are taken one way. prove's data guard is left out: it protects
restamp's record edits, not the comparison. Usage:
  chain_proof.py REPO SCRIPT_TREE TASK BASE HEAD OUT"""

import datetime
import json
import os
import pathlib
import subprocess
import sys
import tempfile

repo, script_tree, task, base, head, out = sys.argv[1:7]
script_tree = pathlib.Path(script_tree)
sys.path.insert(0, str(script_tree / "scripts"))
import prove_identity as P  # noqa: E402


def git(*a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True).stdout


sha = {
    k: git("rev-parse", v).decode().strip() for k, v in (("base", base), ("head", head))
}
changed = sorted(
    set(git("diff", "--name-only", sha["base"], sha["head"]).decode().split())
    - {P.HASHER}
)
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    tmp = pathlib.Path(tmp)
    src = {}
    for k in ("base", "head"):
        (tmp / k).mkdir()
        subprocess.run(
            ["tar", "-x", "-C", str(tmp / k)],
            input=git("archive", sha[k], "src"),
            check=True,
        )
        (tmp / k / P.HASHER).write_bytes((script_tree / P.HASHER).read_bytes())
        src[k] = tmp / k / "src"
    b = P._run_dump(src["base"], tmp / "b.json", [task], {}, (0, 4))
    h = P._run_dump(src["head"], tmp / "h.json", [task], {}, (1, 4))
    need = P.second_round(P.verdict(b, h, changed))
    if need:
        for row, k, n, off in ((b, "base", "b2", 2), (h, "head", "h2", 3)):
            extra = P._run_dump(src[k], tmp / f"{n}.json", [task], need, (off, 4))
            row["tasks"][task]["programs"] |= extra["tasks"][task]["programs"]
    v = P.verdict(b, h, changed)
proof = {
    "label": f"chain-{task}",
    "base": sha["base"],
    "head": sha["head"],
    "hasher": "today's provenance.py in both trees",
    "date": datetime.date.today().isoformat(),
    "changed": changed,
    "second_round": need,
    **h["meta"],
    "tasks": v,
}
pathlib.Path(out).write_text(json.dumps(proof, indent=1, sort_keys=True) + "\n")
r = v[task]
print(
    json.dumps(
        {
            k: r[k]
            for k in ("moved", "parts", "differs", "by_rollouts", "proven", "reason")
        },
        indent=1,
    )
)
