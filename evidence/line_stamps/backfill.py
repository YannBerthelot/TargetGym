"""The first stamps of the v1 records' expert and MPC lines (owner, 2026-12-27,
"Stamp the record lines"), run once on 2026-12-27; backfill.json is this script's output.

A line was recorded at a commit before lines carried stamps. The line's stamp at that
commit is computed with today's hasher (src/target_gym/provenance.py, copied
into a worktree of the commit), and carried through each identity proof in
data/identity_proofs, in the order of the proofs' base commits: the stamp must
equal the proof's base stamp (no unproven move before the proof), and moves to
the proof's head stamp where the proof proves the task. A line is current when
the carried stamp is today's. A current line is stamped with today's
fingerprint, and any other line with the stamp at the commit the line was recorded at.

    python evidence/line_stamps/backfill.py REPO SCRATCH PYTHON > backfill.json

SCRATCH holds a worktree per commit; remove the worktrees after."""

import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1])
SCR = pathlib.Path(sys.argv[2])
PY = sys.argv[3]
KIND = {"expert": "expert_fingerprint", "mpc": "mpc_line_fingerprint"}
recs = {
    p.stem: json.loads(p.read_text())
    for p in sorted((ROOT / "src/target_gym/data/v1_records").glob("*.json"))
}
proofs = sorted(
    (
        json.loads(p.read_text())
        for p in (ROOT / "src/target_gym/data/identity_proofs").glob("*.json")
    ),
    key=lambda p: int(
        subprocess.run(
            ["git", "log", "-1", "--format=%ct", p["base"]],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout
    ),
)


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def ct(c):
    return int(git("log", "-1", "--format=%ct", c).stdout)


def ancestor(a, b):
    return git("merge-base", "--is-ancestor", a, b).returncode == 0 or ct(a) <= ct(b)


cache = {}


def stamps(commit):
    if commit in cache:
        return cache[commit]
    if commit == "HEAD":
        tree = ROOT
    else:
        tree = SCR / f"bf-{commit[:8]}"
        if not tree.exists():
            git("worktree", "add", "-q", "--detach", str(tree), commit)
        shutil.copy(
            ROOT / "src/target_gym/provenance.py", tree / "src/target_gym/provenance.py"
        )
    code = f"""
import json
from target_gym import provenance as P, registry
out = {{}}
for t in {sorted(recs)!r}:
    out[t] = {{}}
    for line, fn in {KIND!r}.items():
        try: out[t][line] = getattr(P, fn)(registry.get(t))
        except Exception as e: out[t][line] = "ERR " + type(e).__name__
print("JSON" + json.dumps(out))
"""
    r = subprocess.run(
        [PY, "-c", code],
        cwd=tree,
        env={
            "PYTHONPATH": str(tree / "src"),
            "PATH": "/usr/bin:/bin",
            "JAX_PLATFORMS": "cpu",
        },
        capture_output=True,
        text=True,
    )
    got = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
    cache[commit] = json.loads(got[0][4:]) if got else {"_err": r.stderr[-400:]}
    return cache[commit]


now = stamps("HEAD")
out = {}
for t, rec in recs.items():
    out[t] = {}
    for line in KIND:
        if line not in rec["lines"]:
            continue
        c = rec["lines"][line]["commit"]
        s = stamps(c)
        if "_err" in s:
            out[t][line] = {"err": s["_err"]}
            continue
        cur, why, at = s[t][line], [], s[t][line]
        for p in proofs:
            if not ancestor(c, p["base"]):
                continue
            b, h = stamps(p["base"])[t][line], stamps(p["head"])[t][line]
            if cur != b:
                why.append(f"moved before proof {p['label']}")
                break
            r = p["tasks"].get(t)
            if h != b and not (r and r["proven"]):
                why.append(f"moved in {p['label']}, not proven")
                break
            cur = h
        if not why and cur != now[t][line]:
            why.append("moved after the last proof")
        out[t][line] = {"at": at, "now": now[t][line], "current": not why, "why": why}
print(json.dumps(out, indent=1))
