"""One comparison for every reader of a stamp: is a recorded stamp still good?

A stamp (``target_gym.provenance``) says which code a record, a frozen
reference or a frozen manifest was made on. Readers compare the recorded stamp
with the tree's, and a recorded stamp is in one of four states:

- ``CURRENT``: it is the tree's.
- ``PROVEN``: it moved, and stored identity proofs (``data/identity_proofs``,
  written by ``scripts/prove_identity.py``) show each move left the
  computation bit-identical: each proof's ``moved`` holds the old and the new
  stamp of a proven task.
- ``ON_PURPOSE``: it moved because the behaviour was changed on purpose, and
  the change is listed by name, with its booked recording, in the integration
  branch's file (:data:`INTEGRATION`).
- ``STALE``: anything else. The reader refuses it or drops the number.

Proven and listed stamps are accepted only on the integration branch, which is
the tree that carries :data:`INTEGRATION`. The file names its branch; main and
a release never carry it (``scripts/release_check.py`` refuses a release with
it, and the tests refuse it on main), so there every moved stamp is stale. At
the gate to main the proven tasks are stamped again, the listed ones get a new
version and are recorded once, and the file is deleted (owner, 2027-01-02:
stamps and records are due on main only).

Stamps are named as the proofs name them: ``env`` (the plant), ``expert``,
``oracle``, ``mpc_line``, ``v1.plant``, ``v1.scoring``, ``v1.reference``; a
transfer record's parts as ``transfer.<part>``, which only the list can cover.

Kept out of every fingerprint, like ``api.py``: it reads stamps, it is no part
of what they describe.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import pathlib
import subprocess

__all__ = ["CURRENT", "ON_PURPOSE", "PROVEN", "STALE", "INTEGRATION", "PROOFS"]
__all__ += ["accepted", "branch", "plant_files", "proven", "seen_as", "seen_row"]
__all__ += ["state"]

_ROOT = pathlib.Path(__file__).resolve().parent
PROOFS = _ROOT / "data" / "identity_proofs"
#: Present on the integration branch only. Outside ``data/``, so that listing a
#: change does not make ``prove_identity.py`` refuse a proof.
INTEGRATION = _ROOT / "integration_branch.json"

CURRENT, PROVEN, ON_PURPOSE, STALE = "current", "proven", "changed on purpose", "stale"


def _key(path: pathlib.Path) -> tuple:
    """``path`` and a digest of its bytes: an edited file is read again, even
    one whose modification time did not move."""
    if not path.is_file():
        return (str(path),)
    return (str(path), hashlib.sha256(path.read_bytes()).hexdigest())


@functools.lru_cache(maxsize=1)
def _git(*args: str) -> str | None:
    try:
        run = subprocess.run(
            ["git", *args], cwd=_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return run.stdout.strip() if run.returncode == 0 else None


def branch() -> str | None:
    """The branch this tree is built for: in CI, a pull request's base branch
    or the pushed branch (None for a tag); elsewhere the checked-out branch.
    None when it cannot be told (a detached head, no git): then every moved
    stamp is stale."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        if os.environ.get("GITHUB_REF_TYPE") == "tag":
            return None
        got = os.environ.get("GITHUB_BASE_REF") or os.environ.get("GITHUB_REF_NAME")
        return got or None
    got = _git("rev-parse", "--abbrev-ref", "HEAD")
    return None if got in (None, "", "HEAD") else got


def _on(listed: str) -> bool:
    """Whether the tree is on the integration branch ``listed``: ``branch`` is
    it, or, outside CI, a branch other than main that holds its remote head (a
    working branch cut from it)."""
    got = branch()
    if not listed or got in (None, "main", "master"):
        return False
    if got == listed:
        return True
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return False
    return _git("merge-base", "--is-ancestor", f"origin/{listed}", "HEAD") == ""


def _same_run(pinned, ran_at) -> bool:
    if pinned is None:
        return True
    return bool(ran_at) and (
        str(ran_at).startswith(pinned) or pinned.startswith(str(ran_at))
    )


@functools.lru_cache(maxsize=8)
def _edges(proofs: tuple, integration: tuple) -> tuple[dict, str]:
    """``{(task, stamp, old): {new: (how, pinned)}}``, ``how`` PROVEN or
    ON_PURPOSE and ``pinned`` the commit a listed move's record ran at (None for
    a proof), from the proofs in ``proofs`` and the list in ``integration``
    (each a ``_key``); and the branch the list names."""
    edges: dict = {}

    def add(task, stamp, old, new, how, pinned=None):
        got = edges.setdefault((task, stamp, old), {})
        if got.get(new, (None,))[0] != PROVEN:  # a proof is the stronger evidence
            got[new] = (how, pinned)

    for name, *_ in proofs:
        proof = json.loads(pathlib.Path(name).read_text())
        if proof.get("dirty", True):  # proven on uncommitted code: no proof
            continue
        for task, result in proof.get("tasks", {}).items():
            if result.get("proven") is not True:
                continue
            for stamp, (old, new) in result.get("moved", {}).items():
                if old is not None:  # a first stamp proves no move
                    add(task, stamp, old, new, PROVEN)
    listed = {}
    if len(integration) > 1:
        listed = json.loads(pathlib.Path(integration[0]).read_text())
        for entry in listed.get("changed_on_purpose", ()):
            pinned = entry.get("ran_at")
            if entry["recorded"] is None and not pinned:
                continue  # an unstamped record is named by the commit it ran at
            add(
                entry["task"],
                entry["stamp"],
                entry["recorded"],
                entry["now"],
                ON_PURPOSE,
                pinned,
            )
    return edges, listed.get("branch", "")


def state(
    task: str,
    stamp: str,
    recorded,
    now,
    *,
    ran_at: str | None = None,
    proofs: pathlib.Path | None = None,
    integration: pathlib.Path | None = None,
) -> str:
    """The state of ``task``'s stamp ``stamp`` recorded as ``recorded`` when the
    tree's is ``now``; ``ran_at`` is the commit the record ran at, which a
    listed move may be pinned to. A chain of proven and listed moves from
    ``recorded`` to ``now`` counts; it is ``ON_PURPOSE`` when any link is
    listed. Off the integration branch the file names (main, a release, a
    detached head) only ``CURRENT`` and ``STALE``."""
    if recorded == now:
        return CURRENT
    integration = INTEGRATION if integration is None else pathlib.Path(integration)
    if not integration.is_file():
        return STALE
    proofs = PROOFS if proofs is None else pathlib.Path(proofs)
    files = tuple(_key(p) for p in sorted(proofs.glob("*.json")))
    edges, listed = _edges(files, _key(integration))
    if not _on(listed):
        return STALE
    best: dict = {recorded: PROVEN}
    todo = [recorded]
    while todo:
        at = todo.pop()
        for new, (how, pinned) in edges.get((task, stamp, at), {}).items():
            if not _same_run(pinned, ran_at):
                continue
            got = PROVEN if how == PROVEN and best[at] == PROVEN else ON_PURPOSE
            if new not in best or (best[new] == ON_PURPOSE and got == PROVEN):
                best[new] = got
                todo.append(new)
    return best.get(now, STALE)


def accepted(task: str, stamp: str, recorded, now, **where) -> bool:
    """Whether a guard lets the recorded stamp pass (a test, ``v1.make``): any
    state but ``STALE``."""
    return state(task, stamp, recorded, now, **where) != STALE


def proven(task: str, stamp: str, recorded, now, **where) -> bool:
    """Whether a number recorded on ``recorded`` still reads as current:
    ``CURRENT`` or ``PROVEN``. A move changed on purpose is no longer the
    recorded number's: a reader marks it, or drops the number."""
    return state(task, stamp, recorded, now, **where) in (CURRENT, PROVEN)


def seen_as(task: str, stamp: str, recorded, now, **where):
    """``recorded`` when it is :func:`proven`, else ``now``: the tree's stamp as
    a reader of numbers that compares for equality should see it."""
    return recorded if proven(task, stamp, recorded, now, **where) else now


def seen_row(task: str, row: dict, fingerprints: dict, **where) -> dict:
    """``fingerprints`` (``provenance.fingerprints``) as a reader of the
    record row ``row``, which stores ``<part>_fingerprint``, should see them
    (:func:`seen_as`): a part whose move is proven reads as the row's."""
    return {
        part: seen_as(task, part, row.get(f"{part}_fingerprint"), fp, **where)
        for part, fp in fingerprints.items()
    }


def plant_files(spec) -> list[pathlib.Path]:
    """The files task ``spec`` declares its physics in: every module of its
    folders (``spec.plant``) and its ``fingerprint_sources``, less controller
    and rendering modules, which no plant stamp hashes."""
    from target_gym import provenance

    paths = [p for d in spec.plant for p in sorted((_ROOT / d).glob("*.py"))]
    paths += [_ROOT / rel for rel in spec.fingerprint_sources]
    return sorted(
        {
            p
            for p in paths
            if not p.name.startswith("rendering") and provenance._side(p) is None
        },
        key=str,
    )
