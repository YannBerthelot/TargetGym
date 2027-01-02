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
import json
import pathlib

__all__ = ["CURRENT", "ON_PURPOSE", "PROVEN", "STALE", "INTEGRATION", "PROOFS"]
__all__ += ["accepted", "plant_files", "seen_as", "state"]

_ROOT = pathlib.Path(__file__).resolve().parent
PROOFS = _ROOT / "data" / "identity_proofs"
#: Present on the integration branch only. Outside ``data/``, so that listing a
#: change does not make ``prove_identity.py`` refuse a proof.
INTEGRATION = _ROOT / "integration_branch.json"

CURRENT, PROVEN, ON_PURPOSE, STALE = "current", "proven", "changed on purpose", "stale"


def _stat(path: pathlib.Path) -> tuple:
    return (str(path), path.stat().st_mtime_ns) if path.is_file() else (str(path),)


@functools.lru_cache(maxsize=8)
def _edges(proofs: tuple, integration: tuple) -> dict:
    """``{(task, stamp, old): {new: how}}``, ``how`` PROVEN or ON_PURPOSE, from
    the proofs in ``proofs`` and the list in ``integration`` (each a ``_stat``,
    so an edited file is read again)."""
    edges: dict = {}

    def add(task, stamp, old, new, how):
        got = edges.setdefault((task, stamp, old), {})
        if got.get(new) != PROVEN:  # a proof is the stronger evidence
            got[new] = how

    for name, *_ in proofs:
        proof = json.loads(pathlib.Path(name).read_text())
        if proof.get("dirty", True):  # proven on uncommitted code: no proof
            continue
        for task, result in proof.get("tasks", {}).items():
            if result.get("proven") is not True:
                continue
            for stamp, (old, new) in result.get("moved", {}).items():
                add(task, stamp, old, new, PROVEN)
    if len(integration) > 1:
        listed = json.loads(pathlib.Path(integration[0]).read_text())
        for entry in listed.get("changed_on_purpose", ()):
            add(
                entry["task"],
                entry["stamp"],
                entry["recorded"],
                entry["now"],
                ON_PURPOSE,
            )
    return edges


def state(
    task: str,
    stamp: str,
    recorded,
    now,
    *,
    proofs: pathlib.Path | None = None,
    integration: pathlib.Path | None = None,
) -> str:
    """The state of ``task``'s stamp ``stamp`` recorded as ``recorded`` when the
    tree's is ``now``. A chain of proven and listed moves from ``recorded`` to
    ``now`` counts; it is ``ON_PURPOSE`` when any link is listed. Without the
    integration file (main, a release) only ``CURRENT`` and ``STALE``."""
    if recorded == now:
        return CURRENT
    integration = INTEGRATION if integration is None else pathlib.Path(integration)
    if not integration.is_file():
        return STALE
    proofs = PROOFS if proofs is None else pathlib.Path(proofs)
    files = tuple(_stat(p) for p in sorted(proofs.glob("*.json")))
    edges = _edges(files, _stat(integration))
    best: dict = {recorded: PROVEN}
    todo = [recorded]
    while todo:
        at = todo.pop()
        for new, how in edges.get((task, stamp, at), {}).items():
            got = PROVEN if how == PROVEN and best[at] == PROVEN else ON_PURPOSE
            if new not in best or (best[new] == ON_PURPOSE and got == PROVEN):
                best[new] = got
                todo.append(new)
    return best.get(now, STALE)


def accepted(task: str, stamp: str, recorded, now, **where) -> bool:
    """Whether a reader takes the recorded stamp: any state but ``STALE``."""
    return state(task, stamp, recorded, now, **where) != STALE


def seen_as(task: str, stamp: str, recorded, now, **where):
    """``recorded`` when it is accepted, else ``now``: the tree's stamp as a
    reader that compares for equality should see it."""
    return recorded if accepted(task, stamp, recorded, now, **where) else now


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
