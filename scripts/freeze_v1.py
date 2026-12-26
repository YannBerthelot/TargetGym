"""Freeze a task: ``TargetGym/<task>-v1``, or its next version (task protocol,
item 9).

    uv run python scripts/freeze_v1.py reactor
    uv run python scripts/freeze_v1.py reactor --next-version

Run once per task, on a clean checkout of the commit it freezes at, when the
task has the protocol's nine items. A scored task needs its v1 record
(``scripts/record_v1.py``) on this tree, with every baseline and the room
(``target_gym.v1.ready``). It writes ``src/target_gym/data/v1/<task>.json``,
the manifest that registers the Gymnasium ID and arms the guard
(``tests/test_v1_freeze.py``). Commit that file on its own.

A frozen task is refused unless ``--next-version`` is given: its change is then
frozen as ``<task>-v<n+1>`` in ``data/v1/<task>-v<n+1>.json``, which retires
``-v<n>``. The newest release tag whose tree ships the retired version's
manifest is the release that keeps running it, and the retired ID's error names
it. A version no release ships is refused: whether it changes in place is the
owner's call.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from target_gym import v1  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


_RELEASE = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


def newest_release(tags: list[str]) -> str | None:
    """The newest release among git ``tags``, as its minor line (``"0.9"``):
    only ``vX.Y.Z`` tags are releases, and they compare as numbers."""
    found = [tuple(map(int, m.groups())) for m in map(_RELEASE.fullmatch, tags) if m]
    return "%d.%d" % max(found)[:2] if found else None


def _shipped_by(manifest: pathlib.Path) -> str | None:
    """The newest release whose tree holds ``manifest``."""
    rel = manifest.relative_to(ROOT).as_posix()
    tags = _git("tag", "--list", "v*").split()
    return newest_release(
        [
            t
            for t in tags
            if subprocess.run(
                ["git", "cat-file", "-e", f"{t}:{rel}"], cwd=ROOT, capture_output=True
            ).returncode
            == 0
        ]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=sorted(REGISTRY))
    parser.add_argument(
        "--next-version",
        action="store_true",
        help="freeze a frozen task's change as its next version, retiring this one",
    )
    args = parser.parse_args(argv)
    if _git("status", "--porcelain", "--untracked-files=no"):
        print("refused: the tree has uncommitted changes; freeze a commit")
        return 1
    from target_gym.reference import StaleReference

    after = None
    if args.next_version and args.task in v1.frozen():
        after = _shipped_by(v1.path(args.task))
        if after is None:
            print(
                f"refused: no release ships {v1.gym_id(args.task)}; whether it "
                "changes in place is the owner's call"
            )
            return 1
    try:
        entry = v1.freeze(
            args.task, commit=_git("rev-parse", "HEAD"), retire_after=after
        )
    except (FileExistsError, ValueError, StaleReference, v1.NotReady) as refused:
        print(f"refused: {refused}")
        return 1
    print(f"froze {entry['id']} at {entry['commit'][:10]} ({entry['stamp']})")
    for part, value in entry["parts"].items():
        print(f"  {part}: {value}")
    if "retires" in entry:
        print(f"retires {entry['retires']['id']}: target-gym {after}.x runs it")
    print(f"commit {v1.path(args.task).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
