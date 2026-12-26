"""A frozen task's change, frozen as the task's next version (task protocol,
item 9).

Contract (owner, by picker, 2026-12-25: "Retire v1, error names v2"):

- a frozen task whose tree moved is frozen again as ``<task>-v2`` only when
  asked, with the release that keeps running ``-v1``; the v1 manifest stays as
  it was, the record of what ``-v1`` ran;
- a task whose tree still matches its frozen version has nothing to freeze;
- from then on the task is frozen at v2: the guard checks v2, and
  ``gymnasium.make("TargetGym/<task>-v2")`` makes the task on its scored
  episode;
- ``gymnasium.make("TargetGym/<task>-v1")`` raises an error that names the
  newest ID and the release (``target-gym 0.9.x``) that still runs ``-v1``,
  since each task keeps one plant in the code.

The release is the newest release tag whose tree ships the version that is
retired (``scripts/freeze_v1.py --next-version``).
"""

import importlib
import json
import pathlib
import sys

import gymnasium
import pytest

import target_gym as tg
from target_gym import charter, v1

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
freeze_v1 = importlib.import_module("freeze_v1")

#: New scoring seeds: the change that version 2 freezes.
MOVED = tuple(range(200, 211))
#: Other seeds again: the change that version 3 freezes.
MOVED_AGAIN = tuple(range(300, 311))


@pytest.fixture
def at_v1(tmp_path):
    v1.freeze("first_order", root=tmp_path)
    return tmp_path


@pytest.fixture
def at_v2(at_v1, monkeypatch):
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", MOVED)
    v1.freeze("first_order", root=at_v1, retire_after="0.9")
    return at_v1


@pytest.fixture
def registered(at_v2):
    ids = v1.register(at_v2)
    yield at_v2
    for i in ids:
        gymnasium.registry.pop(i, None)


def test_a_change_freezes_as_v2_beside_the_v1_manifest(at_v1, monkeypatch):
    before = (at_v1 / "first_order.json").read_bytes()
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", MOVED)
    entry = v1.freeze("first_order", root=at_v1, retire_after="0.9")
    assert entry["id"] == "TargetGym/first_order-v2"
    assert json.loads((at_v1 / "first_order-v2.json").read_text()) == entry
    assert (at_v1 / "first_order.json").read_bytes() == before


def test_an_unchanged_task_has_nothing_to_freeze_as_v2(at_v1):
    with pytest.raises(FileExistsError, match="still matches"):
        v1.freeze("first_order", root=at_v1, retire_after="0.9")


def test_a_task_never_frozen_has_no_version_to_retire(tmp_path):
    with pytest.raises(ValueError, match="not frozen"):
        v1.freeze("first_order", root=tmp_path, retire_after="0.9")


def test_the_guard_checks_the_current_version(at_v2):
    assert v1.frozen(at_v2)["first_order"]["id"] == "TargetGym/first_order-v2"
    assert v1.gym_id("first_order", root=at_v2) == "TargetGym/first_order-v2"
    assert v1.changes("first_order", at_v2) == []


def test_a_change_to_v2_becomes_v3(at_v2, monkeypatch):
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", MOVED_AGAIN)
    assert v1.changes("first_order", at_v2) == ["scoring"]
    with pytest.raises(FileExistsError, match="first_order-v3"):
        v1.freeze("first_order", root=at_v2)


def test_gymnasium_makes_v2_on_its_scored_episode(registered):
    env = gymnasium.make("TargetGym/first_order-v2")
    _, scored = tg.make("first_order")
    assert vars(env.unwrapped.env_params) == vars(scored)


def test_gymnasium_refuses_v1_naming_v2_and_the_release_that_runs_it(registered):
    with pytest.raises(v1.TaskRetired) as refused:
        gymnasium.make("TargetGym/first_order-v1")
    assert "TargetGym/first_order-v2" in str(refused.value)
    assert "target-gym 0.9.x" in str(refused.value)


def test_each_retired_version_names_the_newest_and_its_own_release(at_v2, monkeypatch):
    monkeypatch.setattr(charter, "ANCHOR_SEEDS", MOVED_AGAIN)
    v1.freeze("first_order", root=at_v2, retire_after="0.10")
    ids = v1.register(at_v2)
    try:
        for old, release in (("v1", "0.9"), ("v2", "0.10")):
            with pytest.raises(v1.TaskRetired) as refused:
                gymnasium.make(f"TargetGym/first_order-{old}")
            assert "TargetGym/first_order-v3" in str(refused.value)
            assert f"target-gym {release}.x" in str(refused.value)
    finally:
        for i in ids:
            gymnasium.registry.pop(i, None)


@pytest.mark.parametrize(
    "tags, release",
    [
        (["v0.9.0", "v0.10.1", "v0.9.3"], "0.10"),  # numbers, not text, compare
        (["v0.8.0", "nightly", "v0.9.0rc1"], "0.8"),  # a pre-release ships nothing
        ([], None),
    ],
)
def test_the_release_that_keeps_a_version_is_the_newest_tag_shipping_it(tags, release):
    assert freeze_v1.newest_release(tags) == release
