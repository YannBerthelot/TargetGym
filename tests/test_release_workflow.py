"""The release workflow keeps the gates ``~/.claude/RELEASING.md`` requires.

These read the workflow files, so they fail only when someone edits one. That
is worth it for a mistake that cannot be undone: a version on PyPI cannot be
replaced and a leaked token cannot be recalled. A step that can simply be run
again after a failure has no test here.

Contract (RELEASING.md §2 and §4, written by the owner, and the PyPI trusted
publisher the owner configured on 2026-10-28: repository TargetGym, workflow
``release.yml``, environment ``pypi``):

* ``release.yml`` is started by hand only, with the version as input.
* Nothing is tagged or published before the gates pass: the tag needs the
  check, the slow tier and the package gate, and publishing needs the tag.
* Publishing is trusted publishing from the protected ``pypi`` environment:
  an OIDC token, and no PyPI token anywhere in the workflows.
* Tags come only from ``release.yml``; nothing publishes on a GitHub release.
* The package gate builds without ``[tool.uv.sources]``, installs the wheel
  on the oldest and the newest supported Python, and runs each extra on its
  own.

These read the workflow files: what they assert is what GitHub will run.
"""

import pathlib
import re
import tomllib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _triggers(workflow):
    # YAML 1.1 reads a bare ``on`` key as the boolean True.
    return workflow.get("on", workflow.get(True))


def _upstream(jobs, name):
    """Every job ``name`` waits for, directly or through another job."""
    seen, todo = set(), [name]
    while todo:
        needs = jobs[todo.pop()].get("needs", [])
        for job in [needs] if isinstance(needs, str) else needs:
            if job not in seen:
                seen.add(job)
                todo.append(job)
    return seen


def test_a_release_is_started_by_hand_with_its_version():
    triggers = _triggers(_load("release.yml"))
    assert set(triggers) == {"workflow_dispatch"}
    assert triggers["workflow_dispatch"]["inputs"]["version"]["required"] is True


def test_nothing_is_tagged_or_published_before_the_gates_pass():
    jobs = _load("release.yml")["jobs"]
    assert {"check", "slow", "package"} <= _upstream(jobs, "tag")
    assert jobs["package"]["uses"] == "./.github/workflows/package.yml"
    assert "tag" in _upstream(jobs, "publish")
    assert "publish" in _upstream(jobs, "verify")


def test_publishing_is_trusted_publishing_from_the_pypi_environment():
    publish = _load("release.yml")["jobs"]["publish"]
    assert publish["environment"] == "pypi"
    assert publish["permissions"]["id-token"] == "write"


def test_no_workflow_holds_a_pypi_token():
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text()
        for token in ("PYPI_TOKEN", "UV_PUBLISH_TOKEN", "TWINE_PASSWORD"):
            assert token not in text, f"{path.name} uses {token}"


def test_only_the_release_workflow_tags_and_nothing_publishes_on_a_release():
    for path in WORKFLOWS.glob("*.yml"):
        assert "release" not in (_triggers(_load(path.name)) or {}), path.name
        if path.name != "release.yml":
            text = path.read_text()
            assert "git tag" not in text and "gh release create" not in text


def test_the_package_gate_installs_the_wheel_as_users_get_it():
    package = _load("package.yml")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]

    build = "\n".join(step.get("run", "") for step in package["jobs"]["build"]["steps"])
    assert "uv build --no-sources" in build

    matrix = package["jobs"]["installed"]["strategy"]["matrix"]
    # The oldest and the newest Python of requires-python.
    oldest, ceiling = re.fullmatch(
        r">=3\.(\d+),<3\.(\d+)", pyproject["requires-python"]
    ).groups()
    assert matrix["python"] == [f"3.{oldest}", f"3.{int(ceiling) - 1}"]
    extras = set(pyproject["optional-dependencies"]) - {"all"}
    assert {"core", "docs", *extras} <= set(matrix["check"])


def test_the_slow_fallback_runs_the_large_tier_as_the_push_does():
    """When no push run on the commit passed its large tests, the release runs
    them itself, split as python-app.yml splits them: unsplit on four workers
    the tier shut a runner down (run 46648063528, 2026-12-01). Like the push,
    it leaves out the oversize tests, which no hosted runner holds (owner,
    picker 2026-12-10, "Run them on bob")."""
    slow = _load("release.yml")["jobs"]["slow"]
    large = _load("python-app.yml")["jobs"]["large-test"]
    runs = " ".join(step.get("run", "") for step in slow["steps"])

    assert slow["strategy"]["matrix"]["shard"] == large["strategy"]["matrix"]["shard"]
    assert "TG_SHARD" in slow["env"] and slow["env"]["FREE_COMPILED_PROGRAMS"] == "1"
    assert "-n auto" not in runs.split("-m records")[-1]
    assert '-n 2 -m "large and not solo and not records and not oversize"' in runs
    assert '-n 0 -m "large and solo and not records and not oversize"' in runs


def test_the_slow_fallback_runs_the_medium_tier_as_the_push_does():
    """The owner's pick (2026-12-02, decision 4 of the 0.8.0 release): the
    fallback runs the medium tier too, where the frozen tasks' v1 re-score
    lives, as python-app.yml runs it on a push: on its Pythons, in three shards
    of two workers that free compiled programs, solo tests alone. It runs when
    the large tier's fallback does, and nothing is tagged until it passed."""
    jobs = _load("release.yml")["jobs"]
    medium = _load("python-app.yml")["jobs"]["medium"]
    slow = jobs["slow-medium"]
    runs = " ".join(step.get("run", "") for step in slow["steps"])

    assert slow["if"] == jobs["slow"]["if"]
    assert "slow-medium" in _upstream(jobs, "tag")
    pythons = medium["strategy"]["matrix"]["python-version"]
    assert slow["strategy"]["matrix"]["python-version"] == pythons
    assert slow["strategy"]["matrix"]["shard"] == [1, 2, 3]
    assert slow["env"]["TG_SHARD"] == "${{ matrix.shard }}/3"
    assert slow["env"]["FREE_COMPILED_PROGRAMS"] == "1"
    assert '-m "medium and not solo and not records" -n 2' in runs
    assert '-m "medium and solo and not records" -n 0' in runs
