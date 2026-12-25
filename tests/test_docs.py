"""The documentation is checked, not merely written.

Two failure modes this guards against, both of which happen quietly:

* ``docs/environments.md`` states shapes and baselines for eighteen
  environments. It is generated from the registry, and drifts the moment
  someone adds an environment or a baseline without regenerating it.
* Code in the docs rots. Every runnable example here is executed, so a renamed
  argument or a changed return arity fails the suite rather than greeting a
  new user.

A fenced block is executed unless its first line is ``# doc: skip`` -- used for
snippets that write files, install packages, or need a GPU. A block whose first
line is ``# doc: agent`` needs the opt-in agent group (stable-baselines3 and
torch): it is marked ``agent``, skips without the group, and CI's agent job
runs it with the group installed. A block whose first line is ``# doc: records``
builds a scored task's frozen reference (``tg.score``, ``tg.make_reference``):
it is marked ``records``, so it runs where the records' own tests run, and a
plant changed since the last freeze fails the records job, not the suite.

The commands the docs show are checked too: every ``make`` target, script,
script flag and ``python -m`` module they name must exist.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
GENERATOR = ROOT / "scripts" / "generate_env_reference.py"

BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
# Every fence, so that a closing fence is never read as an opening one.
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
# Commands also sit in fences with no language or ``text``.
SHELL = {"bash", "sh", "shell", "text", ""}
INLINE = re.compile(r"`([^`\n]+)`")
AGENT = "# doc: agent"
RECORDS = "# doc: records"


def _pages() -> list[pathlib.Path]:
    # The pages one folder down too: each environment's page has its example.
    pages = sorted([*DOCS.glob("*.md"), *DOCS.glob("*/*.md")])
    return [ROOT / "README.md", *pages]


def _runnable_blocks(path: pathlib.Path) -> list[str]:
    return [
        code
        for code in BLOCK.findall(path.read_text())
        if not code.lstrip().startswith("# doc: skip")
    ]


def _marks(code: str) -> list:
    """The tiers a documented example runs in, from its first line."""
    # An example that saves a video writes a file through ffmpeg.
    marks = [pytest.mark.medium] if "save_video" in code else []
    if code.lstrip().startswith(AGENT):
        marks.append(pytest.mark.agent)
    if code.lstrip().startswith(RECORDS):
        marks.append(pytest.mark.records)
    return marks


def test_an_example_on_the_frozen_references_is_a_records_test():
    marks = _marks("# doc: records -- builds the frozen reference\nimport x\n")
    assert pytest.mark.records in marks
    assert pytest.mark.records not in _marks("import target_gym\n")


def _doc_cases() -> list[tuple[str, str]]:
    cases = []
    for md in _pages():
        name = md.relative_to(ROOT).as_posix()
        for i, code in enumerate(_runnable_blocks(md)):
            # An example that saves a video writes a file through ffmpeg.
            cases.append(pytest.param(code, id=f"{name}:{i}", marks=_marks(code)))
    return cases


@pytest.mark.medium
def test_environment_reference_is_in_sync_with_the_registry():
    """docs/environments.md must match what the generator produces."""
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, (
        f"{result.stdout}{result.stderr}\nRun: python scripts/generate_env_reference.py"
    )


@pytest.mark.parametrize("code", _doc_cases())
def test_documented_example_runs(code, tmp_path, monkeypatch):
    """Every runnable example in the README and docs/ executes without raising.

    The README is included because it is the highest-traffic surface in the
    project and its quickstart is the first code anyone runs. The first version
    of that quickstart imported a name the package does not export, and nothing
    would have caught it -- this test globbed ``docs/`` only.
    """
    if code.lstrip().startswith(AGENT):
        pytest.importorskip("stable_baselines3")
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "<doc>", "exec"), {"__name__": "__doc_example__"})


def _commands(text: str) -> list[str]:
    """The commands a page shows: each line of its shell blocks, without its
    comment, and its inline code (which includes code quoted in a comment)."""
    lines = [
        re.sub(r"(^|\s)#.*", "", line).strip()
        for language, block in FENCE.findall(text)
        if language in SHELL
        for line in block.splitlines()
    ]
    return [c for c in [*lines, *INLINE.findall(text)] if c]


def _command_cases() -> list:
    cases = []
    for md in _pages():
        name = md.relative_to(ROOT).as_posix()
        # Proposals also name other repositories' scripts and planned ones.
        if name.startswith("docs/proposals/"):
            continue
        for command in dict.fromkeys(_commands(md.read_text())):
            if command.startswith("make ") or re.search(
                r"\bscripts/\w+\.py|python -m target_gym", command
            ):
                cases.append(pytest.param(command, id=f"{name}: {command}"))
    return cases


def _make_targets() -> list[re.Pattern]:
    """Each Makefile target as a pattern; ``videos-%`` matches ``videos-cstr``."""
    rules = re.findall(r"^([^\s#][^:=]*):(?!=)", (ROOT / "Makefile").read_text(), re.M)
    names = {target for rule in rules for target in rule.split()}
    return [re.compile(re.escape(n).replace("%", ".+") + "$") for n in names]


@pytest.mark.parametrize("command", _command_cases())
def test_every_command_the_docs_show_exists(command):
    """A command in the docs names a make target, a script and its flags, or a
    module, that exist: renaming one fails here, not in a reader's terminal."""
    missing = []
    if command.startswith("make "):
        target = command.split()[1]
        if not any(t.match(target) for t in _make_targets()):
            missing.append(f"make target {target}")
    programs = [
        (f"scripts/{script}", ROOT / "scripts" / script, args)
        for script, args in re.findall(r"\bscripts/(\w+\.py)((?:\s+[^\s`]+)*)", command)
    ]
    for module, args in re.findall(
        r"python -m (target_gym[\w.]*)((?:\s+[^\s`]+)*)", command
    ):
        path = ROOT / "src" / module.replace(".", "/")
        main = path / "__main__.py"
        programs.append(
            (module, main if main.exists() else path.with_suffix(".py"), args)
        )
    for name, path, args in programs:
        if not path.exists():
            missing.append(name)
            continue
        for flag in re.findall(r"(?<!\S)(--[\w-]+)", args):
            if f'"{flag}"' not in path.read_text():
                missing.append(f"{flag} of {name}")
    assert not missing, f"{command!r} names what does not exist: {missing}"


def _physics_contract(spec) -> pathlib.Path:
    """Where ``spec``'s PHYSICS.md belongs: beside its environment class."""
    module = type(spec.make_env()).__module__
    for suffix in (".env_jax", ".marl"):
        module = module.removesuffix(suffix)
    return ROOT / "src" / module.replace(".", "/") / "PHYSICS.md"


def test_every_environment_has_a_physics_contract():
    """The README claims every environment carries a PHYSICS.md. Keep it true.

    The claim is made in four places and is the project's main quality
    argument, so it is asserted rather than trusted -- a new environment
    without a contract fails here instead of quietly weakening the claim.
    """
    from target_gym import registry

    missing = [
        spec.name
        for spec in registry.all_specs()
        if not _physics_contract(spec).exists()
    ]
    assert not missing, f"environments without a PHYSICS.md: {missing}"


# Written-out numbers, because that is how the README says them.
_UNITS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_NUMBER_WORDS = {
    word: i
    for i, word in enumerate(
        [*_UNITS, *_TEENS, "twenty", *(f"twenty-{u}" for u in _UNITS)], start=1
    )
}


def _number(word: str) -> int:
    assert word.lower() in _NUMBER_WORDS, f"unrecognised number word {word!r}"
    return _NUMBER_WORDS[word.lower()]


def test_readme_states_the_right_number_of_physics_contracts():
    """The README counts the contracts in prose; keep the count true.

    It said "fourteen" for a while after a fifteenth was added. A number in
    prose has no other way of being checked, and this one is load-bearing --
    it is how a reader sizes the physics claim.

    The count comes from the specs, and every PHYSICS.md under src/ must be
    one a registered task reaches.
    """
    from target_gym import registry

    want = {_physics_contract(spec) for spec in registry.all_specs()}
    on_disk = set((ROOT / "src").rglob("PHYSICS.md"))

    def rel(paths):
        return sorted(str(p.relative_to(ROOT)) for p in paths)

    assert on_disk == want, (
        f"PHYSICS.md files no task reaches: {rel(on_disk - want)}; "
        f"tasks whose PHYSICS.md is missing: {rel(want - on_disk)}"
    )

    readme = (ROOT / "README.md").read_text()
    match = re.search(r"covered\*{0,2} by ([\w-]+) contracts", readme)
    assert match, "could not find the 'covered by N contracts' claim in README.md"
    assert _number(match.group(1)) == len(want), (
        f"README says {match.group(1)} contracts, "
        f"but the tasks reach {len(want)} PHYSICS.md files"
    )


def test_every_task_has_a_page_in_the_nav():
    """Every task's generated page exists and is listed in the mkdocs nav.

    MkDocs reports a page missing from the nav only at INFO level, so
    ``mkdocs build --strict`` would not catch the omission.
    """
    from target_gym import registry

    nav = (ROOT / "mkdocs.yml").read_text()
    problems = []
    for name in registry.env_names():
        if not (DOCS / "environments" / f"{name}.md").exists():
            problems.append(f"{name}: no docs/environments/{name}.md")
        if not re.search(rf"\benvironments/{re.escape(name)}\.md\b", nav):
            problems.append(f"{name}: not in the mkdocs.yml nav")
    assert not problems, "\n".join(problems)


def test_a_task_page_says_when_its_task_is_extra():
    """An Extra task is kept in the repository and never scored (charter rule
    5). Its page tells the reader so with the registry's reason, and no
    benchmark task's page carries the note."""
    from target_gym.registry import REGISTRY

    for name, spec in REGISTRY.items():
        text = (DOCS / "environments" / f"{name}.md").read_text()
        said = "not part of the benchmark" in text
        assert said == (spec.extra is not None), name
        if spec.extra is not None:
            assert spec.extra in text, name


def test_the_colab_notebook_still_runs():
    """Execute the quickstart notebook's code cells.

    The notebook is the first thing a new user runs, and it is the example most
    likely to rot silently: it lives outside `docs/`, so the fenced-block runner
    above never sees it, and nobody notices a broken cell until a reader hits
    it. This session alone changed the plane's observation width and moved the
    quickstart from `step_env` to `step`, either of which would have broken it.

    The install cell is skipped, since the package under test is the one already
    importable here.
    """
    import json

    nb = json.loads((ROOT / "notebooks" / "quickstart.ipynb").read_text())
    sources = [
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    ]
    body = [src for src in sources if not src.lstrip().startswith("!pip")]
    assert body, "no runnable cells found in the notebook"

    import matplotlib

    matplotlib.use("Agg")
    namespace: dict = {"__name__": "__notebook__"}
    for i, src in enumerate(body):
        try:
            exec(compile(src, f"<notebook cell {i}>", "exec"), namespace)
        except Exception as exc:  # pragma: no cover - the failure is the point
            raise AssertionError(
                f"notebooks/quickstart.ipynb cell {i} failed: {exc}\n\n{src}"
            ) from exc


@pytest.mark.medium
def test_documentation_still_describes_the_code():
    """The contracts are read *instead of* the code, so drift misinforms.

    Reviewing all twenty-one environments found this to be the repository's
    most common defect, and three of that review's own findings were wrong
    because of it: a deviation claiming post-stall lift decays to zero when the
    fix had long been implemented, a docstring saying sub-step rewards are
    summed when the code takes their mean, and a deviation crediting a reward
    change to a band the reward does not read.

    ``scripts/check_doc_drift.py`` catches the four mechanical cases. The
    judgement calls it cannot catch are exactly the ones that rot, so this is a
    floor rather than a guarantee.
    """
    import subprocess
    import sys

    for script in ("scripts/generate_physics_facts.py", "scripts/check_doc_drift.py"):
        result = subprocess.run(
            [sys.executable, script, "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, script + "\n" + result.stdout + result.stderr


DOCS_SITE = "https://yannberthelot.github.io/TargetGym/latest/"


def test_readme_images_load_from_absolute_urls_off_the_raw_file_server():
    """Every image the README shows loads wherever the README is read.

    The README is also PyPI's project description, where a relative path such
    as ``videos/x.webp`` resolves against pypi.org and breaks. GitHub serves a
    relative path from raw.githubusercontent.com, which Safari can load too
    slowly to show (iCloud Private Relay shares the per-IP rate limit). So each
    image is an absolute https URL that is not on the raw file server. A clip
    on the docs site names a file in ``videos/``, which the docs build
    publishes as committed (``docs/videos`` links to it); the site's
    ``images/`` are drawn at build time.
    """
    readme = (ROOT / "README.md").read_text()
    sources = re.findall(r'<img[^>]*\ssrc="([^"]+)"', readme)
    sources += re.findall(r"!\[[^\]]*\]\(([^)\s]+)", readme)
    assert sources, "found no image in README.md"
    relative = [s for s in sources if not s.startswith("https://")]
    assert not relative, f"README images with a relative path: {relative}"
    raw = [s for s in sources if "raw.githubusercontent.com" in s or "/raw/" in s]
    assert not raw, f"README images on GitHub's raw file server: {raw}"
    for src in sources:
        if src.startswith(DOCS_SITE + "videos/"):
            path = src[len(DOCS_SITE) :]
            assert (ROOT / path).is_file(), (
                f"{src} names {path}, which is not committed"
            )
