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

import importlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

import target_gym as tg
from target_gym import charter, reference, registry, v1

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
GENERATOR = ROOT / "scripts" / "generate_env_reference.py"
NOTEBOOK = ROOT / "notebooks" / "quickstart.ipynb"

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


# ---------------------------------------------------------------------------
# What the hand-written pages claim about the suite matches what the package
# ships.
#
# Contract, from the docs audit of 2026-12-25 (docs-ux stream, every item approved
# by the owner): a page states a count, a list of tasks or a result once, and the
# data it comes from is the oracle, never the page's own earlier wording:
#
# - learned lines: a paragraph saying PPO or SAC lose names every scored task
#   where a learned line beats the reference (``beats_reference`` in the task's v1
#   record);
# - the reference: the tasks named as having the shipped expert for reference
#   are those whose frozen reference is the expert (``data/reference``), and the
#   others are named as ladder rungs;
# - navigation: every scored task's card and every hidden-plant catalogue is in
#   the site's navigation, and the card lists name every scored task; a results
#   page with no scored row is not in the navigation;
# - citation: a scored task is cited by its frozen ID and the package version,
#   never by a development stamp; CITATION.cff is valid CFF 1.2.0 and names the
#   newest release in the CHANGELOG;
# - the MPC slot: the tasks said to have no MPC, and the counts, are the
#   registry's; the shared solver's tasks are those whose oracle runs on
#   ``target_gym.oracles``;
# - counts and statuses: the environment count, the clips, the unscored tasks'
#   statuses and the frozen-task count are the registry's and the manifests';
# - known limits: the records said to name their stack do, and a cost increase
#   is printed with its interval in the same convention.
#
# These read text and JSON only, so they are small tests.

_README = ROOT / "README.md"

#: The pages this suite holds to the data: the README and the hand-written
#: pages a new user reads first.
_CLAIM_PAGES = [
    _README,
    DOCS / "index.md",
    DOCS / "getting-started.md",
    DOCS / "comparing.md",
    DOCS / "api.md",
    DOCS / "known-limits.md",
    DOCS / "vision.md",
    DOCS / "task-protocol.md",
    DOCS / "rl-baselines.md",
    DOCS / "rl-protocol.md",
]

_NAMES = set(registry.env_names())
_FLAGSHIP = tuple(tg.FLAGSHIP)

_COUNTED = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_COUNT_WORDS = {w: i for i, w in enumerate(_COUNTED)}
_COUNT_WORDS |= {f"twenty-{w}": 20 + i for i, w in enumerate(_COUNTED[1:10], start=1)}


def _count(word: str) -> int:
    word = word.lower()
    return int(word) if word.isdigit() else _COUNT_WORDS[word]


def _paragraphs(path: pathlib.Path) -> list[str]:
    """Each paragraph and each list item, its whitespace collapsed, outside
    code fences."""
    text = re.sub(r"^```.*?^```", "", path.read_text(), flags=re.M | re.S)
    out = []
    for block in re.split(r"\n\s*\n", text):
        out += [" ".join(p.split()) for p in re.split(r"\n(?=\s*[-*] )", block)]
    return [p for p in out if p]


def _sentences(path: pathlib.Path) -> list[str]:
    return [
        s for p in _paragraphs(path) for s in re.split(r"(?<=[.!?])\s+(?=[A-Z`\[*])", p)
    ]


def _tasks(text: str) -> set[str]:
    """The registered tasks a text names in code spans."""
    return set(re.findall(r"`([a-z0-9_]+)`", text)) & _NAMES


def _records() -> dict[str, dict]:
    return {task: v1.record(task) for task in _FLAGSHIP}


# --- learned lines (docs-ux-1) ----------------------------------------------


def test_a_paragraph_saying_the_learned_lines_lose_names_where_one_wins():
    winners = {
        task
        for task, rec in _records().items()
        for line in ("ppo", "sac")
        if rec["lines"].get(line, {}).get("beats_reference")
    }
    assert winners, "no learned line beats a reference: this test has no subject"
    wrong = [
        f"{path.relative_to(ROOT)}: {p[:90]}..."
        for path in _CLAIM_PAGES
        for p in _paragraphs(path)
        if re.search(r"\bPPO\b.*\bSAC\b|\blearned lines?\b", p)
        and re.search(r"\blos(e|es|t|ing)\b", p)
        and not winners <= _tasks(p)
    ]
    assert not wrong, f"these say the learned lines lose without naming {winners}"


def test_no_page_counts_the_scored_tasks_wrongly():
    """'all five' was the suite of 0.8.0; the count is the flagship's."""
    wrong = [
        f"{path.relative_to(ROOT)}: {m.group(0)}"
        for path in _CLAIM_PAGES
        for m in re.finditer(
            r"\ball ([a-z-]+)\b(?= (?:scored |frozen )?tasks?\b|\.)",
            " ".join(path.read_text().split()),
        )
        if m.group(1) in _COUNT_WORDS
        and _count(m.group(1)) not in (len(_FLAGSHIP), len(_NAMES))
    ]
    assert not wrong, wrong


# --- the reference (docs-ux-2) ----------------------------------------------


def _reference_kinds() -> tuple[set[str], set[str]]:
    """The scored tasks whose reference is the shipped expert, and those whose
    reference is a recipe rung that differs from it, read from each frozen
    reference.

    Assumed contract (``reference/frozen.py``): a frozen reference of kind
    ``expert`` is ``tg.make_expert``'s controller. So is a ladder rung whose law
    is published (``{"rung": "published", "published": true}``), since a
    published rung is built from the task's registry entry, the expert's own
    controller (``wind_turbine``'s kept rung, the NREL baseline controller).
    Every other ladder rung is a recipe rung (PI, feedforward, cascade) and
    differs from the shipped expert."""
    frozen = {task: reference.load(task) for task in _FLAGSHIP}
    expert = {
        task
        for task, f in frozen.items()
        if f["kind"] == "expert" or f["law"].get("published")
    }
    return expert, set(_FLAGSHIP) - expert


@pytest.mark.parametrize("page", ["README.md", "docs/comparing.md"])
def test_the_docs_name_which_references_are_the_shipped_expert(page):
    """Every task named as having the shipped expert for its reference has it,
    and every such task is named; a sentence saying the reference differs from
    the shipped expert names exactly the recipe-rung tasks."""
    expert, recipe = _reference_kinds()
    sentences = _sentences(ROOT / page)
    said_expert = [
        s for s in sentences if re.search(r"\bis (?:also )?the shipped expert\b", s)
    ]
    said_differs = [s for s in sentences if "differs from the shipped expert" in s]
    assert said_expert, f"{page} does not say which references are the expert"
    assert set().union(*map(_tasks, said_expert)) == expert, said_expert
    assert said_differs, f"{page} does not say which references differ from it"
    for s in said_differs:
        assert _tasks(s) == recipe, s


def test_the_score_is_described_as_a_saving_over_the_reference():
    wrong = [
        f"{path.relative_to(ROOT)}: {s}"
        for path in _CLAIM_PAGES
        for s in _sentences(path)
        if re.search(r"saving over the expert", s)
    ]
    assert not wrong, wrong


# --- navigation (docs-ux-3, docs-ux-5) --------------------------------------


def _nav() -> str:
    return (ROOT / "mkdocs.yml").read_text().split("\nnav:")[1]


def test_every_scored_card_and_catalogue_is_in_the_nav():
    nav = _nav()
    missing = [f"cards/{t}.md" for t in _FLAGSHIP if f"cards/{t}.md" not in nav]
    missing += [
        f"transfer/{p.name}"
        for p in sorted((DOCS / "transfer").glob("*.md"))
        if f"transfer/{p.name}" not in nav
    ]
    assert not missing, f"not in the mkdocs.yml nav: {missing}"


@pytest.mark.parametrize("page", ["index.md", "comparing.md"])
def test_a_card_list_names_every_scored_task(page):
    text = (DOCS / page).read_text()
    missing = [t for t in _FLAGSHIP if f"(cards/{t}.md)" not in text]
    assert not missing, f"docs/{page} lists no card for {missing}"


def test_a_results_page_with_no_scored_row_is_not_in_the_nav():
    """The results page is in the navigation exactly when it holds the scored
    suite's rows (audit docs-ux-3)."""
    path = ROOT / "scripts" / "generate_baseline_table.py"
    spec = importlib.util.spec_from_file_location("_baseline_table", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    page = generator.outputs()[generator.PAGE]
    suite = page.split("\n## The scored suite\n")[1:]
    rows = suite and re.findall(r"^\| \[`\w+`\]\(cards/", suite[0], re.M)
    assert (generator.PAGE in _nav()) == bool(rows)


# --- citation (docs-ux-4, docs-ux-7) ----------------------------------------


def _newest_release() -> tuple[str, str]:
    match = re.search(
        r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})",
        (ROOT / "CHANGELOG.md").read_text(),
        re.M,
    )
    assert match, "no released version in CHANGELOG.md"
    return match.group(1), match.group(2)


def test_no_page_tells_the_reader_to_cite_a_development_stamp_of_a_scored_task():
    stamp = re.compile(rf"\b(?:{'|'.join(_FLAGSHIP)})-v(\d+)\b")
    wrong = [
        f"{path.relative_to(ROOT)}: {s}"
        for path in _CLAIM_PAGES
        for s in _sentences(path)
        if re.search(r"\bcit", s, re.I)
        and any(n != "1" for n in stamp.findall(s.replace("TargetGym/", "")))
    ]
    assert not wrong, wrong


def test_the_api_page_states_the_citation_rule():
    section = (DOCS / "api.md").read_text().split("### Citing a result")
    assert len(section) == 2, "docs/api.md has no 'Citing a result' section"
    rule = " ".join(section[1].split("\n## ")[0].split())
    assert "`TargetGym/<task>-v1`" in rule
    assert "package version" in rule
    assert "`<task>-dev<N>`" in rule


#: The modules whose API-page row lists public names that the page renders.
_RENDERED_MODULES = ("certified", "transfer", "v1", "scaled", "wrapper")


def _rendered_names(text: str) -> set[str]:
    """The objects the page's ``:::`` blocks render, by dotted path: a module
    block's listed members, or the block's own object."""
    names = set()
    for path, options in re.findall(r"^::: ([\w.]+)\n((?:    .*\n|\n)*)", text, re.M):
        members = re.findall(r"^\s+- (\w+)$", options, re.M)
        names |= {f"{path}.{m}" for m in members} if members else {path}
    return names


def _row_names(row: str, module) -> set[str]:
    """The names a table row calls public in ``module``: a backticked name the
    module defines, or a backticked dotted path into the package."""
    out = set()
    for span in re.findall(r"`([^`]+)`", row):
        ident = re.match(r"[\w.]+", span)
        ident = ident and ident.group(0)
        if not ident:
            continue
        if ident.startswith("target_gym."):
            if ident != module.__name__:
                out.add(ident)
            continue
        if "." in ident or not hasattr(module, ident):
            continue
        obj = getattr(module, ident)
        if ident in getattr(module, "__all__", ()) or (
            getattr(obj, "__module__", None) == module.__name__
        ):
            out.add(f"{module.__name__}.{ident}")
    return out


def test_the_api_page_renders_every_name_it_calls_public():
    """Every function in the front door's table, and every name a rendered
    module's row lists, has its docstring on the page (docs stream item 4)."""
    text = (DOCS / "api.md").read_text()
    rendered = _rendered_names(text)
    front = text.split("### The front door")[1].split("\n### ")[0]
    wanted = set()
    for name in re.findall(r"^\| `(\w+)\(", front, re.M):
        wanted.add(f"{getattr(tg, name).__module__}.{name}")
    assert len(wanted) >= 10, wanted
    for short in _RENDERED_MODULES:
        module = importlib.import_module(f"target_gym.{short}")
        row = re.search(rf"^\| `target_gym\.{short}` \|.*$", text, re.M)
        assert row, f"docs/api.md has no row for target_gym.{short}"
        names = _row_names(row.group(0), module)
        assert len(names) >= 3, (short, names)
        wanted |= names
    assert not wanted - rendered, sorted(wanted - rendered)


#: The keys CFF 1.2.0's schema allows at the root (additionalProperties false),
#: and the ones it requires (citation-file-format/schema-guide.md, 1.2.0).
CFF_KEYS = {
    "abstract", "authors", "cff-version", "commit", "contact", "date-released",
    "doi", "identifiers", "keywords", "license", "license-url", "message",
    "preferred-citation", "references", "repository", "repository-artifact",
    "repository-code", "title", "type", "url", "version",
}  # fmt: skip
CFF_REQUIRED = {"authors", "cff-version", "message", "title"}


def test_the_citation_file_is_cff_and_names_the_newest_release():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert set(cff) <= CFF_KEYS, f"not CFF 1.2.0 keys: {set(cff) - CFF_KEYS}"
    assert CFF_REQUIRED <= set(cff)
    version, date = _newest_release()
    assert str(cff["version"]) == version
    assert str(cff["date-released"]) == date
    words = "|".join(sorted(_COUNT_WORDS, key=len, reverse=True))
    count = re.search(rf"\b({words}|\d+) environments\b", cff["abstract"], re.I)
    assert count and _count(count.group(1)) == len(_NAMES), cff["abstract"]


def test_the_readme_bibtex_names_the_newest_release():
    version, date = _newest_release()
    bibtex = _README.read_text().split("```bibtex")[1].split("```")[0]
    assert re.search(rf"version\s*=\s*\{{{re.escape(version)}\}}", bibtex), bibtex
    assert re.search(rf"year\s*=\s*\{{{date[:4]}\}}", bibtex), bibtex


# --- the MPC slot (docs-ux-6) -----------------------------------------------


def _without_mpc() -> set[str]:
    return {s.name for s in registry.all_specs() if s.make_mpc is None}


def test_the_readme_names_the_tasks_without_an_mpc():
    none = _without_mpc()
    said = [s for s in _sentences(_README) if "all but" in s and "MPC" in s]
    assert said, "the _README does not say which tasks have no MPC"
    for s in said:
        count = re.search(r"all but ([a-z-]+)", s).group(1)
        assert _count(count) == len(none), s
        if _tasks(s):
            assert _tasks(s) == none, s


def test_the_docs_home_counts_the_mpcs():
    none = _without_mpc()
    (said,) = [p for p in _paragraphs(DOCS / "index.md") if "ship an MPC" in p]
    have, of = re.search(r"(\d+) of the (\d+) ship an MPC", said).groups()
    assert (int(have), int(of)) == (len(_NAMES) - len(none), len(_NAMES)), said
    assert none <= _tasks(said), said


def test_getting_started_names_the_tasks_without_an_oracle():
    none = _without_mpc()
    said = [p for p in _paragraphs(DOCS / "getting-started.md") if "make_oracle" in p]
    assert said and all(none <= _tasks(p) for p in said), said


def _on_the_shared_solver() -> set[str]:
    """The tasks whose MPC slot runs on ``target_gym.oracles``. The registry
    marks them: ``EnvSpec.oracle_data`` holds the data files an oracle on the
    shared solver reads, and is empty for every other oracle."""
    return {
        spec.name
        for spec in registry.all_specs()
        if spec.make_mpc is not None and spec.oracle_data
    }


def test_the_readme_names_the_tasks_on_the_shared_solver():
    (said,) = [s for s in _sentences(_README) if "interior-point" in s]
    assert _tasks(said) == _on_the_shared_solver(), said


# --- counts, clips and statuses (docs-ux-10, docs-ux-11, docs-ux-12) --------


def test_the_readme_counts_every_environment():
    for m in re.finditer(r"\bAll (\d+)\b", _README.read_text()):
        assert int(m.group(1)) == len(_NAMES), m.group(0)


def test_the_docs_home_counts_each_family():
    said = next(p for p in _paragraphs(DOCS / "index.md") if "environments**:" in p)
    for count, family in re.findall(r"(\d+) ([a-z /]+?)(?:,|\.| and)", said):
        key = {v.lower(): k for k, v in registry.GROUPS.items()}[family.strip()]
        assert int(count) == len(list(registry.specs_in_group(key))), family


def test_a_page_saying_every_environment_has_a_clip_names_the_exceptions():
    from target_gym.runners.runners import NO_CLIP_YET

    wrong = [
        f"{path.relative_to(ROOT)}: {p[:90]}"
        for path in _CLAIM_PAGES
        for p in _paragraphs(path)
        if re.search(r"\bclip\b", p)
        and re.search(r"\b(Every|Each) (one|environment)\b", p)
        and not set(NO_CLIP_YET) <= _tasks(p)
    ]
    assert not wrong, wrong


def test_the_unscored_tasks_are_not_all_called_not_scored_yet():
    """Extra tasks are never scored and the fixture is not a task to score."""
    statuses = {charter.status(n) for n in _NAMES if n not in _FLAGSHIP}
    assert "extra" in statuses
    wrong = [
        f"{path.relative_to(ROOT)}: {p[:90]}"
        for path in _CLAIM_PAGES
        for p in _paragraphs(path)
        if "not scored yet" in p and "Extra" not in p
    ]
    assert not wrong, wrong


def test_a_task_called_parked_is_not_under_review():
    wrong = [
        f"{path.relative_to(ROOT)}: {t} in {s[:80]}"
        for path in _CLAIM_PAGES
        for s in _sentences(path)
        if "parked" in s
        for t in _tasks(s)
        if charter.status(t) == "under review"
    ]
    assert not wrong, wrong


def test_aircraft_turbulence_is_described_as_the_scored_plants_fly_it():
    """The scored aircraft fly a Dryden gust in a turbulence zone; the
    Ornstein-Uhlenbeck gust survives only on the unamended variants."""
    wrong = [
        f"{path.relative_to(ROOT)}: {p[:90]}"
        for path in _CLAIM_PAGES
        for p in re.split(r"\n\s*\n", path.read_text())  # code comments too
        if "Ornstein-Uhlenbeck" in p and "Dryden" not in p
    ]
    assert not wrong, wrong


def test_the_vision_counts_the_frozen_tasks():
    text = " ".join((DOCS / "vision.md").read_text().split())
    assert "no task has reached v1" not in text
    frozen = len(v1.frozen())
    counted = re.findall(r"\b([a-z-]+|\d+) tasks? (?:have|has) reached v1", text, re.I)
    assert counted and all(_count(c) == frozen for c in counted), counted


def test_the_protocol_records_that_unsourced_prices_were_accepted():
    unsourced = []
    for path in sorted((DOCS / "cards").glob("*.json")):
        prices = json.loads(path.read_text()).get("prices", [])
        if path.stem in v1.frozen() and any(not p.get("source") for p in prices):
            unsourced.append(path.stem)
    assert unsourced
    readings = (DOCS / "task-protocol.md").read_text().split("## The owner's readings")
    later = " ".join(readings[1].split("\n## How a task")[0].split())
    assert "2026-12-25" in later and "unsourced" in later, later


def test_the_protocol_counts_the_cards_that_note_an_acceptance():
    """The reading of 2026-12-25 counts the frozen tasks with an unsourced
    price, counts the cards among them that note the owner's acceptance
    (``unsourced_accepted`` in the card's inputs), and names each task whose
    card notes none."""
    unsourced, noted = set(), set()
    for path in sorted((DOCS / "cards").glob("*.json")):
        inputs = json.loads(path.read_text())
        prices = inputs.get("prices", [])
        if path.stem in v1.frozen() and any(not p.get("source") for p in prices):
            unsourced.add(path.stem)
            if inputs.get("unsourced_accepted"):
                noted.add(path.stem)
    readings = (DOCS / "task-protocol.md").read_text().split("## The owner's readings")
    later = " ".join(readings[1].split("\n## How a task")[0].split())
    reading = later[later.rindex("2026-12-25") :]
    froze = re.search(r"\b([A-Za-z-]+) of the ([a-z-]+) froze with", reading)
    assert froze, reading
    frozen = len(v1.frozen())
    assert (_count(froze[1]), _count(froze[2])) == (len(unsourced), frozen), reading
    cards_noting = re.search(r"\b([A-Za-z-]+) of those cards note", reading)
    assert cards_noting and _count(cards_noting[1]) == len(noted), reading
    assert unsourced - noted <= _tasks(reading), reading


# --- known limits (docs-ux-9, docs-ux-13) -----------------------------------


def test_known_limits_names_the_records_without_a_stack():
    lacking = {
        task
        for task, rec in _records().items()
        if not any("stack" in line for line in rec["lines"].values())
    }
    said = [
        p
        for p in _paragraphs(DOCS / "known-limits.md")
        if re.search(r"Python and JAX versions", p)
    ]
    assert said and all(lacking <= _tasks(p) for p in said), said


def test_known_limits_names_the_rooms_measured_on_four_seeds():
    fewer = {
        task for task, rec in _records().items() if rec["lines"]["mpc"].get("seeds")
    }
    for page in (_README, DOCS / "known-limits.md"):
        said = [p for p in _paragraphs(page) if re.search(r"seeds 200 to 203", p)]
        assert said, f"{page.name} says nothing of the rooms on seeds 200 to 203"
        assert any(fewer <= _tasks(p) for p in said), (page.name, fewer)


def test_a_cost_increase_is_printed_with_its_interval_in_its_convention():
    """A line that costs more than the reference: -saving, and its interval
    [-high, -low], so the point lies inside the interval printed beside it."""
    line = json.loads(
        (ROOT / "src/target_gym/data/unscored_lines/plane3d_heading.json").read_text()
    )["lines"]["mpc"]
    lo, hi = line["saving_ci"]
    text = " ".join((DOCS / "known-limits.md").read_text().split())
    more = f"{-100 * line['saving']:,.0f} % more than the reference"
    interval = f"[{-100 * hi:+,.0f} %, {-100 * lo:+,.0f} %]"
    assert f"{more} {interval}" in text, (more, interval)


# --- the first seven steps (docs stream, 2026-12-25) -------------------------
#
# Contract (pilot's brief for the docs stream): getting-started.md holds the
# seven steps a researcher takes first, each one short runnable example that
# the docs tests run; the README and the docs home link each step; an example
# lives in one place only.

_STEPS = DOCS / "getting-started.md"


def _slug(heading: str) -> str:
    """The anchor MkDocs' toc and GitHub both give a heading: lower case, code
    marks and other punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[^\w\s-]", "", heading.lower())
    return re.sub(r"\s+", "-", text.strip())


def _step_sections() -> list[tuple[str, str]]:
    """Each numbered step's heading and its section's text."""
    text = _STEPS.read_text()
    parts = re.split(r"^## (\d\. .+)$", text, flags=re.M)[1:]
    return [
        (heading, body.split("\n## ")[0])
        for heading, body in zip(parts[::2], parts[1::2])
    ]


def test_getting_started_gives_the_seven_steps_in_order():
    numbers = [int(heading.split(".")[0]) for heading, _ in _step_sections()]
    assert numbers == list(range(1, 8)), numbers


def test_each_step_is_one_example_the_docs_tests_run():
    assert len(_step_sections()) == 7
    for heading, body in _step_sections():
        blocks = BLOCK.findall(body)
        assert len(blocks) == 1, (heading, len(blocks))
        assert not blocks[0].lstrip().startswith("# doc: skip"), heading


@pytest.mark.parametrize(
    "page, target",
    [("README.md", "docs/getting-started.md"), ("docs/index.md", "getting-started.md")],
)
def test_the_readme_and_the_docs_home_link_every_step(page, target):
    links = re.findall(
        rf"\]\({re.escape(target)}#([\w-]+)\)", (ROOT / page).read_text()
    )
    assert len(links) == 7 and links == [_slug(h) for h, _ in _step_sections()], links


def test_a_step_example_lives_in_one_place():
    steps = {" ".join(BLOCK.findall(body)[0].split()) for _, body in _step_sections()}
    copies = [
        path.relative_to(ROOT).as_posix()
        for path in _pages()
        if path != _STEPS
        for code in _runnable_blocks(path)
        if " ".join(code.split()) in steps
    ]
    assert len(steps) == 7 and not copies, copies


# --- the planners and the v1 retirement (docs-ux-6, owner 2026-12-25) --------


def _planner_rows() -> dict[str, set[str]]:
    """The MPC table of baselines.md: each planner and the tasks it names."""
    table = (DOCS / "baselines.md").read_text().split("| Planner | Tasks |")[1]
    rows = {}
    for line in table.split("\n")[2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows[cells[0]] = _tasks(cells[1])
    return rows


def test_the_baselines_page_puts_every_task_under_its_planner():
    rows = _planner_rows()
    named = sorted(t for tasks in rows.values() for t in tasks)
    assert named == sorted(_NAMES), "each registered task is in exactly one row"
    (shared,) = [tasks for name, tasks in rows.items() if "interior-point" in name]
    assert shared == _on_the_shared_solver()
    assert rows["None"] == _without_mpc()


def test_the_baselines_page_counts_the_mpcs():
    text = " ".join((DOCS / "baselines.md").read_text().split())
    have, of = re.search(r"(\d+) of the (\d+) also ship an MPC", text).groups()
    assert (int(have), int(of)) == (len(_NAMES) - len(_without_mpc()), len(_NAMES))


def test_no_page_keeps_v1_scored_beside_v2():
    """Owner, 2026-12-25 ("Retire v1, error names v2"): the release that ships
    a task's v2 retires its v1, so no page promises v1 beside v2."""
    pages = [*_CLAIM_PAGES, NOTEBOOK]
    wrong = [
        f"{path.relative_to(ROOT)}: {m.group(0)}"
        for path in pages
        for m in re.finditer(
            r"v2`? beside it|one more release", " ".join(path.read_text().split())
        )
    ]
    assert not wrong, wrong


# --- the citation form on generated pages (docs-ux-4, owner 2026-12-25) ------

#: A task name followed by ``-v<N>`` and not preceded by ``TargetGym/``: a
#: development stamp written as a frozen ID would be.
_STAMP_AS_ID = re.compile(r"(?<![/\w])([a-z0-9_]+)-v(\d+)\b")


def _generated_pages() -> list[pathlib.Path]:
    return [
        DOCS / "environments.md",
        *sorted((DOCS / "environments").glob("*.md")),
        *sorted((DOCS / "cards").glob("*.md")),
    ]


def test_no_generated_page_writes_a_stamp_as_a_frozen_id():
    """``<task>-v<N>`` without the namespace is read as a frozen ID, so it
    must be one; a development stamp is written ``<task>-dev<N>``."""
    frozen = {entry["id"].split("/")[1] for entry in v1.frozen().values()}
    wrong = [
        f"{path.relative_to(ROOT)}: {m.group(0)}"
        for path in _generated_pages()
        for m in _STAMP_AS_ID.finditer(path.read_text())
        if m.group(1) in _NAMES and m.group(0) not in frozen
    ]
    assert not wrong, wrong


@pytest.mark.parametrize("name", sorted(_NAMES))
def test_an_environment_page_cites_what_a_result_on_it_cites(name):
    """docs/api.md's rule: a scored task's frozen ID, any other task's
    development stamp written ``<task>-dev<N>``, each with the package
    version."""
    text = (DOCS / "environments" / f"{name}.md").read_text()
    cell = re.search(
        r"^\| Cite as \| `([^`]+)`, with the package version \|", text, re.M
    )
    entry = v1.frozen().get(name)
    want = entry["id"] if entry else f"{name}-dev{registry.get(name).version}"
    assert cell and cell.group(1) == want, (cell and cell.group(0), want)


# --- wind_turbine's default certified method (audit oracle-7) ----------------

#: Each page's sentence saying wind_turbine's default value has no standard
#: error, true while ``certified.AUTO`` runs the task on its published seeds.
_WIND_SEED_SET = {
    "README.md": "`wind_turbine`\n  the default reads the scoring seeds exactly",
    "docs/index.md": "`wind_turbine` the default reads the scoring seeds exactly",
    "docs/known-limits.md": "On `wind_turbine` the default method reads the",
}


@pytest.mark.parametrize("page", sorted(_WIND_SEED_SET))
def test_the_pages_give_wind_turbines_default_as_certified_runs_it(page):
    """While wind_turbine's certified auto method reads its published seeds
    (``seed_set``, standard error 0), the README, the docs home and known
    limits say so beside their promise of a standard error; once the method
    gives a standard error (the owner's move to MC), no page says it."""
    from target_gym import certified

    seed_set = certified.AUTO.get("wind_turbine") == "seed_set"
    said = " ".join(_WIND_SEED_SET[page].split()) in " ".join(
        (ROOT / page).read_text().split()
    )
    assert said == seed_set, (page, certified.AUTO.get("wind_turbine"))
