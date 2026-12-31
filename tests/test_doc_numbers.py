"""Every result figure on the hand-written pages is checked against its data.

Contract (the pilot's brief for the docs stream, 2026-12-25): a number on a page
is either generated from its data file or checked against that file by a test.
Generated pages (the cards, the environment pages and reference) are checked by
``--check`` runs of their generators; this module checks the pages written by
hand that a newcomer reads.

A result figure is a percentage or a quantity with a unit (time, throughput,
steps, episodes, runs, trips). Counts in words, seeds, dates and versions are
not figures here; ``tests/test_docs.py`` checks the counts.

Where a figure comes from, best first:

- a sentence that names tasks: a figure that the named tasks' data holds, read
  from the v1 record or the unscored line (each line's saving, its interval and
  its per-scenario savings, in either sign), or written in the task's card
  inputs (``docs/cards/<task>.json``), where a measured figure is first
  recorded;
- a dedicated check below, for the suite table, the learned lines' training
  and the throughput table's own arithmetic;
- ``NOT_DATA``, which names each remaining figure with the reason it has no
  data file, so that every unchecked figure is written down.

``test_every_result_figure_is_accounted_for`` lists the figures of each page
and fails on any that none of these covers. A figure in a sentence naming a
task that its data does not hold also fails there: the page and the data
disagree, or the figure needs a dedicated check.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re

import pytest

import target_gym as tg
from target_gym import registry, scorecard, v1

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

PAGES = [
    "README.md",
    "docs/index.md",
    "docs/getting-started.md",
    "docs/comparing.md",
    "docs/api.md",
    "docs/known-limits.md",
    "docs/vision.md",
    "docs/task-protocol.md",
    "docs/baselines.md",
    "docs/performance.md",
]

_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
_UNIT = (
    r"(?:\s?%|\s(?:thousand|million)\b"
    r"|\s?(?:h|s|ms|min|minutes|seconds|steps|episodes|runs|trips|cores|CPUs)\b)"
)
#: A figure: a number, or a range "a to b", with its unit.
FIGURE = re.compile(rf"(?<![\w.#/-]){_NUMBER}(?:\s(?:to|and)\s{_NUMBER})?{_UNIT}")

NAMES = set(registry.env_names())
UNSCORED = ROOT / "src" / "target_gym" / "data" / "unscored_lines"

#: Figures with no data file in the package, each with where it comes from.
#: Keyed by page, then by the figure as the page prints it.
NOT_DATA: dict[str, dict[str, str]] = {
    "README.md": {
        "95 %": "the interval's level, a constant of tg.score",
    },
    "docs/index.md": {
        "30 h": "the glass's residence time, a physics fact sourced in "
        "glass_furnace/PHYSICS.md",
    },
    "docs/getting-started.md": {
        "95 %": "the interval's level, a constant of tg.score",
    },
    "docs/comparing.md": {
        "95 %": "the interval's level, a constant of tg.score",
    },
    "docs/known-limits.md": {
        "4 %": "the GPU study of PR 353 (wind_turbine's MPC on GPU against "
        "CPU), whose episodes are not kept in the package",
    },
    "docs/baselines.md": {
        "0.1 s": "solve times seen while building the oracles, not recorded",
        "40 minutes": "the protocol-era record run's wall time, not recorded",
        "10%": "a tolerance in tests/test_baselines.py, stated as the test has it",
    },
    "docs/performance.md": {
        "32 CPUs": "the machine's size, stated with its model on the page",
        "12 %": "two runs of hvac at batch 256, 233 and 263 thousand, both "
        "given beside it",
        "233 and 263 thousand": "two runs of hvac at batch 256: the table keeps "
        "the second, which _throughput checks; the first run is not kept",
        "2.5 s": "the aircraft's short period, a physics fact sourced in "
        "plane/PHYSICS.md",
    },
}


def _text(page: str) -> str:
    """The page's prose: no code, inline code, link targets, HTML or dates."""
    text = (ROOT / page).read_text()
    text = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    text = re.sub(r"\]\([^)]*\)|https?://\S+|<[^>]+>", "", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", text)
    return text


def _items(page: str) -> list[str]:
    """The page's paragraphs, list items and table rows, each on one line."""
    out = []
    for block in re.split(r"\n\s*\n", _text(page)):
        if block.lstrip().startswith("|"):
            parts = block.split("\n")
        else:
            parts = re.split(r"\n(?=\s*[-*] |\s*\d+\. )", block)
        out += [" ".join(part.split()) for part in parts]
    return [item for item in out if item]


def _sentences(page: str) -> list[tuple[str, set[str]]]:
    """The page's sentences, each with the tasks it names, or with the tasks
    its paragraph or list item names when the sentence names none."""
    out = []
    for item in _items(page):
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z`\[*])", item):
            out.append((sentence, _tasks(sentence) or _tasks(item)))
    return out


def _figures(sentence: str) -> list[str]:
    bare = re.sub(r"`[^`]*`", "", sentence)
    return [" ".join(m.group(0).split()) for m in FIGURE.finditer(bare)]


def _tasks(sentence: str) -> set[str]:
    return set(re.findall(r"`([a-z0-9_]+)`", sentence)) & NAMES


def _value(token: str) -> tuple[float, int]:
    """A figure's number and its decimals: '+1,519.5 %' -> (1519.5, 1)."""
    number = re.match(_NUMBER, token).group(0).replace(",", "")
    decimals = len(number.split(".")[1]) if "." in number else 0
    return float(number), decimals


def _record(task: str) -> dict | None:
    rec = v1.record(task)
    if rec is None and (UNSCORED / f"{task}.json").is_file():
        rec = json.loads((UNSCORED / f"{task}.json").read_text())
    return rec


def _percents(task: str) -> list[float]:
    """Every saving the task's record holds, in percent, in both signs: a
    cost increase is printed as minus the saving."""
    rec = _record(task)
    if rec is None:
        return []
    out = []
    for line in rec["lines"].values():
        out += [line["saving"], *line["saving_ci"]]
        out += [row["saving"] for row in line["scenarios"]]
    return [s * 100 * k for s in out for k in (1, -1)]


def _card_figures(task: str) -> set[str]:
    path = DOCS / "cards" / f"{task}.json"
    if not path.is_file():
        return set()
    return {" ".join(m.group(0).split()) for m in FIGURE.finditer(path.read_text())}


def _matches(token: str, task: str) -> bool:
    if token in _card_figures(task):
        return True
    if not token.endswith("%"):
        return False
    number, decimals = _value(token)
    signed = -number if token.lstrip().startswith("-") else number
    tol = 0.5 * 10**-decimals + 1e-9
    return any(abs(c - signed) <= tol for c in _percents(task))


# --- dedicated checks: each returns the figures it checked, by page ----------


def _suite_table() -> dict[str, list[str]]:
    """The README's suite table: each task's room, as its v1 record has it."""
    table = (ROOT / "README.md").read_text().split("| Task | Plant |")[1]
    checked = []
    for row in table.split("\n")[2:]:
        if not row.startswith("|"):
            break
        task = re.search(r"\[`([a-z0-9_]+)`\]", row).group(1)
        printed = row.rstrip(" |").rsplit("|", 1)[1].strip()
        room = scorecard.lines(task)["room"]
        assert printed == f"{100 * room:+.1f} %", (task, printed, room)
        checked.append(printed)
    assert len(checked) == len(tg.FLAGSHIP)
    return {"README.md": checked}


def _learned_lines() -> dict[str, list[str]]:
    """The PPO and SAC lines' training and outcomes, from the v1 records."""
    trained = [
        rec["lines"][x]["training"]
        for rec in map(v1.record, tg.FLAGSHIP)
        for x in ("ppo", "sac")
    ]
    runs = {t["runs"] for t in trained}
    steps = {t["steps"] for t in trained}
    assert runs == {30} and steps == {204_800}, (runs, steps)
    plane = v1.record("plane")
    ppo = plane["lines"]["ppo"]
    crashed = sum(row["policy_trips"] for row in ppo["scenarios"])
    episodes = ppo["training"]["runs"] * len(plane["seeds"]) * len(ppo["scenarios"])
    # plane-v2 (owner, 2026-12-30, "Approve"); plane-v1 crashed in 415.
    assert (crashed, episodes) == (179, 2700), (crashed, episodes)
    runs = v1.record("unstable_cstr")["lines"]["ppo"]["run_savings"]
    (saving, alike), _ = collections.Counter(round(s, 3) for s in runs).most_common(2)
    # unstable_cstr-v2 (owner, 2026-12-31, "Approve"); unstable_cstr-v1: 22.
    assert (alike, len(runs), round(1 - saving)) == (14, 30, 124), (alike, saving)
    about = "200,000 steps"  # "about": 204,800 within 3 %
    exact = "204,800 steps"
    return {
        "README.md": ["30 runs", "30 runs", about],
        "docs/known-limits.md": ["30 runs", about, "2,700 episodes", "30 runs"],
        "docs/task-protocol.md": ["30 runs", exact],
    }


def _throughput() -> dict[str, list[str]]:
    """performance.md's prose against its own table (the table is the
    measurement's record), and the README's range against the table."""
    text = (DOCS / "performance.md").read_text()
    rows = dict(
        (name, (float(a), float(b)))
        for name, a, b in re.findall(
            r"^\| `(\w+)` \| ([\d.]+) \| ([\d.]+) \|", text, re.M
        )
    )
    b256 = {name: b for name, (_, b) in rows.items()}

    def seconds(name):  # the protocol's largest budget, 1e7 steps, at batch 256
        return 1e7 / (b256[name] * 1e3)

    assert round(seconds("first_order")) == 7
    assert round(seconds("formation") / 60) == 23
    assert round(seconds("unstable_cstr")) == 9
    assert round(seconds("hvac")) == 38
    assert round(seconds("reactor")) == 79
    assert round(seconds("distillation") / 60) == 6
    assert round(seconds("plane3d_racetrack") / 60) == 8
    one_aircraft = [b256[n] for n in ("plane", "plane_sine", "plane_energy",
                                      "plane3d_heading", "plane3d_circle",
                                      "plane3d_racetrack")]  # fmt: skip
    assert (round(min(one_aircraft)), round(max(one_aircraft))) == (22, 25)
    assert round(b256["plane3d_figure8"]) == 16
    assert all(abs(b256[n] - 14) < 1 for n in ("patrol", "wake_surf"))  # "about"
    assert round(b256["formation"]) == 7
    assert b256["hvac"] == 263
    low, high = min(b256.values()), max(b256.values())
    # Printed to one figure past the point, rounding half up: 1450 -> 1.5.
    assert round(low) == 7 and abs(high / 1e3 - 1.5) <= 0.05 + 1e-9, (low, high)
    return {
        "README.md": ["7 thousand", "1.5 million"],
        "docs/performance.md": [
            "7 seconds",
            "23 minutes",
            "9 seconds",
            "6 minutes",
            "8 minutes",
            "22 to 25 thousand",
            "16 thousand",
            "14 thousand",
            "7 thousand",
        ],  # fmt: skip
    }


def _episode_length() -> dict[str, list[str]]:
    """The episode-length gaps known-limits.md lists, as the strict expected
    failures of tests/test_episode_length.py state them (the large tier keeps
    each failure, and the issue it links holds the measurement)."""
    from tests.test_episode_length import CYCLE_GAPS

    assert CYCLE_GAPS["battery"].startswith("2-step cycles against a settle of 6,")
    assert CYCLE_GAPS["four_tank"].startswith(
        "cycles of 299 and 1000 steps against a settle of 581,"
    )
    return {"docs/known-limits.md": ["2 steps", "299 and 1000 steps"]}


def _code_defaults() -> dict[str, list[str]]:
    """Defaults the pages quote, as the code sets them: the 3D path tasks'
    gradient MPC plans 30 steps, and certified.value runs 1,024 episodes."""
    import inspect

    from target_gym import certified
    from target_gym.plane3d.oracle import make_plane3d_mpc

    horizon = inspect.signature(make_plane3d_mpc).parameters["horizon"].default
    episodes = inspect.signature(certified.value).parameters["episodes"].default
    assert (horizon, episodes) == (30, 1024), (horizon, episodes)
    return {
        "docs/baselines.md": ["30 steps"],
        "docs/getting-started.md": ["1,024 episodes"],
    }


CHECKS = (_suite_table, _learned_lines, _throughput, _episode_length, _code_defaults)


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__.strip("_"))
def test_a_dedicated_check_holds(check):
    claimed = check()
    for page, figures in claimed.items():
        on_page = collections.Counter(
            f for s, _ in _sentences(page) for f in _figures(s)
        )
        missing = collections.Counter(figures) - on_page
        assert not missing, f"{page} no longer prints {dict(missing)}"


@pytest.mark.parametrize("page", PAGES)
def test_every_result_figure_is_accounted_for(page):
    claimed = collections.Counter()
    for check in CHECKS:
        claimed.update(check().get(page, []))
    exempt = NOT_DATA.get(page, {})
    unaccounted = []
    for sentence, tasks in _sentences(page):
        for token in _figures(sentence):
            if any(_matches(token, task) for task in tasks):
                continue
            if claimed[token] > 0:
                claimed[token] -= 1
                continue
            if token in exempt:
                continue
            unaccounted.append(f"{token!r} in: {sentence[:120]}")
    assert not unaccounted, "\n".join(unaccounted)


def test_every_exemption_is_still_on_its_page():
    stale = [
        f"{page}: {token}"
        for page, tokens in NOT_DATA.items()
        for token in tokens
        if token not in {f for s, _ in _sentences(page) for f in _figures(s)}
    ]
    assert not stale, stale
