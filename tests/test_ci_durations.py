"""The durations recorder CI's shard balance reads (scripts/ci_durations.py).

Contract, from the script's docstring and tests/conftest.py, which looks each
collected test's node id up in tests/ci_durations.json: ``parse`` gives the
seconds of each test id in a pytest ``--durations`` report, setup, call and
teardown summed. The id is the whole node id, a parametrized id's brackets
included even where its parameters hold spaces, since that is the key the
shards look up. A GitHub log line's prefix (job, step, timestamp) is not part of
it, and lines that report no duration are skipped.
"""

import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ci_durations = importlib.import_module("ci_durations")

STAMP = "test (3)\tRun tests\t2026-12-09T10:00:00.0000000Z "


def test_a_parametrized_id_with_spaces_keeps_its_whole_id():
    report = STAMP + "4.50s call     tests/test_a.py::test_b[normal day - seed 200]"
    assert ci_durations.parse(report) == {
        "tests/test_a.py::test_b[normal day - seed 200]": 4.5
    }


def test_the_phases_of_one_test_are_summed():
    report = "\n".join(
        STAMP + f"{s}s {phase}    tests/test_a.py::test_c[x y]"
        for s, phase in (("1.00", "setup"), ("3.00", "call"), ("0.50", "teardown"))
    )
    # 1.0 + 3.0 + 0.5
    assert ci_durations.parse(report) == {"tests/test_a.py::test_c[x y]": 4.5}


def test_a_plain_id_ends_at_the_line_end_and_other_lines_are_skipped():
    report = "\n".join(
        [
            STAMP + "============ slowest durations ============",
            STAMP + "3.20s call     tests/test_a.py::test_d   \r",
            STAMP + "(12 durations < 3s hidden.  Use -vv to show these durations.)",
        ]
    )
    assert ci_durations.parse(report) == {"tests/test_a.py::test_d": 3.2}
