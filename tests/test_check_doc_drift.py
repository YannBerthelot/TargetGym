"""The merged-comment check in ``scripts/check_doc_drift.py``.

Contract: a comment is merged when one comment token holds a second ``#``
(two comments run together on one line). Only comment tokens count: a ``#``
inside a string literal, such as a markdown heading a generator writes, is
data, not a comment. Whole-line comments, tool pragmas and hex colours are
allowed, as the script's docstring says.
"""

from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _drift():
    spec = importlib.util.spec_from_file_location(
        "check_doc_drift", ROOT / "scripts" / "check_doc_drift.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_markdown_heading_in_a_string_is_not_a_merged_comment():
    source = 'HEADINGS = (\n    "## The record",\n    "## Caveats",\n)\n'
    assert _drift().merged_comments(source) == []


def test_two_comments_run_together_are_reported_with_their_line():
    source = "x = 1\ny = 2  # first note # second note\n"
    assert [line for line, _ in _drift().merged_comments(source)] == [2]


def test_a_hash_in_a_string_before_a_real_comment_does_not_count():
    source = 'label = "#1"  # one comment\n'
    assert _drift().merged_comments(source) == []


def test_whole_line_comments_pragmas_and_colours_are_allowed():
    source = (
        "# a whole-line comment may say # twice\n"
        "x = 1  # noqa # reason\n"
        "c = 2  # colour #ff8800\n"
    )
    assert _drift().merged_comments(source) == []
