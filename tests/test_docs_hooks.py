"""The docs build hook that renders the Sphinx roles the docstrings use.

Contract (docs-stream finding, 2026-12-28): mkdocstrings renders Google-style
docstrings as Markdown, so a Sphinx role such as ``:data:`GROUPS``` reached the
API page as the raw text ":data:" before the name in code. On the built page
the role reads as the name in code alone, a ``~`` prefix dropped as Sphinx
drops it; any other colon before code is the author's text and stays.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def hooks():
    spec = importlib.util.spec_from_file_location(
        "docs_hooks", ROOT / "docs" / "hooks.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "html, shown",
    [
        ("One of :data:<code>GROUPS</code>.", "One of <code>GROUPS</code>."),
        (
            "see :func:<code>make</code> and :class:<code>Expert</code>",
            "see <code>make</code> and <code>Expert</code>",
        ),
        ("at :meth:<code>Reference.params</code>", "at <code>Reference.params</code>"),
        ("a :class:<code>~target_gym.api.Expert</code>", "a <code>Expert</code>"),
    ],
)
def test_a_sphinx_role_reads_as_the_name_in_code(hooks, html, shown):
    assert hooks.on_page_content(html, None, None, None) == shown


def test_a_colon_before_code_that_is_no_role_stays(hooks):
    html = "the ratio:<code>x</code>, and key:<code>y</code>"
    assert hooks.on_page_content(html, None, None, None) == html
