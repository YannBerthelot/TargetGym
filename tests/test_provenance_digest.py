"""The source digest and parameter values behind every fingerprint.

Contract (``target_gym.provenance``'s module docstring; audit item
core-cleanup-1, approved by the owner on 2026-12-25): the digest ignores
comments, docstrings and formatting, and every other edit moves it, including
an edit that changes behaviour only through a name: a keyword argument, an
import's source, alias or level, an exception's bound name, a global
declaration or an f-string conversion. A fingerprint also covers every
parameter value, nested parameter groups included (``param_values``), and
refuses a value it cannot read rather than skip it.
"""

from __future__ import annotations

import dataclasses

import pytest

from target_gym import provenance

digest = provenance._stable_ast_digest

UNCHANGED = {
    "formatting and a comment": ("x = f(a, b)\n", "x = f( a,\n      b )  # why\n"),
    "a docstring": (
        "def f():\n    return 1\n",
        'def f():\n    """What f returns."""\n    return 1\n',
    ),
}

MOVED = {
    "swapped keyword names": ("s.replace(T=a, T_j=b)\n", "s.replace(T_j=a, T=b)\n"),
    "swapped bounds": (
        "uniform(k, minval=0.0, maxval=1.0)\n",
        "uniform(k, maxval=0.0, minval=1.0)\n",
    ),
    "an import's source": (
        "from target_gym.plane.env import step\n",
        "from target_gym.plane3d.env import step\n",
    ),
    "an imported module": ("import numpy as np\n", "import jax.numpy as np\n"),
    "an import's alias": ("from m import a as b\n", "from m import a as c\n"),
    "a relative import's level": ("from . import x\n", "from .. import x\n"),
    "an exception's bound name": (
        "try:\n    f()\nexcept E as a:\n    g(a)\n",
        "try:\n    f()\nexcept E as b:\n    g(a)\n",
    ),
    "a global declaration": (
        "def f():\n    global a\n    a = 1\n",
        "def f():\n    global b\n    a = 1\n",
    ),
    "an f-string conversion": ("y = f'{x!r}'\n", "y = f'{x!s}'\n"),
}


@pytest.mark.parametrize("before, after", UNCHANGED.values(), ids=UNCHANGED)
def test_prose_and_layout_leave_the_digest(before, after):
    assert digest(before) == digest(after)


@pytest.mark.parametrize("before, after", MOVED.values(), ids=MOVED)
def test_an_edit_that_changes_behaviour_moves_the_digest(before, after):
    assert digest(before) != digest(after)


@dataclasses.dataclass(frozen=True)
class _Loop:
    gain: float = 1.0


@dataclasses.dataclass(frozen=True)
class _Params:
    mass: float = 2.0
    loop: _Loop = _Loop()


def test_a_nested_parameter_moves_the_values():
    moved = _Params(loop=_Loop(gain=1.5))
    assert provenance.param_values(moved) != provenance.param_values(_Params())


def test_a_top_level_parameter_moves_the_values():
    moved = _Params(mass=2.5)
    assert provenance.param_values(moved) != provenance.param_values(_Params())


def test_a_value_the_fingerprint_cannot_read_is_refused():
    @dataclasses.dataclass(frozen=True)
    class Odd:
        thing: object = dataclasses.field(default_factory=object)

    with pytest.raises(TypeError, match="thing"):
        provenance.param_values(Odd())
