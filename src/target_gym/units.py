"""Units of the params fields, for the generated environment pages.

Each package that defines a params class keeps a ``param_units.json`` beside
it for the fields its classes add ("-" marks a dimensionless value), and
``target_gym/param_units.json`` covers ``EnvParams``. Units document a value
and change none, so they live outside the fingerprinted code.
"""

import functools
import json
import pathlib
import sys


@functools.cache
def _package_units(directory: pathlib.Path) -> dict[str, str]:
    path = directory / "param_units.json"
    return json.loads(path.read_text()) if path.exists() else {}


def param_units(params_cls: type) -> dict[str, str]:
    """Units of a params class's fields, merged over its bases' packages."""
    units: dict[str, str] = {}
    for cls in reversed(params_cls.__mro__):
        module = sys.modules.get(cls.__module__)
        path = getattr(module, "__file__", None)
        if path is not None:
            units.update(_package_units(pathlib.Path(path).parent))
    return units
