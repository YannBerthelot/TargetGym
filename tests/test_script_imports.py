"""Every ``target_gym`` import in ``scripts/`` resolves.

Contract (audit item core-cleanup-5, 2026-12-25): a script cited as the source
of a number must still run, so each module a script imports from the package
exists, and each name it imports is bound at the top of that module or is one
of its submodules. Checked statically, from the source, so the test imports
nothing and costs well under a second. Imports inside functions count too: a
lazy import that no longer resolves fails only when its branch runs.
"""

from __future__ import annotations

import ast
import functools
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


@functools.cache
def _module(name: str) -> pathlib.Path | None:
    """The file of module ``name``, its folder for a namespace package, or
    None when it does not exist."""
    path = SRC.joinpath(*name.split("."))
    for candidate in (path / "__init__.py", path.with_suffix(".py")):
        if candidate.is_file():
            return candidate
    return path if path.is_dir() else None


@functools.cache
def _bound(path: pathlib.Path) -> set[str] | None:
    """The names bound at the top of module ``path`` (inside a top-level ``if``
    or ``try`` too), or None when the module can bind any name (a star import
    or a module ``__getattr__``)."""
    if path.is_dir():
        return set()
    names: set[str] = set()
    for top in ast.parse(path.read_text()).body:
        nested = isinstance(top, (ast.If, ast.Try))
        for node in ast.walk(top) if nested else [top]:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = getattr(node, "targets", [getattr(node, "target", None)])
                for target in targets:
                    for leaf in ast.walk(target):
                        if isinstance(leaf, ast.Name):
                            names.add(leaf.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in node.names):
                    return None
                for alias in node.names:
                    names.add((alias.asname or alias.name).split(".")[0])
    return None if "__getattr__" in names else names


#: An import of the package, at any indent, a parenthesised list included.
_IMPORT = re.compile(
    r"^[ \t]*(from[ \t]+target_gym\S*[ \t]+import[ \t]+(?:\([^)]*\)|[^\n]*)"
    r"|import[ \t]+target_gym[^\n]*)",
    re.M,
)


def _imports(text: str):
    """Each import of ``text`` as a parsed node, its line number set. Only the
    import statements are parsed, so the scan stays fast; a statement the
    pattern cuts short (a comment holding a parenthesis) parses the file."""
    nodes = []
    for match in _IMPORT.finditer(text):
        try:
            node = ast.parse(match.group(1)).body[0]
        except SyntaxError:
            tree = ast.parse(text)
            return [
                n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            ]
        node.lineno = text.count("\n", 0, match.start()) + 1
        nodes.append(node)
    return nodes


def _unresolved(script: pathlib.Path) -> list[str]:
    out = []
    for node in _imports(script.read_text()):
        if isinstance(node, ast.Import):
            wanted = [(a.name, []) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            wanted = [(node.module, [a.name for a in node.names])]
        else:
            continue
        for module, names in wanted:
            if module.split(".")[0] != "target_gym":
                continue
            path = _module(module)
            if path is None:
                out.append(f"line {node.lineno}: no module {module}")
                continue
            bound = _bound(path) if names else set()
            for name in names if bound is not None else []:
                if name not in bound and _module(f"{module}.{name}") is None:
                    out.append(f"line {node.lineno}: {module} has no {name}")
    return out


def test_every_package_import_in_the_scripts_resolves():
    broken = {
        str(script.relative_to(ROOT)): problems
        for script in sorted((ROOT / "scripts").rglob("*.py"))
        if (problems := _unresolved(script))
    }
    assert not broken, broken


def test_a_missing_name_is_caught(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text("from target_gym.provenance import no_such_name\n")
    assert _unresolved(script) == ["line 1: target_gym.provenance has no no_such_name"]
