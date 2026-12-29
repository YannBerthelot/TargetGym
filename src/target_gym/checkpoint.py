"""Checkpoints of a host episode, so that a killed job resumes where it last
saved instead of losing a long run.

``benchmark.run_policy`` takes an :class:`EpisodeCheckpoint`. On start it
resumes from the last save, if there is one; then, every ``EVERY_S`` seconds of
wall time, it saves what the rest of its episode depends on: the step, the
plant's state, the observation, what it has recorded so far, and the policy's
memory (:func:`memory`). Run again on the same checkpoint with a policy built
the same way, the episode is the one never interrupted, bit for bit.

A host policy's memory is whatever its own objects hold: the attributes, list
and dict items and closure cells reachable from it through this repository's
code (TargetGym and its scripts), each kept whole where it is data (an array, a
number, a pytree of them, or any other value that pickles). That covers a
filter's belief, a warm start, the plan in force and a PID's integrators, with
no policy saying what to save. Memory kept in a library's object that does not
pickle is lost: a policy keeps its memory in its own objects.

Kept out of every provenance fingerprint: it decides how a run is kept, not
what it computes.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import pickle
import sys
import tempfile
import time
import types
import warnings

import jax
import numpy as np

__all__ = [
    "EVERY_S",
    "CannotRestore",
    "CannotSave",
    "EpisodeCheckpoint",
    "memory",
    "restore",
]

#: Seconds of wall time between two saves: 20 minutes, within the 15 to 30 of
#: the brief (pilot, 2026-12-09).
EVERY_S = 20 * 60.0

_HERE = pathlib.Path(__file__).resolve()
#: The checkout this module runs from (``src/target_gym`` in it), whose scripts
#: and tests are ours too; None for an installed package.
_CHECKOUT = (
    _HERE.parents[2] if (_HERE.parents[2] / "pyproject.toml").is_file() else None
)
_SCALARS = (bool, int, float, complex, str, bytes, type(None))


class CannotRestore(Exception):
    """A policy whose objects do not hold what a save holds."""


class CannotSave(RuntimeError):
    """A save holding a value that does not pickle; the message names it."""


def _unpicklable(value, path: str):
    """The path and the value of the first part of ``value`` that does not
    pickle, looking into dicts, lists and tuples; None if it all pickles."""
    parts = ()
    if isinstance(value, dict):
        parts = ((f"{path}[{k!r}]", v) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        parts = ((f"{path}[{i}]", v) for i, v in enumerate(value))
    for sub, v in parts:
        found = _unpicklable(v, sub)
        if found is not None:
            return found
    return None if _pickles(value) else (path, value)


def write_atomically(path: pathlib.Path, data: bytes) -> None:
    """``data`` into ``path`` through a temporary file beside it, synced, then
    renamed over it: a kill mid-write leaves the previous file whole."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    with contextlib.suppress(OSError):  # the rename itself, past a power cut
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


class EpisodeCheckpoint:
    """Where one episode is saved, and how often: every ``every_s`` seconds of
    wall time (``EVERY_S`` when None, read at each step), or every
    ``every_steps`` steps where given. ``stamp`` names the run: a save of
    another stamp is not resumed. ``clock`` is the wall clock."""

    def __init__(
        self,
        path,
        stamp=None,
        every_s: float | None = None,
        every_steps: int | None = None,
        clock=time.monotonic,
    ):
        self.path, self.stamp = pathlib.Path(path), stamp
        self.every_s, self.every_steps, self.clock = every_s, every_steps, clock
        self._since, self._step = clock(), 0

    def load(self) -> dict | None:
        """The last save's loop, None if there is none or it is of another run."""
        if not self.path.is_file():
            return None
        try:
            saved = pickle.loads(self.path.read_bytes())
        except Exception as unreadable:  # noqa: BLE001 - any damage: start afresh
            warnings.warn(f"{self.path} is unreadable ({unreadable}): starting afresh")
            return None
        if saved.get("stamp") != self.stamp:
            warnings.warn(f"{self.path} is of another run: starting afresh")
            return None
        self._step = saved["loop"].get("t", 0)
        return saved["loop"]

    def due(self, step: int) -> bool:
        """Whether to save after ``step`` steps."""
        if self.every_steps is not None and step - self._step >= self.every_steps:
            return True
        every = EVERY_S if self.every_s is None else self.every_s
        return self.clock() - self._since >= every

    def save(self, loop: dict) -> None:
        """Save ``loop``, atomically."""
        try:
            data = pickle.dumps(
                {"stamp": self.stamp, "loop": loop}, protocol=pickle.HIGHEST_PROTOCOL
            )
        except Exception as error:
            path, value = _unpicklable(loop, "loop") or ("loop", loop)
            raise CannotSave(
                f"cannot save {self.path}: {path} = {value!r} does not pickle "
                f"({type(error).__name__}: {error})"
            ) from error
        write_atomically(self.path, data)
        self._since, self._step = self.clock(), loop.get("t", self._step)

    def clear(self) -> None:
        """Remove the save, once its episode is kept."""
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()


# --- a policy's memory ----------------------------------------------------------


def _ours(module: str | None) -> bool:
    """Whether code of ``module`` is this repository's: TargetGym, a script run
    as ``__main__``, or a module of the checkout (its scripts and tests)."""
    if not module:
        return False
    if module.split(".", 1)[0] in ("target_gym", "__main__"):
        return True
    path = getattr(sys.modules.get(module), "__file__", None)
    if _CHECKOUT is None or not path:
        return False
    path = pathlib.Path(path).resolve()
    if _CHECKOUT not in path.parents:
        return False
    inner = path.relative_to(_CHECKOUT).parts
    return not {".venv", "site-packages", "dist-packages"} & set(inner)


def _array(x) -> bool:
    return isinstance(x, (np.ndarray, np.generic, jax.Array))


def _is_data(value) -> bool:
    """A value kept whole: a number, an array, or a pytree of them."""
    if isinstance(value, _SCALARS) or _array(value):
        return True
    try:
        leaves, tree = jax.tree.flatten(value)
    except Exception:  # noqa: BLE001 - unflattenable: not data
        return False
    if jax.tree_util.treedef_is_leaf(tree) and leaves and leaves[0] is value:
        return False  # an object, not a pytree of numbers
    return all(isinstance(x, _SCALARS) or _array(x) for x in leaves)


def _pickles(value) -> bool:
    try:
        pickle.dumps(value)
    except Exception:  # noqa: BLE001 - a compiled function, a lock...
        return False
    return True


def memory(root):
    """``root``'s memory: a tree of what the objects reachable from it through
    our code hold, ``("data", value)`` where it is data, which
    :func:`restore` sets into a policy built the same way."""
    seen, keep = set(), []

    def walk(value):
        # A pytree of numbers whose static fields hold code (a controller's
        # closure) does not pickle: it is walked as the object it is.
        if _is_data(value) and _pickles(value):
            return ("data", value)
        if id(value) in seen:
            return ("seen",)
        if isinstance(value, (types.ModuleType, type)):
            return ("skip",)
        if isinstance(value, list):
            kind, parts = "list", None
        elif isinstance(value, tuple):
            kind, parts = "tuple", None
        elif isinstance(value, dict):
            kind, parts = "dict", None
        elif isinstance(value, types.MethodType):
            kind, parts = "method", None
        elif isinstance(value, functools.partial):
            kind, parts = "partial", None
        elif isinstance(value, types.FunctionType):
            if not _ours(value.__module__):
                return ("skip",)
            kind, parts = "fn", None
        elif _ours(type(value).__module__) and hasattr(value, "__dict__"):
            kind, parts = "obj", None
        else:
            return ("data", value) if _pickles(value) else ("skip",)
        seen.add(id(value))
        keep.append(value)  # no id reused while walking
        if kind in ("list", "tuple"):
            parts = [walk(x) for x in value]
        elif kind == "dict":
            parts = {k: walk(v) for k, v in value.items()}
        elif kind == "method":
            parts = walk(value.__self__)
        elif kind == "partial":
            parts = [walk(value.func), [walk(x) for x in value.args]]
            parts.append({k: walk(v) for k, v in value.keywords.items()})
        elif kind == "fn":
            cells = value.__closure__ or ()
            parts = [walk(c.cell_contents) if _full(c) else ("skip",) for c in cells]
        else:
            parts = {k: walk(v) for k, v in vars(value).items()}
        return (kind, parts)

    return walk(root)


def _full(cell) -> bool:
    try:
        cell.cell_contents  # noqa: B018
    except ValueError:  # an empty cell
        return False
    return True


def _same(a, b) -> bool:
    """Whether ``a`` and ``b`` are the same data, bit for bit."""
    if type(a) is not type(b):
        return False
    try:
        la, ta = jax.tree.flatten(a)
        lb, tb = jax.tree.flatten(b)
        if ta != tb:
            return False
    except Exception:  # noqa: BLE001
        return pickle.dumps(a) == pickle.dumps(b)
    for x, y in zip(la, lb, strict=True):
        if type(x) is not type(y):
            return False
        if _array(x):
            if getattr(x, "weak_type", None) != getattr(y, "weak_type", None):
                return False
            if _bits(x) != _bits(y):
                return False
        elif isinstance(x, _SCALARS):
            if x != y and not (x != x and y != y):  # NaN is NaN
                return False
        elif pickle.dumps(x) != pickle.dumps(y):
            return False
    return True


def _bits(x):
    """An array's dtype, shape and bytes, a typed key's by its data."""
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    x = np.asarray(x)
    return x.dtype, x.shape, x.tobytes()


def restore(root, saved):
    """Set ``saved`` (:func:`memory`'s) into ``root``, a policy built the same
    way, and return it, or a new value where ``root`` is immutable (a tuple).
    Raises :class:`CannotRestore`, having changed nothing, where ``root``'s
    objects do not hold what ``saved`` holds."""
    _restore(root, saved, "policy", set(), apply=False)
    return _restore(root, saved, "policy", set(), apply=True)


def _set(obj, name, value, apply):
    if apply:
        object.__setattr__(obj, name, value)


def _restore(value, saved, path, seen, apply):
    tag, parts = saved[0], saved[1] if len(saved) > 1 else None
    if tag == "data":
        return value if _same(value, parts) else parts
    if tag in ("skip", "seen") or id(value) in seen:
        return value
    seen.add(id(value))
    if tag == "list":
        if not isinstance(value, list) or len(value) != len(parts):
            raise CannotRestore(f"{path} is not the list it was")
        for i, sub in enumerate(parts):
            new = _restore(value[i], sub, f"{path}[{i}]", seen, apply)
            if apply and new is not value[i]:
                value[i] = new
        return value
    if tag == "tuple":
        if not isinstance(value, tuple) or len(value) != len(parts):
            raise CannotRestore(f"{path} is not the tuple it was")
        items = [
            _restore(x, sub, f"{path}[{i}]", seen, apply)
            for i, (x, sub) in enumerate(zip(value, parts, strict=True))
        ]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        return type(value)._make(items) if hasattr(value, "_make") else tuple(items)
    if tag == "dict":
        if not isinstance(value, dict) or set(value) != set(parts):
            raise CannotRestore(f"{path} does not hold the keys it held")
        for k, sub in parts.items():
            new = _restore(value[k], sub, f"{path}[{k!r}]", seen, apply)
            if apply and new is not value[k]:
                value[k] = new
        return value
    if tag == "method":
        if not isinstance(value, types.MethodType):
            raise CannotRestore(f"{path} is not a method")
        _keep(value.__self__, _restore(value.__self__, parts, path, seen, apply), path)
        return value
    if tag == "partial":
        if not isinstance(value, functools.partial):
            raise CannotRestore(f"{path} is not a partial")
        func, args, keywords = parts
        _keep(value.func, _restore(value.func, func, path, seen, apply), path)
        for i, (x, sub) in enumerate(zip(value.args, args, strict=True)):
            _keep(x, _restore(x, sub, f"{path}.args[{i}]", seen, apply), path)
        for k, sub in keywords.items():
            x = value.keywords[k]
            _keep(x, _restore(x, sub, f"{path}.keywords[{k}]", seen, apply), path)
        return value
    if tag == "fn":
        cells = (
            value.__closure__ or () if isinstance(value, types.FunctionType) else None
        )
        if cells is None or len(cells) != len(parts):
            raise CannotRestore(f"{path} is not the function it was")
        for i, (cell, sub) in enumerate(zip(cells, parts, strict=True)):
            if sub[0] == "skip":
                continue
            if not _full(cell):
                raise CannotRestore(f"{path}'s cell {i} is empty")
            old = cell.cell_contents
            new = _restore(old, sub, f"{path}<cell {i}>", seen, apply)
            if apply and new is not old:
                cell.cell_contents = new
        return value
    # an object of ours
    if not hasattr(value, "__dict__") or not _ours(type(value).__module__):
        raise CannotRestore(f"{path} is not the object it was")
    attrs = vars(value)
    for name, sub in parts.items():
        if name not in attrs:
            if sub[0] != "data":
                raise CannotRestore(f"{path}.{name} was made during the episode")
            _set(value, name, sub[1], apply)
            continue
        old = attrs[name]
        new = _restore(old, sub, f"{path}.{name}", seen, apply)
        if new is not old:
            _set(value, name, new, apply)
    return value


def _keep(old, new, path):
    """A value that cannot be replaced in place (in a bound method, a partial)."""
    if new is not old:
        raise CannotRestore(f"{path} holds data that cannot be set back")
