"""Hidden plants: the design model with a catalogue's perturbations drawn in.

A task's catalogue is the module ``target_gym.transfer.catalogue.<task>``, or
one installed with :func:`register`. It defines:

- ``ENTRIES``: a sequence of :class:`~target_gym.transfer.perturbations.Entry`
  with unique names, at least one carried by ``test`` alone (the class ``dev``
  lacks), and at most one ``delay`` per observation channel.
- ``hidden_env()``, optional: an instance of a subclass of the task's
  environment holding the documented deviations. Its ``default_params`` is the
  task's params class or a subclass whose added fields, at their defaults,
  switch every deviation off, and there it must equal the design model bit for
  bit. A ``deviation`` entry targets one of those fields.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

from target_gym.transfer.perturbations import SPLITS

_REGISTERED: dict[str, SimpleNamespace] = {}


def register(task: str, entries=None, hidden_env=None) -> None:
    """Install a catalogue for ``task`` in place of its module: ``entries`` as
    ``ENTRIES`` and ``hidden_env`` as ``hidden_env``. ``entries=None`` removes
    it, and the module is used again."""
    if entries is None:
        _REGISTERED.pop(task, None)
        return
    module = SimpleNamespace(ENTRIES=tuple(entries))
    if hidden_env is not None:
        module.hidden_env = hidden_env
    _check(task, module.ENTRIES)
    _REGISTERED[task] = module


def _module(task: str):
    if task in _REGISTERED:
        return _REGISTERED[task]
    try:
        module = importlib.import_module(f"target_gym.transfer.catalogue.{task}")
    except ModuleNotFoundError as e:
        raise KeyError(f"{task} has no transfer catalogue") from e
    _check(task, tuple(module.ENTRIES))
    return module


def _check(task, entries) -> None:
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"{task}: entry names repeat")
    delays = [e.target for e in entries if e.op == "delay"]
    if len(set(delays)) != len(delays):
        raise ValueError(f"{task}: two delays on one observation channel")
    if not any(e.splits == ("test",) for e in entries):
        raise ValueError(f"{task}: test needs a class dev lacks (splits=('test',))")


def catalogue(task: str) -> tuple:
    """Every entry of ``task``'s catalogue, both splits'."""
    return tuple(_module(task).ENTRIES)


def entries(task: str, split: str) -> tuple:
    """The entries ``split``'s plants carry."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} not in {SPLITS}")
    return tuple(e for e in catalogue(task) if split in e.splits)
