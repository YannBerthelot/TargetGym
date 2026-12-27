"""Hidden plants: the design model with a catalogue's perturbations drawn in.

A task's catalogue is the module ``target_gym.transfer.catalogues.<task>``, or
one installed with :func:`register`. It defines:

- ``ENTRIES``: a sequence of :class:`~target_gym.transfer.perturbations.Entry`
  with unique names, at least one carried by ``test`` alone (the class ``dev``
  lacks), and at most one ``delay`` or ``response`` per observation channel.
- ``hidden_env()``, optional: an instance of a subclass of the task's
  environment holding the documented deviations. Its ``default_params`` is the
  task's params class or a subclass whose added fields, at their defaults,
  switch every deviation off, and there it must equal the design model bit for
  bit. A ``deviation`` entry targets one of those fields.

No field entry may target a field a scenario of the task sets
(``overrides`` or ``stream_overrides``).

A plant's environment wraps the design one (or ``hidden_env()``). Its state
and params are the task's own classes with one field added, ``transfer``: on
the state the operators' memory, on the params the realised value of each
generic entry, by name. Spreads and deviations are written into the params'
fields. So every field reads as on the design model, ``tg.make``'s runners and
scenarios work on it, and the eight plants of a split share one compilation.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import pathlib
import zlib
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment

from target_gym.base import true_obs
from target_gym.transfer.perturbations import (
    ACTUATOR_OPS,
    FIELD_OPS,
    SENSOR_OPS,
    SPLITS,
    actuate,
    noise_draw,
    push,
    response_step,
    sensor,
)

#: The dev split's seed: public, so anyone can develop on dev plants.
DEV_SEED = 20261202
#: The test split's seed, drawn from the OS random source and fixed. It is
#: public like everything here: develop on ``dev`` plants, report on ``test``
#: plants. The seed is data (``data/transfer/confirmation/test_seed.json``), outside the
#: operators' fingerprint, so the confirmation's new seed leaves the frozen
#: operators unchanged; records store the seed as a part of its own.
TEST_SEED: int | None = json.loads(
    (
        pathlib.Path(__file__).parents[1]
        / "data"
        / "transfer"
        / "confirmation"
        / "test_seed.json"
    ).read_text()
)["seed"]
#: Plants a split holds at each level.
N_PLANTS = 8
LEVELS = (0, 1, 2, 3)
#: Salt for a plant's own key, folded from the reset key.
_PLANT = 0x504C4E54

_REGISTERED: dict[str, SimpleNamespace] = {}
_INNER: dict[str, environment.Environment] = {}


class PlantId(NamedTuple):
    """One hidden plant: ``make_plant(*plant_id)`` builds it."""

    task: str
    split: str
    index: int
    level: int


def register(task: str, entries=None, hidden_env=None) -> None:
    """Install a catalogue for ``task`` in place of its module: ``entries`` as
    ``ENTRIES`` and ``hidden_env`` as ``hidden_env``. ``entries=None`` removes
    it, and the module is used again."""
    _INNER.pop(task, None)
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
        module = importlib.import_module(f"target_gym.transfer.catalogues.{task}")
    except ModuleNotFoundError as e:
        raise KeyError(f"{task} has no transfer catalogue") from e
    _check(task, tuple(module.ENTRIES))
    return module


def _check(task, entries) -> None:
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"{task}: entry names repeat")
    dynamics = [e.target for e in entries if e.op in ("delay", "response")]
    if len(set(dynamics)) != len(dynamics):
        raise ValueError(f"{task}: two delays or responses on one observation channel")
    if not any(e.splits == ("test",) for e in entries):
        raise ValueError(f"{task}: test needs a class dev lacks (splits=('test',))")
    from target_gym import registry, scenarios

    # A plant is layered onto each scenario's params, and a stream sets each
    # scenario's fields after it: a field both touch would lose one of them.
    suite = scenarios.suite(registry.get(task))
    held = {f for s in suite for f in (*s.overrides, *s.stream_overrides)}
    clash = sorted(e.name for e in entries if e.op in FIELD_OPS and e.target in held)
    if clash:
        raise ValueError(f"{task}: {clash} perturb fields a scenario sets")


def catalogue(task: str) -> tuple:
    """Every entry of ``task``'s catalogue, both splits'."""
    return tuple(_module(task).ENTRIES)


def entries(task: str, split: str) -> tuple:
    """The entries ``split``'s plants carry."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} not in {SPLITS}")
    return tuple(e for e in catalogue(task) if split in e.splits)


def _seed(split: str) -> int:
    if split == "dev":
        return DEV_SEED
    if split != "test":
        raise ValueError(f"split {split!r} not in {SPLITS}")
    if TEST_SEED is None:
        raise RuntimeError("the test split's seed is set at the tag (plants.TEST_SEED)")
    if TEST_SEED == DEV_SEED:
        raise ValueError("TEST_SEED must differ from DEV_SEED")
    return TEST_SEED


def list_plants(task: str, split: str = "dev", level: int = 1) -> list[PlantId]:
    """The ``N_PLANTS`` plants of ``task``'s ``split`` at ``level``."""
    _seed(split)
    entries(task, split)
    if level not in LEVELS:
        raise ValueError(f"level {level} not in {LEVELS}")
    return [PlantId(task, split, i, level) for i in range(N_PLANTS)]


def _draw(entry, seed: int, task: str, index: int) -> float:
    """The entry's ``u`` on plant ``index``: the same at every level, and for
    every entry naming its ``draw``."""
    name = (entry.draw or entry.name).encode()
    rng = np.random.default_rng(
        [seed, zlib.crc32(task.encode()), index, zlib.crc32(name)]
    )
    return float(rng.random())


def _moved(x, entry, level: int, u: float):
    """Field value ``x`` moved by ``entry`` at ``level`` for the draw ``u``;
    an integer field (a count of steps) is rounded to the nearest integer."""
    if isinstance(x, tuple):
        return tuple(_moved(y, entry, level, u) for y in x)
    if isinstance(x, bool) or not np.issubdtype(np.asarray(x).dtype, np.number):
        raise TypeError(f"{entry.op} moves numbers, not {x!r}")
    v = entry.value(level, u)
    if entry.op == "range":
        out = x + entry.magnitude[level] * (v - x)
    else:
        out = x * (1.0 + v) if entry.op == "scale" else x + v
    dtype = np.asarray(x).dtype
    if np.issubdtype(dtype, np.integer):
        if isinstance(out, jax.core.Tracer):  # a draw inside jit or vmap
            return jnp.round(out).astype(jnp.int32 if isinstance(x, int) else dtype)
        out = np.round(out)
        return int(out) if isinstance(x, int) else np.asarray(out).astype(dtype)
    return out


_DESIGN: dict[type, type] = {}


def _rebuild(cls: type, fields: dict):
    """A pickled plant object: ``cls`` with memory, from its fields."""
    return _with_memory(cls)(**fields)


def _reduce(self):
    # The class is built at run time and bound to no module name, so pickle
    # rebuilds it from the design class, which is importable.
    return _rebuild, (_DESIGN[type(self)], {**_fields(self), "transfer": self.transfer})


@functools.cache
def _with_memory(cls: type) -> type:
    """``cls`` with the ``transfer`` field added."""
    name = f"Plant{cls.__name__}"
    namespace = {
        "__annotations__": {"transfer": dict},
        "transfer": struct.field(default_factory=dict, kw_only=True),
        "__module__": __name__,
        "__qualname__": name,
        "__reduce__": _reduce,
    }
    out = struct.dataclass(type(name, (cls,), namespace))
    _DESIGN[out] = cls
    return out


def _fields(obj) -> dict:
    return {
        f.name: getattr(obj, f.name)
        for f in dataclasses.fields(obj)
        if f.init and f.name != "transfer"
    }


def _design(state):
    """``state`` as the design model's class, without the memory."""
    return _DESIGN.get(type(state), type(state))(**_fields(state))


def _inner(task: str, module):
    if task not in _INNER:
        from target_gym import registry

        make = getattr(module, "hidden_env", registry.get(task).make_env)
        _INNER[task] = make()
    return _INNER[task]


def make_plant(
    task: str, split: str = "dev", index: int = 0, level: int = 1, *, params=None
):
    """Hidden plant ``index`` of ``task``'s ``split`` at ``level``: ``(env, params)``.

    ``params`` is the design configuration the plant perturbs: by default the
    scored one (``tg.make``), else a scenario's or a reference's. A scenario
    override applied to the plant's params later replaces a spread on the same
    field, so build a plant per scenario this way. ``params.transfer`` holds
    the realised generic values; the environment refuses params without it.
    The draws depend on the split's seed, the task, ``index`` and each entry's
    name, so a plant is the same on every machine and run.
    """
    seed = _seed(split)
    if not 0 <= index < N_PLANTS or level not in LEVELS:
        raise ValueError(f"index {index} or level {level} out of range")
    module = _module(task)
    carried = entries(task, split)
    inner = _inner(task, module)
    if params is None:
        from target_gym import registry

        params = registry.get(task).make_test_params()
    if type(params) in _DESIGN:
        raise ValueError("these params are a plant's already")
    u = {e.name: _draw(e, seed, task, index) for e in carried}
    p = _with_memory(type(inner.default_params))(**_fields(params), transfer={})
    p = _realised(p, carried, level, u)
    return PlantEnv(inner, carried, p, (task, split, carried, type(inner))), p


def _realised(p, carried, level: int, u: dict):
    """Plant params ``p`` (at the design values) with ``carried``'s values at
    ``level`` for the uniforms ``u``, by entry name: numbers from a host
    draw, arrays from a traced one (``transfer.randomized``)."""
    generic = {
        e.name: jnp.float32(e.value(level, u[e.name]))
        for e in carried
        if e.op not in FIELD_OPS
    }
    p = p.replace(transfer=generic)
    for e in carried:
        if e.op in FIELD_OPS and e.magnitude[level] != 0:
            moved = _moved(getattr(p, e.target), e, level, u[e.name])
            p = p.replace(**{e.target: moved})
    return p


def apply(plant: PlantId, params):
    """``plant``'s params layered onto any design ``params``: a scenario's,
    the reference's, the stream's."""
    return make_plant(*plant, params=params)[1]


class PlantEnv(environment.Environment):
    """A hidden plant: ``inner`` with ``carried``'s generic operators around
    its ``step_env`` and ``get_obs``. Built by :func:`make_plant`; anything it
    does not define is the inner environment's. Two plants of one task and
    split compare equal, so caches keyed on the environment share their
    compilation; their values come from the params. ``step`` and ``reset``
    called without params run this plant's own (``default_params``), and the
    plant's params and states pickle.
    """

    def __init__(self, inner, carried, params, key):
        self.inner, self._params, self._key = inner, params, key
        rank = (ACTUATOR_OPS + SENSOR_OPS).index
        ordered = sorted(
            carried, key=lambda e: rank(e.op) if e.op not in FIELD_OPS else 0
        )
        self._actuators = tuple(e for e in ordered if e.op in ACTUATOR_OPS)
        # Delays first: the other errors apply to what a late reading reports.
        self._sensors = tuple(e for e in ordered if e.op in SENSOR_OPS)
        dt = self._dt(inner.default_params)
        space = inner.action_space(params)
        low, high = (
            np.broadcast_to(space.low, space.shape),
            np.broadcast_to(space.high, space.shape),
        )
        for e in self._actuators:
            if e.op == "split_dead_band" and not low[e.target] < 0 < high[e.target]:
                raise ValueError(
                    f"{e.name}: a split dead band needs a range across zero, not "
                    f"[{low[e.target]}, {high[e.target]}]"
                )
        self._depth = {
            e.name: 1 + round(e.magnitude[-1] / dt)
            for e in self._sensors
            if e.op == "delay"
        }

    def __eq__(self, other):
        return isinstance(other, PlantEnv) and self._key == other._key

    # gymnax compiles ``step`` and ``reset`` with the environment static and
    # reads ``params=None`` as ``self.default_params`` inside the trace. Equal
    # plants share that trace, so the first plant's values would be baked in:
    # None is resolved here, before the compiled call.
    def step(self, key, state, action, params=None):
        """gymnax's ``step``, on this plant's own params when ``params`` is None."""
        return super().step(key, state, action, self._own(params))

    def reset(self, key, params=None):
        """gymnax's ``reset``, on this plant's own params when ``params`` is None."""
        return super().reset(key, self._own(params))

    def _own(self, params):
        return self._params if params is None else params

    def __hash__(self):
        return hash(self._key)

    def __getattr__(self, name):
        if name.startswith("__") or "inner" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def default_params(self):
        return self._params

    def _p(self, params):
        p = self._params if params is None else params
        if not isinstance(getattr(p, "transfer", None), dict):
            raise TypeError(
                "a plant runs on make_plant's params (they carry .transfer)"
            )
        return p

    def _dt(self, p):
        return getattr(self.inner, "control_period", 1) * p.delta_t

    def _with(self, state, p, key=None, obs=None):
        """``state`` with memory: a design state starts fresh memory here, its
        key folded from the reset ``key``, or from the state's own. ``obs`` is
        the state's reading, given at the reset so it draws nothing again."""
        if type(state) in _DESIGN:
            return state
        obs = self.inner.get_obs(state, p) if obs is None else obs
        held = getattr(state, "actuator_held", None)
        key = state.sensor_key if key is None else key
        memory = {"_key": jax.random.key_data(jax.random.fold_in(key, _PLANT))}
        for e in self._actuators:
            at = jnp.asarray(0.0 if held is None else jnp.ravel(held)[e.target])
            at = at.astype(jnp.float32)
            if e.op == "split_dead_band":  # each valve's opening
                at = jnp.stack([jnp.maximum(-at, 0.0), jnp.maximum(at, 0.0)])
            memory[e.name] = at
        for e in self._sensors:
            if e.op == "delay":
                memory[e.name] = jnp.full((self._depth[e.name],), obs[e.target])
            elif e.op == "response":  # the reset's reading, unlagged
                memory[e.name] = jnp.asarray(obs[e.target])
            elif e.op == "noise":  # none on the reset reading: no draw there
                memory[e.name] = jnp.float32(0.0)
        return _with_memory(type(state))(**_fields(state), transfer=memory)

    def _read(self, obs, state, p):
        """The observation the instruments report: ``obs`` through the
        sensor operators."""
        for e in self._sensors:
            memory = state.transfer.get(e.name)
            x = sensor(
                e.op,
                p.transfer[e.name],
                obs[e.target],
                line=memory,
                eps=memory,
                time=state.time,
                dt=self._dt(p),
            )
            obs = obs.at[e.target].set(x)
        return obs

    def reset_env(self, key, params=None):
        p = self._p(params)
        obs, state = self.inner.reset_env(key, p)
        state = self._with(state, p, key, obs)
        return self._read(obs, state, p), state

    def step_env(self, key, state, action, params=None):
        p = self._p(params)
        state = self._with(state, p)
        memory = dict(state.transfer)
        if self._actuators:
            space = self.inner.action_space(p)
            low = jnp.broadcast_to(space.low, space.shape)
            high = jnp.broadcast_to(space.high, space.shape)
            action = jnp.reshape(jnp.asarray(action), space.shape)
            for e in self._actuators:
                out, memory[e.name] = actuate(
                    e.op,
                    p.transfer[e.name],
                    action[e.target],
                    memory[e.name],
                    low[e.target],
                    high[e.target],
                    self._dt(p),
                )
                action = action.at[e.target].set(out)
        obs, new, reward, done, info = self.inner.step_env(
            key, _design(state), action, p
        )
        for e in self._sensors:
            if e.op == "delay":
                memory[e.name] = push(memory[e.name], obs[e.target])
            elif e.op == "response":
                memory[e.name] = response_step(
                    p.transfer[e.name], memory[e.name], obs[e.target], self._dt(p)
                )
            elif e.op == "noise":
                memory[e.name] = noise_draw(memory["_key"], e.salt, new.time)
        new = _with_memory(type(new))(**_fields(new), transfer=memory)
        if "last_state" in info:
            info = {**info, "last_state": new}
        return self._read(obs, new, p), new, reward, done, info

    def get_obs(self, state, params=None, key=None):
        p = self._p(params)
        state = self._with(state, p)
        return self._read(self.inner.get_obs(_design(state), p), state, p)

    def _true_obs(self, state, params=None):
        """The plant now, with no instrument (``base.true_obs``)."""
        return true_obs(self.inner, _design(state), self._p(params))

    get_obs.__wrapped__ = _true_obs

    def is_terminated(self, state, params):
        return self.inner.is_terminated(_design(state), params)

    def is_truncated(self, state, params):
        return self.inner.is_truncated(_design(state), params)

    @property
    def num_actions(self):
        return self.inner.num_actions

    def action_space(self, params=None):
        return self.inner.action_space(params)

    def observation_space(self, params):
        return self.inner.observation_space(params)

    def state_space(self, params):
        return self.inner.state_space(params)
