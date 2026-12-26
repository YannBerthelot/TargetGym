"""What a hidden plant changes, and the generic operators that change it.

An :class:`Entry` is one line of a task's perturbation catalogue: one way the
real plant differs from the design model, with its magnitude at each level.
The generic operators below act on the action before ``step_env`` and on the
observation after ``get_obs``. They are pure JAX functions of a realised value
(``v``, from the plant's params) and a memory (in the plant's state), so a
rollout through them jits, vmaps and differentiates, and ``v = 0`` returns
their input bit for bit.

Kept out of every task package and of ``base.py``: nothing here enters a
fingerprint (``provenance._env_sources``).
"""

from __future__ import annotations

import dataclasses
import zlib

import jax
import jax.numpy as jnp

KINDS = ("generic", "spread", "deviation")
#: On an action channel (``Entry.target`` an index into the action).
ACTUATOR_OPS = ("dead_band", "split_dead_band", "lag", "rate")
#: On an observation channel (``Entry.target`` an index into the observation).
#: A channel takes at most one of the first two, its dynamics.
SENSOR_OPS = ("delay", "response", "bias", "drift", "noise")
#: On a params field (``Entry.target`` the field's name).
FIELD_OPS = ("scale", "shift", "range")
#: Ops whose realised value takes either sign by default.
SIGNED_OPS = ("bias", "drift", "scale", "shift")
SPLITS = ("dev", "test")
#: How well a source supports an entry's magnitude (``Entry.basis``).
BASES = ("sourced", "weak", "extrapolated", "ours")
#: What an entry's error acts on (``Entry.acts_on``).
CLASSES = ("instrument", "actuator", "dynamics")


@dataclasses.dataclass(frozen=True)
class Entry:
    """One perturbation of a task's catalogue.

    ``op`` says what it does and ``target`` where, with ``magnitude`` in these
    units (time in ``delta_t``'s units, the task's own: minutes on cstr):

    - ``dead_band``: on action ``target``, a pure dead band of this width, as
      a fraction of the action's span (He et al., Ind. Eng. Chem. Res. 2007,
      with no stiction): the output holds until the command is more than half
      the width away, then follows it at half the width behind. A command at
      the end of the range reaches it, as in ``base.actuate``.
    - ``split_dead_band``: on action ``target``, a channel driving two
      valves, one below zero and one above (the reactor's makeup water and
      boric acid): each has a pure dead band of this width as a fraction of
      its own stroke, closes fully on a command of zero or of the other sign,
      and opens fully on a command at its end of the range. The output is the
      upper valve's opening less the lower's. The channel's range must
      straddle zero.
    - ``lag``: on action ``target``, a first-order lag of this time constant.
    - ``rate``: on action ``target``, the full-stroke time: the output moves
      at most the span times ``dt / rate`` a step.
    - ``delay``: observation ``target`` reports its value this long ago,
      rounded to whole control steps: a transport or sampling dead time.
    - ``response``: observation ``target`` reports through a first-order lag
      of this time constant, starting at the reset's reading: a sensor's
      response time, which can be shorter than a step.

    Every actuator acts on the command clipped to the action's box, so a
    command past the box drives it only as far as the box's end.
    - ``bias``: observation ``target`` reads this much high, in its units.
    - ``drift``: observation ``target`` reads off by this much per unit of
      time since the episode began.
    - ``noise``: observation ``target`` gets white noise of this standard
      deviation, in its units, fresh each step.
    - ``scale``: params field ``target`` becomes ``field * (1 + v)``.
    - ``shift``: params field ``target`` becomes ``field + v``, in its units.
    - ``range``: params field ``target`` moves the share ``magnitude[level]``
      of the way from its design value to a point drawn in ``bounds``, the
      sourced range in its units: ``(0, 1/3, 2/3, 1)`` scales each side of the
      range toward the design value, and level 3 is the range itself.

    ``magnitude`` gives the bound at levels 0 to 3; level 0 is 0, the design
    model. A plant draws a uniform ``u`` on ``[0, 1]`` from its split's seed,
    its index and the entry's ``draw`` (its name by default), the same at
    every level. Then ``v = magnitude[level] * z`` with ``z = 2 u - 1`` when
    ``signed`` and ``z = u`` otherwise; a ``range`` reaches ``a + u (b - a)``
    for ``bounds = (a, b)``. ``signed`` defaults to true for ``bias``,
    ``drift``, ``scale`` and ``shift``, and must be false for the others.
    Entries naming one ``draw`` share ``u``: coupled fields move together,
    each from its first bound toward its second, so write a pair's bounds in
    the order they go together (the most negative coefficient first with the
    largest worth first).

    ``kind`` is ``generic`` (an instrument or actuator error), ``spread`` (a
    parameter's spread over the family, from ``ours.json`` or a cited range)
    or ``deviation`` (what the design model omits, as a field of the task's
    ``hidden_env()``). ``source`` cites the magnitude, or states the rationale
    it was set on. ``splits`` names the splits
    whose plants carry it: an entry only ``test`` carries is a class ``dev``
    lacks.

    ``basis`` grades the magnitude's support: ``sourced`` (a published
    figure for this case), ``weak`` (a published figure for a nearby case:
    another unit, another aircraft), ``extrapolated`` (a published figure
    carried past its case) or ``ours`` (a judgment, no figure found).
    ``acts_on`` says what the error is: ``instrument`` (what a reading
    reports), ``actuator`` (what a valve, pump or demand applies) or
    ``dynamics`` (the plant itself). It defaults to the op's: a sensor op's
    is ``instrument``, an actuator op's ``actuator``, a field op's
    ``dynamics``; a field that only a reading sees (the reactor's
    boronmeter scatter) says ``instrument``. Neither shapes a plant, so
    neither enters a fingerprint.
    """

    name: str
    kind: str
    op: str
    target: int | str
    magnitude: tuple[float, float, float, float]
    source: str
    splits: tuple[str, ...] = SPLITS
    signed: bool | None = None
    bounds: tuple[float, float] | None = None
    draw: str | None = None
    basis: str = "sourced"
    acts_on: str | None = None

    def __post_init__(self):
        on_field = self.op in FIELD_OPS
        if self.basis not in BASES:
            raise ValueError(f"{self.name}: basis {self.basis!r} not in {BASES}")
        if self.acts_on is None:
            acts = "instrument" if self.op in SENSOR_OPS else "actuator"
            object.__setattr__(self, "acts_on", "dynamics" if on_field else acts)
        if self.acts_on not in CLASSES:
            raise ValueError(f"{self.name}: acts_on {self.acts_on!r} not in {CLASSES}")
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind {self.kind!r} not in {KINDS}")
        if self.op not in ACTUATOR_OPS + SENSOR_OPS + FIELD_OPS:
            raise ValueError(f"{self.name}: unknown op {self.op!r}")
        if isinstance(self.target, str) != on_field:
            raise TypeError(
                f"{self.name}: {self.op} targets a field name if and only if it is "
                "scale, shift or range"
            )
        if (self.op == "range") != (self.bounds is not None and len(self.bounds) == 2):
            raise ValueError(f"{self.name}: a range and only a range has two bounds")
        m = tuple(float(x) for x in self.magnitude)
        if len(m) != 4 or m[0] != 0 or any(b < a for a, b in zip(m, m[1:])):
            raise ValueError(
                f"{self.name}: magnitude is 4 levels from 0, nondecreasing"
            )
        if not self.splits or set(self.splits) - set(SPLITS):
            raise ValueError(f"{self.name}: splits {self.splits!r} not within {SPLITS}")
        if self.signed and self.op not in SIGNED_OPS:
            raise ValueError(f"{self.name}: a {self.op} cannot be signed")
        object.__setattr__(self, "magnitude", m)
        if self.signed is None:
            object.__setattr__(self, "signed", self.op in SIGNED_OPS)

    @property
    def salt(self) -> int:
        """A stable integer for this entry's name, for its noise."""
        return zlib.crc32(self.name.encode()) & 0x7FFFFFFF

    def value(self, level: int, u: float):
        """The realised value at ``level`` for the uniform ``u``: ``v``, or
        for a ``range`` the point in ``bounds`` (``Entry``)."""
        if self.op == "range":
            a, b = self.bounds
            return a + u * (b - a)
        return self.magnitude[level] * (2 * u - 1 if self.signed else u)


def noise_draw(key, salt: int, time):
    """The standard normal a ``noise`` entry with ``salt`` scales at step
    ``time``, from the plant's own ``key``. A plant draws it in ``step_env``,
    never in its reset, which so makes exactly the design model's draws."""
    key = jax.random.fold_in(jax.random.fold_in(key, salt), time)
    return jax.random.normal(key, (), jnp.float32)


def actuator(op: str, v, command, held, span, dt):
    """What actuator ``op`` at value ``v`` outputs for ``command``, given its
    output last step ``held``; the output is also what it holds next. ``span``
    is the action's range on this channel and ``dt`` the control step. At
    ``v = 0`` the output is ``command``. The bare operator: a plant applies it
    through :func:`actuate`, on the clipped command."""
    on = v > 0
    safe = jnp.where(on, v, 1.0)
    gap = command - held
    if op == "dead_band":
        half = 0.5 * v * span
        out = jnp.where(jnp.abs(gap) > half, command - jnp.sign(gap) * half, held)
    elif op == "lag":
        out = held + (1.0 - jnp.exp(-dt / safe)) * gap
    elif op == "rate":
        most = span * dt / safe
        out = held + jnp.clip(gap, -most, most)
    else:
        raise ValueError(f"{op} is not an actuator op")
    return jnp.where(on, out, command)


def actuate(op: str, v, command, memory, low, high, dt):
    """Actuator ``op`` at value ``v`` as a plant applies it: ``(output,
    memory)``. The command is clipped to ``[low, high]`` first (a dead band's
    command at a range end reaches it), and ``memory`` is what the op holds:
    its last output, or for ``split_dead_band`` the two valves' openings
    ``[lower, upper]``, each in ``[0, stroke]``. At ``v = 0`` the output is
    the command as it is, bit for bit."""
    on = v > 0
    clipped = jnp.clip(command, low, high)
    if op == "split_dead_band":
        strokes = jnp.stack([-jnp.asarray(low), jnp.asarray(high)])
        want = jnp.stack([jnp.maximum(-clipped, 0.0), jnp.maximum(clipped, 0.0)])
        half = 0.5 * v * strokes
        gap = want - memory
        moved = jnp.where(jnp.abs(gap) > half, want - jnp.sign(gap) * half, memory)
        held = jnp.where((want <= 0.0) | (want >= strokes), want, moved)
        held = jnp.where(on, held, want)
        return jnp.where(on, held[1] - held[0], command), held
    if op not in ACTUATOR_OPS:
        raise ValueError(f"{op} is not an actuator op")
    out = actuator(op, v, clipped, memory, high - low, dt)
    if op == "dead_band":
        out = jnp.where((clipped <= low) | (clipped >= high), clipped, out)
    out = jnp.where(on, out, command)
    return out, out


def response_step(v, held, reading, dt):
    """A ``response`` entry's lagged reading after this step's true
    ``reading``, from ``held``, the one it reported last step: it closes
    ``1 - exp(-dt / v)`` of the gap. At ``v = 0`` it is ``reading``."""
    on = v > 0
    closes = 1.0 - jnp.exp(-dt / jnp.where(on, v, 1.0))
    reading = jnp.asarray(reading)
    return jnp.where(on, held + closes * (reading - held), reading)


def push(line, reading):
    """The delay line ``line`` (newest first) after this step's ``reading``."""
    new = jnp.reshape(reading, (1,)).astype(line.dtype)
    return jnp.concatenate([new, line[:-1]])


def sensor(op: str, v, reading, *, line=None, time=0, dt=1.0, eps=0.0):
    """What sensor ``op`` at value ``v`` reports for the true ``reading`` at
    step ``time`` (``Entry``). ``delay`` reads its ``line`` (``push``), whose
    first element is ``reading``; ``response`` reports ``line``, its lagged
    reading (``response_step``); ``noise`` scales ``eps``, this step's
    ``draw``. At ``v = 0`` the report is ``reading``."""
    reading = jnp.asarray(reading)
    if op == "delay":
        k = jnp.minimum(jnp.round(v / dt).astype(jnp.int32), line.shape[0] - 1)
        return jnp.where(k > 0, line[k], reading)
    if op == "response":  # ``line`` holds the lagged reading (response_step)
        return jnp.where(v > 0, jnp.asarray(line, reading.dtype), reading)
    if op == "bias":
        out = reading + v
    elif op == "drift":
        out = reading + v * jnp.asarray(time, reading.dtype) * dt
    elif op == "noise":
        out = reading + v * jnp.asarray(eps, reading.dtype)
    else:
        raise ValueError(f"{op} is not a sensor op")
    return jnp.where(v != 0, out, reading)
