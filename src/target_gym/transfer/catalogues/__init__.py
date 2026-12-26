"""Hidden-plant catalogues, one module a task (``transfer.plants``).

Every magnitude is set from its source. A source that grades an error (an accuracy class, a fouling
range) gives the three levels; a source that gives one figure sets level 3,
with levels 1 and 2 at one and two thirds of it (``thirds``); a sourced range
is reached at level 3 (``RANGE``). A plant draws a value up to the level's
bound (``Entry``).
"""

#: IEC 60751:2008 platinum RTD tolerance classes, as quoted by Lapp's Pt100
#: FAQ: AA ±(0.1 + 0.0017|t|), A ±(0.15 + 0.002|t|), B ±(0.3 + 0.005|t|) C.
IEC_60751 = (
    "IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), "
    "±(0.3 + 0.005 t) C at t C (https://fi.lappgroup.com/products/temperature-"
    "measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)"
)

#: Control valve dead band as a fraction of span: at most 1.0 % installed
#: (EnTech's specification), "5% and higher" on new valves (Nelson and Davey),
#: 8 % found behind a positioner reporting 0.5 % (McMillan).
VALVE_DEAD_BAND = (
    "spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp "
    "& Paper Canada, 1 Dec 1999, 'Dynamic performance': https://www."
    "pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/); "
    "'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: "
    "https://www.controlglobal.com/control/distributed-control/article/11380510/"
    "is-your-control-valve-an-imposter)"
)
VALVE_LEVELS = (0.0, 0.01, 0.05, 0.08)


#: A ``range`` entry's levels: level 3 is the sourced range, levels 1 and 2
#: one and two thirds of the way to it from the design value.
RANGE = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def thirds(figure):
    """Levels 0 to 3 for a source's one figure: level 3 is the figure."""
    return (0.0, figure / 3.0, 2.0 * figure / 3.0, figure)


def iec_60751(celsius):
    """Levels 0 to 3 for an RTD at ``celsius``: classes AA, A and B."""
    t = abs(celsius)
    return (0.0, 0.1 + 0.0017 * t, 0.15 + 0.002 * t, 0.3 + 0.005 * t)


def _marked(field: str, entries, groups: dict) -> tuple:
    import dataclasses

    names = {e.name for e in entries}
    unknown = sorted({n for ns in groups.values() for n in ns} - names)
    if unknown:
        raise KeyError(f"{field}: no entries named {unknown}")
    mark = {n: g for g, ns in groups.items() for n in ns}
    return tuple(
        dataclasses.replace(e, **{field: mark[e.name]}) if e.name in mark else e
        for e in entries
    )


def graded(entries, **basis) -> tuple:
    """``entries`` with each name in ``basis[b]`` graded ``b`` (``Entry.basis``:
    ``weak``, ``extrapolated`` or ``ours``); every name must be an entry's."""
    return _marked("basis", entries, basis)


def acting_on(entries, **classes) -> tuple:
    """``entries`` with each name in ``classes[c]`` acting on ``c``
    (``Entry.acts_on``: ``instrument``, ``actuator`` or ``dynamics``), for
    a field entry that is an instrument's or an actuator's error."""
    return _marked("acts_on", entries, classes)
