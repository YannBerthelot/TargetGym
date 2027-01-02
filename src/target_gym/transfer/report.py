"""Transfer records as data: ``data/transfer/<task>.json``, what each was
recorded on, and its results as the docs print them.

A record stores ``transfer_parts``, one fingerprint per thing its plants and
lines are built from: the catalogue's entries (``catalogue``, every field but
the source text), the hidden environment's source (``hidden``, the modules of
``transfer/hidden`` the catalogue imports, comments and docstrings aside), the
generic operators and the plant wrapper every task shares (``operators``,
``transfer/perturbations.py`` and ``transfer/plants.py``, by the same rule),
the frozen reference (``reference``, ``data/reference/<task>.json``
without its commit and date) and the task's environment version (``env``,
``EnvSpec.version``, which a behaviour change bumps: a task with no v1 freeze
has no manifest to say its environment moved). A frozen task's record also stores its v1 manifest's
parts (``v1_parts``). :func:`stale` names the parts the tree no longer
matches: such a record describes other plants or another reference.

Not hashed into any fingerprint.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import json
import pathlib
from collections.abc import Callable

#: ``src``: module ``target_gym.x`` is the file ``SRC / "target_gym/x.py"``.
SRC = pathlib.Path(__file__).resolve().parents[2]
DATA = SRC / "target_gym" / "data"
#: A frozen reference's fields that say where and when it was written.
_PROVENANCE = ("commit", "dirty", "generated")
#: The packages whose modules a catalogue's hidden environment is built from.
_FOLLOW = ("target_gym.transfer.catalogues", "target_gym.transfer.hidden")


def tasks() -> list[str]:
    """Every task with a transfer record."""
    return sorted(p.stem for p in (DATA / "transfer").glob("*.json"))


def load(task: str) -> dict | None:
    """``task``'s transfer record, None if it has none."""
    path = DATA / "transfer" / f"{task}.json"
    return json.loads(path.read_text()) if path.is_file() else None


#: The most blocks a record keeps per scenario value: past it, MC's episodes
#: are kept as the means of equal runs of consecutive episodes.
RECORD_BLOCKS = 16


def _kept(blocks) -> list[float]:
    """``blocks`` in the most groups that divide them, at most
    ``RECORD_BLOCKS``, group ``j`` the mean of blocks ``i = j mod n`` (the
    stride ``certified`` aligns MC and seed-set values by, so a fresh run
    pairs with the record's groups), each mean to ten significant digits."""
    b = [float(x) for x in blocks]
    n = max(d for d in range(1, min(len(b), RECORD_BLOCKS) + 1) if len(b) % d == 0)
    return [float(f"{sum(b[j::n]) / len(b[j::n]):.10g}") for j in range(n)]


def row(v, blocks: bool = False) -> dict:
    """A ``certified.Value`` as a record stores it, each scenario's beside
    it with the weights the suite gave them; with ``blocks`` each
    scenario's blocks too (:func:`_kept`), so a value read back pairs with a
    fresh run on the same seed, scenario by scenario."""
    out = {"mean": v.mean, "se": v.se, "trip_rate": v.trip_rate}
    out["episodes"], out["method"] = v.episodes, v.method
    if v.sample_se is not None:  # seed_set: se 0 on its seeds, this as an estimate
        out["sample_se"] = v.sample_se
    if v.df is not None:
        out["df"] = int(v.df)
    if v.scenarios:
        out["scenarios"] = {s: row(x, blocks) for s, x in v.scenarios.items()}
        if v.weights:  # so a suite read back pairs scenario by scenario
            out["weights"] = {s: float(w) for s, w in v.weights.items()}
    elif blocks and v.blocks is not None:
        out["blocks"] = _kept(v.blocks)
    return out


def value(r: dict, method: str | None = None):
    """A record's row (:func:`row`) as a ``certified.Value``; ``method`` where
    a row written before rows kept their method has none."""
    from target_gym import certified

    scenarios = r.get("scenarios")
    return certified.Value(
        r["mean"], r["se"], r["episodes"], r.get("method", method),
        scenarios=None if scenarios is None
        else {s: value(x, method) for s, x in scenarios.items()},
        trip_rate=r.get("trip_rate"), sample_se=r.get("sample_se"), df=r.get("df"),
        blocks=None if "blocks" not in r else tuple(r["blocks"]),
        weights=r.get("weights"),
    )  # fmt: skip


def _digest(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def entry_fields(entries) -> list[dict]:
    """Each entry's fields as data, in catalogue order."""
    return [
        {f.name: getattr(e, f.name) for f in dataclasses.fields(e)} for e in entries
    ]


def catalogue_digest(fields: list[dict]) -> str:
    """The fingerprint of a catalogue's entries (:func:`entry_fields`): every
    field that shapes a plant, so a source text edited alone moves nothing."""
    keys = ("name", "kind", "op", "target", "magnitude", "splits")
    keys += ("signed", "bounds", "draw")

    def plain(v):
        return [plain(x) for x in v] if isinstance(v, (tuple, list)) else v

    return _digest([{k: plain(f.get(k)) for k in keys} for f in fields])


def _file(module: str) -> str:
    return module.replace(".", "/")


def _imports(source: str, module: str, package: bool, follow=_FOLLOW) -> set[str]:
    """The modules under ``_FOLLOW`` that ``module``'s ``source`` imports,
    anywhere in it (a catalogue imports its hidden class inside a function)."""
    parent = module if package else module.rpartition(".")[0]
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = parent.rsplit(".", node.level - 1)[0]
                base = f"{anchor}.{base}" if base else anchor
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        out |= {n for n in names if n.startswith(follow)}
    return out


def hidden_sources(task: str, read: Callable[[str], str | None]) -> dict[str, str]:
    """``{path: source}`` of each ``transfer/hidden`` module ``task``'s
    catalogue imports, directly or through the modules it imports; ``read``
    returns a file's text under ``src`` (None if absent)."""
    return module_sources([f"target_gym.transfer.catalogues.{task}"], _FOLLOW,
                          ("target_gym.transfer.hidden",), read)  # fmt: skip


def module_sources(roots, follow, keep, read) -> dict[str, str]:
    """``{path: source}`` of the modules under ``keep`` that ``roots`` are or
    import, directly or through modules under ``follow``; ``read`` returns a
    file's text under ``src`` (None if absent)."""
    seen, todo, out = set(), list(roots), {}
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        for path, package in ((f"{_file(module)}.py", False),
                              (f"{_file(module)}/__init__.py", True)):  # fmt: skip
            text = read(path)
            if text is not None:
                break
        else:
            continue  # a name imported from a module, not a module
        if module.startswith(tuple(keep)):
            out[path] = text
        todo += sorted(_imports(text, module, package, tuple(follow)) - seen)
    return out


# --- the lines a claim is about -------------------------------------------------

#: The shared expert and planner code.
_EXPERTS = "target_gym.experts"
#: The scripts file that builds the observation-only MPC line.
_MPC_SCRIPT = "scripts/record_v1.py"
#: The functions of ``_MPC_SCRIPT`` the MPC line runs: the rest of the file
#: records the v1 lines, which no transfer record runs (owner, 2026-12-28,
#: "Narrow it"). A helper or constant these functions come to read is listed
#: here too (tests/transfer/test_record_pages.py guards it).
MPC_FUNCTIONS = ("mpc", "_builder", "scenario_params")


@functools.lru_cache
def _package(task: str) -> str:
    """The package of ``task``'s environment, ``target_gym.<...>``."""
    from target_gym import registry

    return type(registry.get(task).make_env()).__module__.rsplit(".", 1)[0]


def _read_script(path: str) -> str | None:
    file = SRC.parent / path
    return file.read_text() if file.is_file() else None


def expert_digest(task: str, read: Callable[[str], str | None]) -> str:
    """The fingerprint of ``task``'s expert: its package's ``experts`` module
    and the ``target_gym.experts`` modules it reaches, with the task's stored
    gains at each noise level; the plant's physics aside (re-audit round 4,
    item 2)."""
    from target_gym import provenance

    own = f"{_package(task)}.experts"
    code = module_sources(
        [own, f"{_EXPERTS}.pid"], (_EXPERTS, own), (_EXPERTS, own), read
    )
    gains = {}
    for level in provenance.GAIN_LEVELS:
        path = provenance.gains_path(level).relative_to(SRC).as_posix()
        text = read(path)
        gains[str(level)] = None if text is None else json.loads(text).get(task)
    return _digest({"code": hidden_digest(code), "gains": gains})


def mpc_digest(task: str, read, read_script) -> str:
    """The fingerprint of ``task``'s observation-only MPC line: the planner
    (``target_gym.experts``), the task's builder (``target_gym.observing`` or
    its package's ``oracle``) and the functions of the script that builds the
    line, :data:`MPC_FUNCTIONS`."""
    pkg = _package(task)
    follow = (_EXPERTS, "target_gym.observing", f"{pkg}.oracle")
    roots = [f"{_EXPERTS}.mpc", f"target_gym.observing.{task}", f"{pkg}.oracle"]
    code = module_sources(roots, follow, follow, read)
    script = read_script(_MPC_SCRIPT)
    if script is not None:
        code = {**code, **script_functions(script, MPC_FUNCTIONS, _MPC_SCRIPT)}
    return hidden_digest(code)


def script_functions(text: str, names, path: str) -> dict[str, str]:
    """``{"<path>::<name>": source}`` of each top-level function ``names``
    lists in the script ``text`` at ``path``; a name the script lacks is
    stored as an empty source, so removing a function moves the digest."""
    import ast

    tree = ast.parse(text)
    found = {
        node.name: ast.get_source_segment(text, node) or ""
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return {f"{path}::{name}": found.get(name, "") for name in names}


def hidden_digest(sources: dict[str, str]) -> str:
    """The fingerprint of :func:`hidden_sources`: each module's structure,
    comments, docstrings and formatting aside (``provenance``'s rule)."""
    from target_gym.provenance import _stable_ast_digest

    return _digest({p: _stable_ast_digest(s) for p, s in sorted(sources.items())})


#: The modules every plant is built from, whatever its task.
OPERATORS = ("target_gym/transfer/perturbations.py", "target_gym/transfer/plants.py")


def operators_digest(sources: dict[str, str]) -> str:
    """The fingerprint of the shared operators' ``{path: source}``: each
    module's structure, comments, docstrings and formatting aside."""
    return hidden_digest(sources)


def reference_digest(text: str | None) -> str | None:
    """The fingerprint of a frozen reference's file, None without one."""
    if text is None:
        return None
    frozen = json.loads(text)
    return _digest({k: v for k, v in frozen.items() if k not in _PROVENANCE})


def _read(path: str) -> str | None:
    file = SRC / path
    return file.read_text() if file.is_file() else None


def parts(task: str) -> dict:
    """``task``'s transfer parts as the tree has them now. A catalogue
    installed with ``transfer.register`` has no module: its hidden part is
    ``"registered"``, which no record matches."""
    from target_gym.transfer import catalogue, plants

    hidden = (
        "registered"
        if task in plants._REGISTERED
        else hidden_digest(hidden_sources(task, _read))
    )
    from target_gym import registry

    return {
        "catalogue": catalogue_digest(entry_fields(catalogue(task))),
        "hidden": hidden,
        "operators": operators_digest({path: _read(path) for path in OPERATORS}),
        "reference": reference_digest(_read(f"target_gym/data/reference/{task}.json")),
        "env": f"{task}-v{registry.get(task).version}",
        "test_seed": plants.TEST_SEED,
        "expert": expert_digest(task, _read),
        "mpc": mpc_digest(task, _read, _read_script),
    }


#: A part's value in a record stored before the part existed: every record
#: before ``test_seed`` ran on the one test seed the split had (afb88e3d).
_UNSTORED = {"test_seed": 1485577074}


def _manifest_parts(task: str) -> dict | None:
    path = DATA / "v1" / f"{task}.json"
    return json.loads(path.read_text())["parts"] if path.is_file() else None


def states(task: str, record: dict | None = None, *, manifest: bool = True) -> dict:
    """``{part: state}`` (``stamps``) for each part of ``task``'s record
    (``load``'s, or ``record``): each of ``transfer_parts`` (the one part
    ``"transfer_parts"``, stale, when the record has none), and ``"v1_parts"``,
    the task's v1 manifest against the parts the record was run on, part by
    part (stale when a part is missing on either side). A study
    (``manifest=False``) stores no v1 parts and is checked on its transfer parts
    alone. A listed move is pinned to the commit the record ran at."""
    from target_gym import stamps

    record = load(task) if record is None else record
    if record is None:
        raise KeyError(f"{task} has no transfer record")
    ran_at = record.get("commit")
    stored = record.get("transfer_parts")
    if stored is None:
        out = {"transfer_parts": stamps.STALE}
    else:
        out = {
            k: stamps.state(
                task, f"transfer.{k}", stored.get(k, _UNSTORED.get(k)), v, ran_at=ran_at
            )
            for k, v in parts(task).items()
        }
    v1 = _manifest_parts(task) if manifest else None
    if v1 is not None:
        got = record.get("v1_parts") or {}
        each = [
            stamps.state(task, f"v1.{k}", got.get(k), v1.get(k), ran_at=ran_at)
            if k in got and k in v1
            else stamps.STALE
            for k in set(got) | set(v1)
        ]
        order = (stamps.STALE, stamps.ON_PURPOSE, stamps.PROVEN, stamps.CURRENT)
        out["v1_parts"] = min(each, key=order.index) if each else stamps.STALE
    return out


def stale(task: str, record: dict | None = None, *, manifest: bool = True) -> list[str]:
    """The parts of ``task``'s record (:func:`states`) whose numbers no longer
    describe the tree: every part but a current one, or one whose move
    ``stamps`` proves (on the integration branch). A part changed on purpose is
    stale here too, and :func:`states` tells it apart."""
    from target_gym import stamps

    got = states(task, record, manifest=manifest)
    return sorted(k for k, v in got.items() if v not in (stamps.CURRENT, stamps.PROVEN))


# --- the catalogue as a page states it -----------------------------------------


def catalogue_facts(task: str) -> dict:
    """What ``task``'s catalogue carries: ``classes``, per split the classes
    of error its plants carry (instrument: a reading's error; actuator: a
    valve's or a demand's; dynamics: a parameter spread or a documented
    deviation, which changes the plant itself); ``basis``, the count of
    entries on each ``Entry.basis``; ``delays``, each ``delay`` entry's bound
    at levels 1 to 3 in whole control steps, the delay a plant runs."""
    from target_gym import registry
    from target_gym.transfer import catalogue
    from target_gym.transfer.perturbations import BASES, CLASSES, SPLITS

    entries = catalogue(task)
    classes = {
        split: [c for c in CLASSES if any(
            split in e.splits and e.acts_on == c for e in entries
        )]
        for split in SPLITS
    }  # fmt: skip
    basis = {b: n for b in BASES if (n := sum(e.basis == b for e in entries))}
    spec = registry.get(task)
    env, params = spec.make_env(), spec.make_test_params()
    dt = getattr(env, "control_period", 1) * params.delta_t
    delays = {
        e.name: [round(m / dt) for m in e.magnitude[1:]]
        for e in entries
        if e.op == "delay"
    }
    return {"classes": classes, "basis": basis, "delays": delays}


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def facts_lines(task: str) -> list[str]:
    """The catalogue paragraph of ``task``'s page (:func:`catalogue_facts`)."""
    from target_gym.transfer import catalogue

    facts = catalogue_facts(task)
    dev, test = facts["classes"]["dev"], facts["classes"]["test"]
    added = [c for c in test if c not in dev]
    carried = f"Dev plants carry {_listed(dev)} errors"
    carried += (
        f"; test plants add {_listed(added)} errors, a class dev never shows."
        if added
        else "; test plants carry the same classes, with entries dev never shows."
    )
    if "dynamics" not in dev:
        carried += " Dev plants change no dynamics: only what the instruments "
        carried += "read or the actuators apply differs from the design model."
    entries = catalogue(task)
    graded = {
        b: [f"`{e.name}`" for e in entries if e.basis == b]
        for b in ("weak", "extrapolated", "ours")
    }
    named = "; ".join(
        f"{label} {_listed(graded[b])}"
        for b, label in (
            ("weak", "weak (a figure for a nearby case):"),
            ("extrapolated", "extrapolated (a figure carried past its case):"),
            ("ours", "ours (a judgment, no figure found):"),
        )
        if graded[b]
    )
    sourced = facts["basis"].get("sourced", 0)
    basis = (
        f"{sourced} of {len(entries)} entries rest on a published figure for this case"
    )
    basis += f"; {named}." if named else "."
    out = [carried, basis]
    if facts["delays"]:
        out.append(
            "Delays run in whole control steps, rounded; their bounds at levels "
            "1, 2 and 3: "
            + "; ".join(
                f"`{name}` {', '.join(str(k) for k in ks)} steps"
                for name, ks in facts["delays"].items()
            )
            + "."
        )
    return out


# --- the record as a catalogue page prints it --------------------------------

#: The generated section of ``docs/transfer/<task>.md`` sits between these.
BEGIN = "<!-- transfer record: generated by `python scripts/record_transfer.py pages`"
END = "<!-- /transfer record -->"
#: The first of these headings a page has comes after the generated section.
_BEFORE = (
    "## The reference on these plants",
    "## The record",
    "## What the record shows",
    "## Caveats",
    "## Left out, and why",
)


def share(x: float) -> str:
    """A gap as a share of the design value, as the pages print it."""
    p = 100.0 * x
    digits = 2 if abs(p) < 10 else 1 if abs(p) < 100 else 0
    return f"{p:+,.{digits}f}".replace(",", " ") + " %"


def _rate(r: float) -> str:
    p = 100.0 * r
    if 0 < p < 0.01:
        return f"{p:.2g}"
    return f"{p:.{0 if p >= 10 else 1 if p >= 1 else 2}f}"


def _tripping(plants: list[dict]) -> str:
    rates = sorted(p["value"]["trip_rate"] for p in plants if p["value"]["trip_rate"])
    if not rates:
        return "none"
    span = (
        _rate(rates[0])
        if rates[0] == rates[-1]
        else f"{_rate(rates[0])} to {_rate(rates[-1])}"
    )
    return f"{len(rates)} of {len(plants)}, in {span} % of episodes"


def worst_trips(line: dict) -> dict:
    """A recorded line's worst trip rate by plant and scenario
    (``stats.worst_trips``), the plant by its index."""
    from target_gym.transfer import stats

    rows = [p["value"].get("scenarios") or {None: p["value"]} for p in line["plants"]]
    rates = [{s: x.get("trip_rate") for s, x in r.items()} for r in rows]
    worst = stats.worst_trips(rates)
    if worst["plant"] is not None:
        worst["plant"] = line["plants"][worst["plant"]]["index"]
    return worst


def _worst_trips(t: dict) -> str:
    if not t["worst"]:
        return "none"
    return f"{_rate(t['worst'])} % on plant {t['plant']} in `{t['scenario']}`"


def _interval(e: dict) -> str:
    return f"[{share(e['low'])}, {share(e['high'])}]"


def _savings(record: dict) -> list[str]:
    """The table of each line's saving over the reference, per split and
    level, from a record merged with them (transfer v2); none before."""
    from target_gym.transfer import stats

    rows, last = [], None
    for split in ("dev", "test"):
        for level in sorted(record["splits"].get(split, {}), key=int):
            for name, line in sorted(record["splits"][split][level].items()):
                if not isinstance(line.get("saving"), dict):
                    continue
                last = line
                f, m = line["saving"], line["saving_median"]
                w, c = line["saving_worst"], line["saving_conditional"]
                rows.append(
                    f"| {split} | {level} | `{name}` | {share(f['mean'])} "
                    f"{_interval(f)} | {_interval(c)} | {share(m['median'])} "
                    f"{_interval(m)} | {share(w['saving'])} on plant {w['plant']} "
                    f"| {_shared(line)} |"
                )
    if not rows:
        return []
    m, w = last["saving_median"], last["saving_worst"]
    return [
        "",
        "### The lines against the reference",
        "",
        "A line's saving on a plant is one less its cost over the reference's "
        "on that plant, on the same random numbers. The mean over the plants "
        "has a 95 % Student t interval over the plants, for the family the "
        "plants are drawn from; the conditional interval carries the Monte "
        "Carlo error alone, for these plants. The median plant's interval runs "
        "between order statistics and covers the family's median with "
        f"probability {100 * m['coverage']:.0f} %. The worst plant's saving lies "
        f"at or below the family's {100 * w['quantile']:.0f} % quantile with "
        f"probability {100 * w['confidence']:.0f} %.",
        "",
        "The t interval takes the plants' savings as roughly normal over the "
        "family, and the median and worst-plant statements take the plants' "
        "estimates as independent. The last column is the noise the plants "
        "share through their common seeds against the spread between the "
        f"plants (c / s2): above {stats.SHARED_FLAG} (marked *) the two "
        "statements are approximate, and a value marked <= is a bound from "
        "records without aligned blocks. A row marked saturated has three or "
        "more plants on one saving, where the t interval is not reliable and "
        "the median plant's interval is the figure to read.",
        "",
        "| Split | Level | Line | Mean saving | Conditional on these plants "
        "| Median plant | Worst plant | Shared noise (c / s2) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows,
    ]


def _shared(line: dict) -> str:
    """A line's shared-noise fraction, its flags and saturation, for a page."""
    sh = line.get("shared") or {}
    f = sh.get("fraction")
    text = "n/a" if f is None else f"{'<= ' if sh.get('bound') else ''}{f:.2f}"
    text += " *" if sh.get("flag") else ""
    return text + ("; saturated" if line.get("saturated") else "")


def _methods(record: dict) -> str:
    methods = record.get("methods")
    if not methods:
        if record["method"] == "auto":
            return "`auto` (`certified.AUTO`'s pick for each scenario)"
        return f"`{record['method']}`"
    groups: dict[str, list[str]] = {}
    for s, m in methods.items():
        groups.setdefault(m, []).append(s)
    if len(groups) == 1:
        return f"`{next(iter(groups))}`"
    return "; ".join(f"`{m}` on {', '.join(ss)}" for m, ss in groups.items())


def _no_nothing(task: str, named: list[str]) -> list[str]:
    """Why a record has no ``nothing`` line, when its env has no initial
    action for the line to hold."""
    from target_gym import registry

    if "nothing" in named or hasattr(registry.get(task).make_env(), "initial_action"):
        return []
    return ["", f"The record has no `nothing` line: {task}'s environment defines "
            "no initial action for the line to hold."]  # fmt: skip


def section(task: str, record: dict | None = None) -> str:
    """The generated section of ``task``'s catalogue page: how its record
    was run, the reference's gap per split and level at the median and the
    worst of the eight plants, its trips, the gates and the lines recorded."""
    record = load(task) if record is None else record
    design = record["design"]["reference"]
    base = design["mean"]
    episodes = sorted({v["episodes"] for v in design["scenarios"].values()})
    count = str(episodes[0])
    if len(episodes) > 1:
        count = f"{episodes[0]} to {episodes[-1]}"
    exact = record["method"] == "seed_set"
    spread = design.get("sample_se") if exact else design["se"]
    how = {
        "seed_set": "on the task's seed set, exact for those episodes: a value's "
        "standard error is 0, and the ± below is the spread over the seeds",
        "mc": "plain Monte Carlo",
        "auto": f"{record['replicates']} replicates where the pick is RQMC",
    }.get(record["method"], f"{record['replicates']} replicates under RQMC")
    stale_parts = stale(task, record)
    listed = [p for p, v in states(task, record).items() if v == "changed on purpose"]
    out = [
        f"{BEGIN} from data/transfer/{task}.json; edit the record, not this "
        "section -->",
        "## Record figures",
        "",
        f"`data/transfer/{task}.json` (commit `{record['commit'][:8]}`) holds the "
        "reference's certified value on the design model and on every plant, "
        f"eight per split and level: method {_methods(record)}, {count} "
        f"episodes a scenario, {how}. On the design model the reference costs "
        f"{base:.4g} ± {spread:.2g} a step. A gap is a plant's cost less the "
        "design model's on the same random numbers, as a share of that design "
        "value; the worst plant is the worst of the eight.",
        "",
        "### The catalogue",
        "",
        " ".join(facts_lines(task)),
        "",
        "### The reference on the plants",
        "",
        "| Split | Level | Median gap | Worst plant's gap | Worst trip rate "
        "| Plants that trip |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for split in ("dev", "test"):
        for level in sorted(record["splits"].get(split, {}), key=int):
            ref = record["splits"][split][level]["reference"]
            out.append(
                f"| {split} | {level} | {share(ref['gap_median'] / base)} "
                f"| {share(ref['gap_worst'] / base)} "
                f"| {_worst_trips(worst_trips(ref))} | {_tripping(ref['plants'])} |"
            )
    out += [
        "",
        "Test-split figures are exploratory until the confirmation on a fresh "
        "test seed ([the track page](../transfer-track.md#the-test-results-are-"
        "exploratory-for-now)).",
    ]
    gates = record.get("gates")
    if gates:
        beaten = ", ".join(f"`{n}`" for n in gates["nulls_beating_reference_at_median"])
        verdict = "passes" if gates["trips_pass"] else "fails"
        if "reference_trips" in gates:  # transfer v2: the worst scenario
            t = gates["reference_trips"]
            trips = (
                "trips on no episode"
                if not t["worst"]
                else f"trips on {_rate(t['worst'])} % of `{t['scenario']}`'s "
                f"episodes on plant {t['plant']}"
            )
            trips += ", its worst plant in its worst scenario"
        else:
            trips = (
                f"trips on {_rate(gates['reference_trip_rate_worst_plant'])} % of "
                "episodes on its worst plant"
            )
        out += [
            "",
            "The gates, on the level 1 dev plants, reported and never tuned: the "
            f"reference {trips}, against 1 in 30 allowed ({verdict}); null "
            f"policies that beat it at the median plant: {beaten or 'none'} "
            f"({'passes' if gates['nulls_pass'] else 'fails'}).",
        ]
    out += _savings(record)
    named = sorted(record["splits"]["dev"]["1"])
    elsewhere = {
        n
        for split, levels in record["splits"].items()
        for level, lines in levels.items()
        if (split, level) != ("dev", "1")
        for n in lines
    }
    only = [n for n in named if n not in elsewhere]
    out += _no_nothing(task, named)
    out += [
        "",
        "Lines in the record: "
        + ", ".join(f"`{n}`" for n in named)
        + "."
        + (
            " Run on the level 1 dev plants only: "
            + ", ".join(f"`{n}`" for n in only)
            + "."
            if only
            else ""
        ),
        "",
        (
            "The record is stale: "
            + ", ".join(f"`{p}`" for p in stale_parts)
            + " changed since it was run (`transfer.report.stale`), so these "
            "figures wait for a re-record."
            + (
                " "
                + ", ".join(f"`{p}`" for p in listed)
                + " changed on purpose, and the record is run again at the gate "
                "to main."
                if listed
                else ""
            )
        )
        if stale_parts
        else "The record matches the catalogue, hidden plants and reference the "
        "tree holds (`transfer.report.stale`).",
        END,
    ]
    return "\n".join(out)


def with_section(text: str, task: str) -> str:
    """Page ``text`` with ``task``'s generated section in place: between its
    markers, or before the first heading of ``_BEFORE`` it has, else at the
    end."""
    new = section(task)
    if BEGIN in text:
        head, rest = text.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        return head + new + tail
    at = [text.find(f"\n{h}\n") for h in _BEFORE if f"\n{h}\n" in text]
    if not at:
        return text.rstrip("\n") + "\n\n" + new + "\n"
    i = min(at) + 1
    return text[:i] + new + "\n\n" + text[i:]
