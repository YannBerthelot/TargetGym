"""The zero-shot transfer track: a policy designed on the simulator, scored on
a split's hidden plants with certified values. Not hashed into any
fingerprint."""

from __future__ import annotations

import functools

import numpy as np

from target_gym import certified
from target_gym.transfer import report, stats
from target_gym.transfer.plants import apply, list_plants, make_plant

#: The share of plants the worst-case figure averages (CVaR 10 %): on a split's
#: eight plants, the worst plant.
WORST = 0.1
#: The confidence of the family quantile the worst plant's saving bounds.
WORST_CONFIDENCE = 0.9
#: What a transfer run uses when the task has no record to take them from.
DEFAULTS = dict(method="auto", episodes=256, replicates=8, seed=0)
#: The methods a policy run on the host takes (``certified._host_method``).
HOST_METHODS = ("mc", "seed_set", "auto")


def plant(plant_id) -> certified.Plant:
    """``plant_id`` as ``certified.value`` and ``certified.gap`` take it."""
    env, _ = make_plant(*plant_id)
    return certified.Plant(env, functools.partial(apply, plant_id))


def worst(values) -> float:
    """The mean of the worst ``WORST`` share of ``values`` (the highest), at
    least one of them: on eight plants, the worst plant."""
    x = np.sort(np.asarray(values, float))[::-1]
    return float(x[: max(1, int(np.ceil(WORST * x.size)))].mean())


def saving(policy: certified.Value, reference: certified.Value, level: float = 0.95):
    """``1 - V_policy / V_reference`` and its interval ``(saving, low, high)``
    by the delta method, the two errors taken as independent: right for values
    run on different points, Student's t on the smaller ``df`` when both carry
    one (else normal). On a seed set each error is the spread over the seeds
    (``sample_se``). Values run on the same points pair block for block
    instead (``stats.saving_of``), as ``evaluate`` does."""
    pe, re_ = stats._error(policy), stats._error(reference)
    s = stats.independent_saving(policy.mean, pe, reference.mean, re_)
    dfs = (policy.df, reference.df)
    s = s._replace(df=None if None in dfs else int(min(dfs)))
    return (s.saving, *s.interval(level))


def runs(
    task: str,
    policy,
    plants,
    scenarios=None,
    *,
    method: str = "auto",
    episodes: int = 256,
    replicates: int = 8,
    seed: int = 0,
    host_method: str | None = None,
    done=None,
) -> dict:
    """``policy`` on the design model and on each of ``plants``, scenario by
    scenario (all of ``task``'s by default), each plant paired with the design
    on the same points and seeds.

    Returns ``{"methods": {s: method}, "design": {s: Value}, "values": [{s:
    Value}], "gaps": [{s: Value}]}``, one dict per plant in ``values`` and
    ``gaps``, each method as it resolved. One design run serves every plant
    (``certified.sample`` and ``certified.paired``); a ``"+"`` method runs the
    design and every plant in one compiled ``certified.Evaluator``. A policy
    run on the host goes through ``certified.value`` and ``certified.gap``,
    on ``host_method`` in place of ``method`` when it is given. ``done``, if
    given, is called with each scenario's name once that scenario is run.
    """
    hidden = [plant(p) for p in plants]
    scenarios = list(certified.weights(task) if scenarios is None else scenarios)
    kw = dict(method=method, episodes=episodes, replicates=replicates, seed=seed)
    out = {"methods": {}, "design": {}, "values": [{} for _ in hidden]}
    out["gaps"] = [{} for _ in hidden]
    for s in scenarios:
        pol = policy[s] if isinstance(policy, dict) else policy
        resolved = certified._method(task, method, s)
        if certified._host(pol):
            hk = dict(kw, method=host_method or method)
            design, values, gaps = _host_scenario(task, pol, s, hidden, **hk)
        elif "+" in resolved:  # pairs or KL order: one compiled evaluator
            ev = certified.Evaluator(
                task, pol, None, scenarios=[s], method=resolved, plants=hidden,
                episodes=episodes, replicates=replicates,
            )(None, seed=seed)  # fmt: skip
            design = ev["scenarios"][s]
            values = [row["value"].scenarios[s] for row in ev["plants"]]
            gaps = [row["gap"].scenarios[s] for row in ev["plants"]]
        else:
            n = dict(episodes=episodes, replicates=replicates, seed=seed)
            design, values, gaps = _sampled_scenario(
                task, pol, s, hidden, resolved, **n
            )
        out["methods"][s], out["design"][s] = design.method, design
        for i in range(len(hidden)):
            out["values"][i][s], out["gaps"][i][s] = values[i], gaps[i]
        if done is not None:
            done(s)
    return out


def _sampled_scenario(task, policy, s, hidden, method, *, episodes, replicates, seed):
    """One scenario on ``method`` (mc, rqmc or seed_set): the design run once,
    each plant once, each paired with the design. Under RQMC every run lays
    its points on the draws the design and all the plants share
    (``certified.joint_draws``): a plant whose memory keeps the reset's
    reading makes a draw live that the design ignores, and the runs pair only
    on one draw log (re-audit item reaudit-s2r-1)."""
    n = episodes[s] if isinstance(episodes, dict) else episodes  # a count a scenario
    kw = dict(method=method, episodes=n, replicates=replicates, seed=seed)
    if method.startswith("rqmc"):
        kw["draws"] = certified.joint_draws(task, policy, s, hidden)
    d = certified.sample(task, policy, s, **kw)
    values, gaps = [], []
    for h in hidden:
        e = certified.sample(task, policy, s, plant=h, **kw)
        values.append(certified.estimate(e))
        gaps.append(certified.paired(e, d))
    return certified.estimate(d), values, gaps


def _host_scenario(task, policy, s, hidden, *, method, episodes, replicates, seed):
    """One scenario of a policy run on the host, as ``certified.value`` and
    ``certified.gap`` run it, with the design run once and each plant once
    on the same seeds (re-audit item reaudit-s2r-6)."""
    m = certified._host_method(task, method, s)
    seeds = certified._host_seeds(
        task, m, certified._count(episodes, s), replicates, seed, None
    )

    def est(c, t):
        return (
            certified._on_seeds(c, t)
            if m == "seed_set"
            else certified._estimate(c, t, "mc", 1)
        )

    d, dt = certified._host_runs(task, s, policy, None, seeds)
    values, gaps = [], []
    for h in hidden:
        c, t = certified._host_runs(task, s, policy, h, seeds)
        values.append(est(c, t))
        gaps.append(est(c - d, t))
    return est(d, dt), values, gaps


def _reference_runs(task, plant_ids, methods, settings) -> dict:
    """The reference's runs scenario by scenario, each on the method the
    policy's run of that scenario resolved to, so the two pair on the same
    points (re-audit round 2, item 5)."""
    from target_gym.api import make_reference

    kw = {k: v for k, v in settings.items() if k != "method"}
    pol, out = make_reference(task), None
    for s, m in methods.items():
        r = runs(task, pol, plant_ids, [s], method=m, **kw)
        if out is None:
            out = r
            continue
        for key in ("methods", "design"):
            out[key] |= r[key]
        for key in ("values", "gaps"):
            for i, x in enumerate(r[key]):
                out[key][i] |= x
    return out


def _combined(task: str, values: dict) -> certified.Value:
    """One scenario's value as it is, or the suite's over all of them."""
    return (
        next(iter(values.values()))
        if len(values) == 1
        else certified.suite(task, values)
    )


def _same_run(settings: dict, record: dict) -> bool:
    """Whether :func:`runs` on ``settings`` makes the run ``record`` holds:
    the same method, and under any but ``"seed_set"`` (the published seeds
    whatever the rest) the same episodes, replicates and seed."""
    keys = ("method",) if settings["method"] == "seed_set" else tuple(DEFAULTS)
    return all(settings[k] == record.get(k) for k in keys)


def _recorded(task, record, split, level, scenarios, settings) -> dict | None:
    """The reference's runs as :func:`runs` gives them on ``settings``, read
    from ``task``'s record; None when it has none for this split and level,
    was run on other settings, or is stale."""
    line = record and record["splits"].get(split, {}).get(str(level), {})
    line = line and line.get("reference")
    if not line or not _same_run(settings, record) or report.stale(task, record):
        return None
    names = list(certified.weights(task) if scenarios is None else scenarios)
    methods = record.get("methods", {})

    def per(row):
        return {s: report.value(row["scenarios"][s], methods.get(s, record["method"]))
                for s in names}  # fmt: skip

    by_index = {p["index"]: p for p in line["plants"]}
    plants = [by_index[i] for i in sorted(by_index)]
    # the design run of this split and level, else (older records) the one
    # design the record kept
    own = record.get("designs", {}).get(split, {}).get(str(level), {})
    design = per(own.get("reference", record["design"]["reference"]))
    return {
        "methods": {s: v.method for s, v in design.items()},
        "design": design,
        "values": [per(p["value"]) for p in plants],
        "gaps": [per(p["gap"]) for p in plants],
    }


def _trips(v: certified.Value, scenario: str | None) -> dict:
    """A value's trip rate by scenario: a suite's each, else ``scenario``'s."""
    return {s: x.trip_rate for s, x in (v.scenarios or {scenario: v}).items()}


def _reads_state(policy) -> bool:
    from target_gym.api import FullState

    own = policy.values() if isinstance(policy, dict) else [policy]
    return any(isinstance(p, FullState) for p in own)


def evaluate(
    task: str,
    policy,
    split: str = "dev",
    level: int = 1,
    *,
    scenario: str | None = None,
    method: str | None = None,
    episodes: int | None = None,
    replicates: int | None = None,
    seed: int | None = None,
    reference: str | None = "record",
    oracle: bool = False,
) -> dict:
    """``policy`` on each plant of ``task``'s ``split`` at ``level``, beside
    the reference controller on the same plants.

    ``policy`` is any policy ``certified.value`` takes (``policy(obs) ->
    action``, the experts' ``reset``/``step`` form, or a mapping by scenario).
    ``scenario`` scores one scenario; by default the suite, weighted by
    operating time. ``method``, ``episodes``, ``replicates`` and ``seed`` are
    ``certified.value``'s, by default the task's transfer record's (else
    ``DEFAULTS``), so the policy runs on the record's points and seeds. A
    policy run on the host takes ``"mc"`` or ``"seed_set"`` only: with no
    ``method`` named and a record on another method, the policy runs on
    ``"auto"`` (``mc`` unless the task's pick is ``seed_set``), and
    ``methods`` gives the method each scenario ran.

    ``reference="record"`` reads the reference's values from the task's record
    (``data/transfer/<task>.json``) when it holds this split and level, is not
    stale (``report.stale``) and was run on this call's method, episodes,
    replicates and seed (a call naming none of the four takes the record's),
    and runs the reference on this call's settings otherwise. ``"run"``
    always runs the reference on this call's settings; None leaves the
    reference out (no saving). The reference runs each scenario on the method
    the policy's run of that scenario resolved to, so the two pair: a policy
    run on the host takes MC, and the reference then runs on MC rather than
    being read from a record made under another method.

    A ``FullState`` policy reads the plant's true state, so it sees through
    every instrument error: it is refused unless ``oracle=True``, and
    ``reads_state`` in the report says so.

    Per plant (``plants``): the plant's id, the policy's certified value and
    its gap to the design model (``value``, ``gap``), the reference's
    (``reference``, ``reference_gap``) and the saving over it on that plant
    (``saving``, a ``stats.Saving``: ``1 - value / reference``, its error and
    degrees of freedom, paired block for block when both ran on the same
    points), each value with its ``trip_rate``. A gap mixes what the plant
    costs any controller with what the policy loses on it, so it reads as the
    plant's difficulty; the saving compares two controllers on the same plant.

    Over the plants, the saving (``stats.over_plants``): ``saving``, the
    headline, the mean of the plants' savings with a Student t interval over
    the plants (a ``stats.Estimate``: ``mean``, ``se``, ``df``, ``low``,
    ``high``), for the family the plants are drawn from at this level;
    ``saving_conditional``, the same mean with the Monte Carlo error alone,
    for these eight plants; ``saving_median``, the median plant's saving with
    its order-statistic interval (``stats.Median``); ``saving_worst``, the
    lowest plant's saving, the plant, and the family quantile it lies at or
    below with probability ``confidence`` (on eight plants at 0.9, the lower
    quartile). Beside them, ``shared`` (the noise the plants share against
    their spread, ``stats.shared``) and ``saturated`` (``stats.saturated``).
    All six are None without a reference, and when the reference
    costs exactly 0 on a plant, where no saving is defined: ``saving_note``
    then says so, and that plant's ``saving`` is None (else ``saving_note``
    is None).

    Also over the plants: the policy's value at the median plant and on the
    worst of the eight (``median``, ``worst``), the gap's (``gap_median``,
    ``gap_worst``), the mean trip rate (``trip_rate``) and the worst trip rate
    by plant and scenario (``trips``: ``worst``, ``plant``, ``scenario``);
    the policy's and the reference's values on the design model (``design``,
    ``reference_design``), the settings run (``methods`` by scenario,
    ``episodes``, ``replicates``, ``seed``) and where the reference came from
    (``reference_source``: ``"record"``, ``"run"`` or None).
    """

    reads_state = _reads_state(policy)
    if reads_state and not oracle:
        raise TypeError(
            "a FullState policy reads the plant's true state, past every "
            "instrument error a hidden plant carries: pass oracle=True to score "
            "it anyway (the report's reads_state is then True)"
        )
    if reference not in ("record", "run", None):
        raise ValueError(f"reference={reference!r}: 'record', 'run' or None")
    record = report.load(task)
    asked = dict(method=method, episodes=episodes, replicates=replicates, seed=seed)
    settings = {
        k: v if v is not None else (record or DEFAULTS).get(k, DEFAULTS[k])
        for k, v in asked.items()
    }
    # A host policy cannot run the record's RQMC or "+" method: unless the
    # caller named one, it runs on "auto" (certified._host_method).
    unnamed = method is None and settings["method"] not in HOST_METHODS
    host = "auto" if unnamed else None
    plant_ids = list_plants(task, split, level)
    scenarios = None if scenario is None else [scenario]
    mine = runs(task, policy, plant_ids, scenarios, **settings, host_method=host)
    ref, source = None, None
    # The reference runs on the method each scenario of the policy ran on, so
    # the two pair: a host policy runs MC where the record ran RQMC.
    own = {s: certified._method(task, settings["method"], s) for s in mine["methods"]}
    same = own == mine["methods"]
    if reference == "record" and same:
        ref = _recorded(task, record, split, level, scenarios, settings)
        source = None if ref is None else "record"
    if ref is None and reference is not None:
        ref, source = _reference_runs(task, plant_ids, mine["methods"], settings), "run"
    rows = []
    for i, plant_id in enumerate(plant_ids):
        row = dict(plant=plant_id, value=_combined(task, mine["values"][i]))
        row["gap"] = _combined(task, mine["gaps"][i])
        if ref is not None:
            row["reference"] = _combined(task, ref["values"][i])
            row["reference_gap"] = _combined(task, ref["gaps"][i])
            row["saving"] = None
            if row["reference"].mean != 0:  # else undefined (saving_note)
                row["saving"] = stats.saving_of(row["value"], row["reference"])
        rows.append(row)
    values = [row["value"].mean for row in rows]
    gaps = [row["gap"].mean for row in rows]
    trips = stats.worst_trips([_trips(row["value"], scenario) for row in rows])
    if trips["plant"] is not None:
        trips["plant"] = plant_ids[trips["plant"]]
    figures = dict.fromkeys(
        ("saving", "saving_conditional", "saving_median", "saving_worst", "shared",
         "saturated")
    )  # fmt: skip
    zero = [row for row in rows if "saving" in row and row["saving"] is None]
    figures["saving_note"] = None
    if zero:
        figures["saving_note"] = (
            f"the reference costs exactly 0 on {len(zero)} plant(s), so no saving "
            "over it is defined there or over the plants: compare the costs instead"
        )
    elif ref is not None:
        figures |= stats.over_plants([row["saving"] for row in rows], WORST_CONFIDENCE)
        worst_plant = figures["saving_worst"]
        worst_plant["plant"] = plant_ids[worst_plant["plant"]]
    return dict(
        task=task,
        split=split,
        level=level,
        plants=rows,
        median=float(np.median(values)),
        worst=worst(values),
        gap_median=float(np.median(gaps)),
        gap_worst=worst(gaps),
        trip_rate=float(np.mean([row["value"].trip_rate for row in rows])),
        trips=trips,
        **figures,
        design=_combined(task, mine["design"]),
        reference_design=None if ref is None else _combined(task, ref["design"]),
        methods=mine["methods"],
        **{k: settings[k] for k in ("episodes", "replicates", "seed")},
        reference_source=source,
        reads_state=reads_state,
    )
