"""Write each task's card (task protocol, item 8): ``docs/cards/<task>.md``.

    uv run python scripts/generate_cards.py            # write every card
    uv run python scripts/generate_cards.py --check    # fail if one is stale

A card is generated from two things. Its inputs, ``docs/cards/<task>.json``,
say what only the task's session knows, and the session writes them:

    {
      "job": "The job a real operator is paid to do, in one sentence.",
      "decision": "What the agent sets, and how often.",
      "unit": "the unit of the score's cost, as in 'EUR a step'",
      "prices": [
        {"field": "zone_price", "trades": "a second outside the pressure zone",
         "unit": "kJ/s", "source": "[C3], p. 4"}
      ],
      "not_modelled": ["what the task leaves out, one item each"],
      "unsourced_accepted": "owner, 2026-11-29",
      "history": "How this version came to be, where it changed in place.",
      "mpc": "How the task's MPC on the observation runs, where it says more.",
      "breakdown": {
        "source": "what produced the figures: the script, its commit, the machine",
        "terms": {"Plan not taken": {"expert": 1.234, "mpc": 0.456}}
      }
    }

A price is a parameter that trades one goal against another; its ``source`` is
where it is published, or null where the price is the project's own. A task
waits until every price has a source, unless the owner lets the rest stay
unsourced: ``unsourced_accepted`` then says who decided and when. A frozen task
lists its unsourced prices under the owner's reading of 2026-12-25. An optional
``history`` follows the status line: where a version no release shipped changed
in place and kept its number, the card says so there. An optional ``mpc``
follows the baselines: how the MPC runs, where the task's differs (its re-plan
interval, say). The breakdown is optional: each cost term's mean a step, each scenario weighted as J
weights it, for the expert and one other recorded line. The card shows each
term's share of the saving and refuses a column that does not sum to its line's
recorded J, so the figures cannot drift from the record. The rest
comes from the tree: the scenarios, their weights and the scoring definition
(``target_gym.v1.manifest``), the baselines, each line's saving blended and on
each scenario (the task's v1 record, ``scripts/record_v1.py``), each price's
value in the scored configuration, and
the Gymnasium ID once the task is frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from generate_env_reference import dev_stamp  # noqa: E402

import target_gym as tg  # noqa: E402
from target_gym import registry, scenarios, v1  # noqa: E402

CARDS = ROOT / "docs" / "cards"
NAMES = {
    "nothing": "Doing nothing (actuators held)",
    "expert": "Expert (the frozen reference)",
    "mpc": "MPC on the observation",
    "ppo": "PPO, 30 runs",
    "sac": "SAC, 30 runs",
}
ROOM = (
    "The room, the best line's saving over the reference, is an upper bound on what "
    "a deployed controller would gain: the MPC plans on the task's own model, "
    "estimating only the state, and no plant's controller has its model exact."
)


def _pct(x) -> str:
    return "n.m." if x is None or x != x else f"{100.0 * x:+,.1f} %"


def _scoring_text(scoring: dict, unit: str) -> str:
    ev, run = scoring["evaluation"], scoring["run"]
    if run is not None:
        span = f"a {run['days']:g}-day run of {run['steps']} steps"
    elif ev["scored_steps"] is not None:
        start = ev["unscored_steps"]
        span = f"steps {start} to {start + ev['scored_steps']} of each episode"
    elif ev.get("unscored_steps"):
        span = f"each episode after its first {ev['unscored_steps']} steps"
    else:
        span = "each whole episode"
    # A run's protocol charges its end; an evaluation, its window's edges.
    edges = run if run is not None and run.get("edge_charge") else ev
    store, credit = edges.get("edge_charge"), edges.get("edge_credit", False)
    if not store:
        charge = ""
    elif credit:
        charge = (
            ", charged once for what the store lost and credited for what it "
            f"gained (`{store}`)"
        )
    else:
        charge = f", charged once for what the store lost (`{store}`)"
    seeds = scoring["seeds"]
    return (
        f"The cost is in {unit}, averaged over {span}{charge}. The score is the "
        f"saving over the reference, 1 - J / J_reference, where J weights each "
        f"scenario's mean cost by its share of operating time, on the scoring "
        f"seeds {seeds[0]} to {seeds[-1]} (`tg.score`)."
    )


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _trips_text(rec: dict, names: list, seeds: list) -> str:
    """What the Trips column counts: the episodes with at least one trip, of
    every scenario and seed a line ran, times its runs for a learned line."""
    base = len(names) * len(seeds)
    groups: dict[tuple, list[str]] = {}
    for line in v1.LINES:
        got = rec["lines"].get(line)
        if got is None:
            continue
        k = len(got.get("seeds") or seeds)
        runs = got.get("training", {}).get("runs", 1)
        if k * runs == len(seeds):
            continue
        if runs == 1:
            groups.setdefault((k, 1, f"its {k} seeds"), []).append(NAMES[line])
        else:
            on = "every seed" if k == len(seeds) else f"{k} seeds"
            why = f"{runs} runs on {on}"
            groups.setdefault((k, runs, why), []).append(line.upper())
    said = [
        f"of {len(names) * k * runs} for {_join(who)} ({why})"
        for (k, runs, why), who in groups.items()
    ]
    head = (
        "The Trips column counts the episodes in which a line tripped at least once, "
        f"of {base} for a line on every seed ({len(names)} scenarios of "
        f"{len(seeds)} seeds)"
    )
    return _join([head, *said]) + "."


def _baselines(
    task: str, rec: dict | None, unit: str, names: list, seeds: list
) -> list[str]:
    if rec is None:
        return [
            "Not recorded yet: `scripts/record_v1.py` records them.",
        ]
    # Each line's saving on each scenario, the row's in tg.score's table. The card
    # computes none of its own: a line recorded without them is recorded again.
    per = {
        line: {
            r.get("scenario"): r["saving"] for r in got["scenarios"] if "saving" in r
        }
        for line, got in rec["lines"].items()
    }
    gaps = {line: [s for s in names if s not in by] for line, by in per.items()}
    said = "; ".join(f"{line} on {', '.join(g)}" for line, g in gaps.items() if g)
    if said:
        raise SystemExit(
            f"{task}: the record holds no saving for {said}: record it again (--again)"
        )
    heads = "".join(f" `{s}` |" for s in names)
    recorded = rec.get("seeds")
    where = f", {recorded[0]} to {recorded[-1]} of each scenario," if recorded else ""
    out = [
        f"Recorded on the scoring seeds{where} "
        f"at commit `{(rec.get('commit') or '?')[:10]}` "
        f"({dev_stamp(rec['stamp'])}). The interval is 95 %, over seeds, and over runs too for "
        "the learned agents. A scenario's column is the line's saving on that "
        "scenario alone."
        + "".join(
            f" {NAMES[x]} ran on seeds {got['seeds'][0]} to {got['seeds'][-1]} of "
            "each scenario alone, against the expert on the same windows."
            + (
                f" There the expert's J is {got['J_reference']:.4g}."
                if "J_reference" in got
                else ""
            )
            for x, got in rec["lines"].items()
            if "seeds" in got
        )
        + " "
        + _trips_text(rec, names, recorded or seeds),
        "",
        f"| Baseline | J ({unit} a step) | Saving | Interval |{heads} Trips |",
        "|---|---|---|---|" + "---|" * (len(names) + 1),
    ]
    for line in v1.LINES:
        got = rec["lines"].get(line)
        if got is None:
            out.append(f"| {NAMES[line]} | not recorded |" + " |" * (len(names) + 3))
            continue
        lo, hi = got["saving_ci"]
        trips = sum(_total(row["policy_trips"]) for row in got["scenarios"])
        cells = "".join(f" {_pct(per[line][s])} |" for s in names)
        # A line on fewer seeds than the others: its J is not on the same windows.
        on = got.get("seeds")
        cost = f"{got['J']:.4g}" + (f" (seeds {on[0]} to {on[-1]})" if on else "")
        out.append(
            f"| {NAMES[line]} | {cost} | {_pct(got['saving'])} | "
            f"[{_pct(lo)}, {_pct(hi)}] |{cells} {trips} |"
        )
    learned = [rec["lines"][x] for x in ("ppo", "sac") if x in rec["lines"]]
    trained = [got["training"] for got in learned]
    for got, run in zip(learned, trained):
        machine = run["machine"]
        on = f"{machine['cores']} cores"
        if machine.get("allotted"):
            on = (
                f"{machine['allotted']} CPUs allotted by labd, "
                f"of the {machine['cores']} it could run on"
            )
        out.append("")
        out.append(
            f"{run['algorithm']} trained {run['runs']} runs of {run['steps']:,} steps "
            f"in {run['training_seconds']:g} s on {on} "
            f"({machine['backend']}, JAX {machine['jax']}, {run['library']} "
            f"{run['version']})." + _learned_text(got, run)
        )
    if trained:
        out += ["", _recipe_text(trained)]
    said = _stack_text(rec["lines"])
    if said:
        out += ["", said]
    return out


#: How a learned line whose record stamps no recipe was trained: the 0.9.0
#: recipe of ``target_gym.learned`` (audit rl-api-1 and rl-api-3).
UNSTAMPED_RECIPE = (
    "trained on the measured reward but on `tg.make`'s single default "
    "configuration rather than the score's scenario mix, over whole episodes "
    "with no edge charge, at gamma 0.99 on agent seeds 0 to 29"
)
#: The normalisation an Ajax 0.5.0 run gets when its settings say nothing.
AJAX_050_NORMALISES = {"normalize_observations": False, "normalize_rewards": False}


def _learned_text(got: dict, run: dict) -> str:
    """A learned line's trip-free saving, actuator ratios and diverged runs,
    where the record keeps them (records from 2026-12-26 and 2026-12-28 on)."""
    name, out = run["algorithm"], ""
    free = (got.get("trip_split") or {}).get("saving_trip_free")
    if free is not None:
        out += (
            f" On the seed pairs where neither {name} nor the reference tripped, "
            f"{name} saves {_pct(free)} (descriptive: those pairs are chosen by "
            "the outcome)."
        )
    if "diverged_runs" in run:
        bad = run["diverged_runs"]
        out += (
            f" {len(bad)} of {name}'s {run['runs']} runs diverged "
            f"(runs {_join([str(i) for i in bad])}): their actions went NaN."
            if bad
            else f" None of {name}'s {run['runs']} runs diverged."
        )
    return out + _ratio_text(got, run)


def _ratio_text(got: dict, run: dict) -> str:
    """A learned line's travel and reversal ratios over the reference, and how
    many runs the two ratios read (``ratio_runs_dropped``)."""
    name, travel, turns = (
        run["algorithm"],
        got.get("travel_ratio"),
        got.get("reversal_ratio"),
    )
    if travel is None or turns is None:
        return ""
    if not (math.isfinite(travel) and math.isfinite(turns)):
        return (
            f" {name}'s actuator ratios are not finite: a diverged run's NaN actions "
            "reach both ratios, and the record predates leaving diverged runs out."
        )
    out = (
        f" {name} moved the actuators {travel:.3g} times as far as the reference "
        f"and changed direction {turns:.3g} times as often"
    )
    dropped, runs = got.get("ratio_runs_dropped"), run["runs"]
    if dropped is None:
        return out + "."
    if not dropped:
        return out + f", over all {runs} runs."
    left = "the diverged run is" if dropped == 1 else f"the {dropped} diverged runs are"
    return (
        out
        + f", over {runs - dropped} of the {runs} runs: {left} left out of both ratios."
    )


def _normalised(run: dict) -> str:
    """What a learned run normalised, from its settings, with Ajax 0.5.0's
    defaults where the settings are silent."""
    settings = dict(run.get("settings") or {})
    if run.get("version") == "0.5.0":
        settings = AJAX_050_NORMALISES | settings
    obs, rew = (settings.get(k) for k in AJAX_050_NORMALISES)
    if obs is None or rew is None:
        return f"{run['algorithm']}'s normalisation is not recorded"
    said = {(True, True): "observations and rewards", (True, False): "observations"}
    said |= {(False, True): "rewards", (False, False): "neither"}
    return f"{run['algorithm']} normalised {said[(obs, rew)]}"


#: Where a stamped gamma came from (``training["gamma_basis"]``).
GAMMA_BASIS = {
    "rule": "by section 6's rule of the RL protocol",
    "preview": "from the task's preview",
    "fallback": "a fallback, since section 6 gives the task no time constant",
}


def _stamped_text(run: dict) -> str:
    """A learned run's recipe as the run stamps it: its environment, its gamma
    and where that gamma came from, and its agent seeds."""
    name = run["algorithm"]
    env = run["environment"]
    how = "; ".join(f"{k}: {v}" for k, v in env.items())
    gamma = (run.get("settings") or {}).get("gamma")
    basis = run.get("gamma_basis")
    said = "not recorded" if gamma is None else f"{gamma:.6g}"
    if gamma is not None and basis:
        said += f", {GAMMA_BASIS.get(basis, basis)}"
    seeds = run.get("agent_seeds")
    if not seeds:
        on = "agent seeds not recorded"
    elif list(seeds) == list(range(seeds[0], seeds[-1] + 1)):
        on = f"agent seeds {seeds[0]} to {seeds[-1]}"
    else:
        on = "agent seeds " + ", ".join(map(str, seeds))
    return f"{name} trained with {how}. {name}'s gamma is {said}, and {name} ran {on}."


def _recipe_text(trained: list[dict]) -> str:
    """How the learned lines trained, beyond their runs and steps: the 0.9.0
    recipe for a record that stamps none, and each run's normalisation."""
    names = _join([run["algorithm"] for run in trained])
    stamped = [run for run in trained if "environment" in run]
    if stamped:
        head = " ".join(_stamped_text(run) for run in stamped)
    else:
        head = (
            f"The {names} lines are a preliminary slice, not a protocol result: "
            f"they {UNSTAMPED_RECIPE}."
        )
    return head + " " + "; ".join(_normalised(run) for run in trained) + "."


def _stack_text(lines: dict) -> str:
    """The Python and the JAX the record's lines ran on, where it says (owner,
    2026-11-30): one sentence if they share one, else the most common with the
    others named."""

    def words(s):
        return f"Python {s['python']} and JAX {s['jax']}"

    stacks = {x: lines[x]["stack"] for x in NAMES if "stack" in lines.get(x, {})}
    missing = [NAMES[x] for x in NAMES if x in lines and x not in stacks]
    if not stacks:
        return "The record does not name the Python and the JAX its lines ran on."
    said = [words(s) for s in stacks.values()]
    common = max(said, key=said.count)
    gap = f" The record does not name them for {_join(missing)}." if missing else ""
    if said.count(common) == len(said):
        who = "Every line" if not missing else "Every line that names them"
        return f"{who} was recorded on {common}.{gap}"
    others = [
        f"{NAMES[x]}: {words(s)}" for x, s in stacks.items() if words(s) != common
    ]
    return f"The lines were recorded on {common} ({'; '.join(others)}).{gap}"


#: How far a breakdown's column may sum from its line's recorded J. The terms are
#: typed in, each rounded to a few digits, and a run on another machine sums in
#: another order; a column further off comes from another run than the record's,
#: and the card would contradict its own baselines table.
TOTAL_RTOL = 0.005


def _breakdown(
    task: str, breakdown: dict, rec: dict | None, unit: str, pending=frozenset()
) -> list[str]:
    """The saving by cost term: the expert's and one line's mean cost a step,
    each column checked against its line's recorded J. A line in ``pending``,
    which a later job of the record makes, is not refused: the card says the
    breakdown follows once that line is recorded."""
    terms = breakdown["terms"]
    lines = set(next(iter(terms.values())))
    if (
        "expert" not in lines
        or len(lines) != 2
        or any(set(v) != lines for v in terms.values())
    ):
        raise SystemExit(
            f"{task}: each term of the breakdown gives the expert and one other line"
        )
    (other,) = lines - {"expert"}
    recorded = (rec or {}).get("lines", {})
    totals = {x: sum(v[x] for v in terms.values()) for x in lines}
    waiting = sorted(x for x in lines if x not in recorded and x in pending)
    if waiting:
        names = " and ".join(NAMES[x] for x in waiting)
        return [f"The saving by cost term follows once {names} is recorded."]
    for x in lines:
        if x not in recorded:
            raise SystemExit(f"{task}: the breakdown has {x}, which the record lacks")
    # A line run on fewer seeds is set against the expert on its own windows, as
    # its saving is: there the expert costs the line's J_reference.
    seeds = recorded[other].get("seeds")
    for x in lines:
        J = recorded[x]["J"]
        if x == "expert" and seeds:
            J = recorded[other]["J_reference"]
        if abs(totals[x] - J) > TOTAL_RTOL * abs(J):
            raise SystemExit(
                f"{task}: the breakdown's {x} terms sum to {totals[x]:.4g}, the "
                f"record's J is {J:.4g}: take the breakdown on the recorded run"
            )
    saving = totals["expert"] - totals[other]
    out = [
        f"Where the saving comes from: each cost term's mean a step, in {unit}, each "
        f"scenario weighted as J weights it ({breakdown['source']}). Each column "
        f"sums to its line's recorded J, to within {100 * TOTAL_RTOL:g} %."
        + (
            f" Both columns are on seeds {seeds[0]} to {seeds[-1]}, the ones "
            f"{NAMES[other]} ran on."
            if seeds
            else ""
        ),
        "",
        f"| Term | {NAMES['expert']} | {NAMES[other]} | Share of the saving |",
        "|---|---|---|---|",
    ]
    for name, v in [*terms.items(), ("Total", totals)]:
        share = (v["expert"] - v[other]) / saving if saving else None
        out.append(f"| {name} | {v['expert']:.4g} | {v[other]:.4g} | {_pct(share)} |")
    return out


def _expert(task: str) -> str:
    """Which controller the reference is (item 3, as read on 2026-11-28): the
    shipped expert, a published ladder rung, which is the shipped expert too
    (``reference/frozen.py`` builds it from the registry entry), or a recipe
    rung that differs from it."""
    from target_gym import reference

    frozen = reference.load(task)
    if frozen is None or frozen["kind"] == "expert":
        return (
            "The reference is the task's shipped expert, `tg.make_expert`, frozen "
            "as data."
        )
    kept = (
        f"The reference is the reference ladder's `{frozen['rung']}` rung, frozen as "
        "data: the ladder keeps the cheapest rung on its seeds, so its cost picked "
        "it."
    )
    if frozen["law"].get("published"):
        return (
            f"{kept} That rung is the task's published controller, which is also "
            "the shipped expert, `tg.make_expert`."
        )
    return (
        f"{kept} It differs from the shipped expert, `tg.make_expert`; on this "
        'card, "expert" names the reference.'
    )


def _total(trips) -> int:
    return int(sum(trips)) if isinstance(trips, list) else int(trips)


def _prices(inputs: dict, task: str, frozen: bool = False) -> list[str]:
    params = tg.make(task)[1]
    prices = inputs.get("prices", [])
    out = ["| Price | Value | Unit | Trades | Source |", "|---|---|---|---|---|"]
    for p in prices:
        if not hasattr(params, p["field"]):
            raise SystemExit(f"{task}: the card prices {p['field']!r}, not a parameter")
        source = p.get("source") or "ours, not sourced"
        value = getattr(params, p["field"])
        out.append(
            f"| `{p['field']}` | {value:g} | {p['unit']} | {p['trades']} | {source} |"
        )
    sourced = sum(1 for p in prices if p.get("source"))
    out += ["", f"{sourced} of {len(prices)} prices have a published source."]
    if sourced < len(prices) and inputs.get("unsourced_accepted"):
        out.append(f"The rest stay unsourced ({inputs['unsourced_accepted']}).")
    elif sourced < len(prices) and frozen:
        out.append(
            "The rest stay unsourced and are listed here, as the owner's reading of "
            "2026-12-25 accepts for a frozen task (task protocol, items 2 and 3)."
        )
    elif sourced < len(prices):
        out.append(
            "A task waits until every one does (items 2 and 3, the owner's reading "
            "of 2026-11-28)."
        )
    return out


def card(
    task: str,
    inputs: dict,
    records=v1.RECORDS,
    manifests=v1.MANIFESTS,
    pending=frozenset(),
) -> str:
    """Task ``task``'s card from its ``inputs``; ``pending`` names the lines a
    later job of the record makes (``scripts/record_v1.py``), which a breakdown
    may name before they exist."""
    spec = registry.get(task)
    entry = v1.frozen(manifests).get(task)
    scoring = v1.manifest(task)["scoring"]
    suite = {s.name: s for s in scenarios.suite(spec)}
    title = registry.display_name(task)
    if entry is None:
        status = (
            "A v1 candidate, not frozen yet; its development stamp is "
            f"{dev_stamp(spec.versioned_name)}."
        )
    else:
        status = (
            f"Frozen as `{entry['id']}` on {entry['frozen']} at commit "
            f"`{(entry['commit'] or '?')[:10]}` (development stamp "
            f"{dev_stamp(entry['stamp'])})."
        )
    lines = [f"# {title}: the task card", "", status, ""]
    if inputs.get("history"):
        lines += [inputs["history"], ""]
    lines += ["## The job", ""]
    lines += [inputs["job"], "", f"**The decision.** {inputs['decision']}", ""]
    lines += ["## The score", "", _scoring_text(scoring, inputs["unit"]), ""]
    lines += ["| Scenario | Weight | What it is |", "|---|---|---|"]
    for name, part in scoring["scenarios"].items():
        lines.append(f"| `{name}` | {part['weight']:.3f} | {suite[name].description} |")
    lines += ["", "## Baselines", "", _expert(task), ""]
    rec = v1.record(task, records)
    lines += _baselines(
        task, rec, inputs["unit"], list(scoring["scenarios"]), scoring["seeds"]
    )
    if inputs.get("mpc"):
        lines += ["", inputs["mpc"]]
    if "breakdown" in inputs:
        lines += [
            "",
            *_breakdown(task, inputs["breakdown"], rec, inputs["unit"], pending),
        ]
    lines += ["", ROOM, "", "## Prices", ""]
    lines += _prices(inputs, task, frozen=entry is not None)
    lines += ["", "## What it does not model", ""]
    lines += [f"- {item}" for item in inputs["not_modelled"]]
    lines += _beyond(task)
    if entry is not None:
        lines += [
            "",
            "## Use it",
            "",
            "```python",
            "import gymnasium",
            "import target_gym",
        ]
        lines += ["", f'env = gymnasium.make("{entry["id"]}")', "```"]
    return "\n".join(lines) + "\n"


def _beyond(task: str) -> list[str]:
    """Where the card's task meets the two tools beside the score: its hidden
    plants, where it has a transfer catalogue page, and its certified values."""
    out = ["", "## Hidden plants and certified values", ""]
    if (ROOT / "docs" / "transfer" / f"{task}.md").is_file():
        out.append(
            f"- **Hidden plants.** [The {task} catalogue](../transfer/{task}.md) "
            "lists how its plants differ from the design model and the "
            "reference's record on them; "
            f'`transfer.evaluate("{task}", policy)` runs a policy on them '
            "([Transfer track](../transfer-track.md))."
        )
    out.append(
        f'- **Certified values.** `certified.value("{task}", policy)` gives a '
        "policy's expected cost per step, the J above, with its standard error "
        "([Certified values](../certified-evaluation.md))."
    )
    return out


def write(task: str, records=v1.RECORDS, pending=frozenset()) -> pathlib.Path | None:
    """Write ``task``'s card where it has inputs; returns its path."""
    source = CARDS / f"{task}.json"
    if not source.is_file():
        return None
    path = CARDS / f"{task}.md"
    path.write_text(
        card(task, json.loads(source.read_text()), records=records, pending=pending)
    )
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stale = []
    for source in sorted(CARDS.glob("*.json")):
        task, path = source.stem, source.with_suffix(".md")
        text = card(task, json.loads(source.read_text()))
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
    if stale:
        print("stale cards, run scripts/generate_cards.py:", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
