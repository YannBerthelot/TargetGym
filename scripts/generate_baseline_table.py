"""The baseline results page, ``baseline-results.md``, and its charts.

The docs build makes them (``docs/hooks.py`` calls ``outputs``), so nothing
here is committed and a re-record changes only its task's data files. To look
at them outside the site::

    uv run python scripts/generate_baseline_table.py --out DIR

The page opens with a chart of each task's oracle and ceiling against its
expert: interactive on the docs site (``docs/javascripts/results-chart.js``
draws it from the rows embedded in the page), and as two static images for
the README, light and dark (``images/results-vs-expert*.svg``, which the
README links on the published site). ``capability_svg`` draws the expert's
and the oracle's capability profiles; the docs do not publish them in this
release (owner, 2026-11-24), so ``outputs`` leaves them out.

Only the scored tasks (``charter.FLAGSHIP``) have rows here. The records of a
task outside the suite are not held current, so the page prints none of their
numbers and lists those tasks by name at its end.

The page is the headline results of the whole library, so it is generated from
the recorded data rather than transcribed: the protocol scores from
``src/target_gym/data/protocol_results/`` (``scripts/evaluate_baselines.py``)
and the episode returns from ``src/target_gym/data/baseline_returns/``
(``scripts/record_baselines.py``). Hand-transcription is exactly the drift this
repository has spent a lot of effort eliminating everywhere else.

Returns are reported as a **cost per step**: minus the mean return divided
by the episode length. Every version-2 reward is minus a sum of non-negative
costs (docs/reward-shaping.md) -- tracking in floor-widths, avoidable
consumption, a failure charge -- so the per-step cost is comparable across
seeds of one plant and reads directly ("how many floor-widths off, on
average, over the episode"). It is *not* comparable across plants: the priced
plants are in dollars or euros per step, and an episode return mixes the
reach transient with the hold in a proportion set by the episode length. The
room to grow and the score (``target_gym.scoring``) are the numbers to compare
across plants.

Under version 1 the rewards were products of terms in [0, 1] and the table
reported the return as a share of the episode's ceiling; a positive mean return
now means a row was recorded against version 1 and is stale.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

#: What the docs build publishes, by path under ``docs/``.
PAGE = "baseline-results.md"
IMAGES = {
    False: "images/results-vs-expert.svg",
    True: "images/results-vs-expert-dark.svg",
}
CAPABILITY_IMAGES = {
    False: "images/capability-profile.svg",
    True: "images/capability-profile-dark.svg",
}

INTRO = """\
# Baseline results

<!-- Written by scripts/generate_baseline_table.py from the v1 records
     (src/target_gym/data/v1_records/) and the earlier protocol's records
     at build time. Do not edit by hand. -->

This page gives the results of the scored suite: {scored}. The other tasks
run the same way but are not scored, and are listed [at the end](#not-scored).

A scored task is scored against the task's reference, `tg.make_reference(task)`:
a line's saving is `1 - J_line / J_reference`, the share of the reference's
cost per step that the line saves ([Comparing results](comparing.md)). Each
task's card gives the costs, the scenarios and the prices behind the tables
below. To score your own policy, call `tg.score(task, policy)`. How the
controllers are built and measured is in
[How the baselines work](baselines.md).
"""


def _fmt(x) -> str:
    """Three significant figures, written the way a reader scans them: plain
    in the middle of the range, short scientific (``1.11e6``) at the ends."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if x == 0:
        return "0"
    if 100 <= abs(x) < 1e5:
        return f"{x:,.0f}"
    if 1e-3 <= abs(x) < 100:
        return f"{x:.3g}"
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def _grouped(rows: dict, columns: int) -> list[str]:
    """Table rows in the sidebar's order, under a bold row per family."""
    from target_gym.registry import GROUPS, REGISTRY

    out = []
    for key, label in GROUPS.items():
        names = [n for n, s in REGISTRY.items() if s.group == key and n in rows]
        if names:
            out.append(f"| **{label}** |" + " |" * (columns - 1))
            out += [f"| [`{n}`](environments/{n}.md) | {rows[n]} |" for n in names]
    return out


def _seeds(counts) -> str:
    counts = sorted(set(counts))
    return (
        f"{counts[0]} seeds"
        if len(counts) == 1
        else f"{counts[0]} to {counts[-1]} seeds"
    )


def chart_rows(data: dict) -> list[dict]:
    """One row per registered task in ``data``, in registry order: what the
    chart draws, as recorded. A task no oracle ships for has ``None`` for the
    oracle's hold and gain. A task charged in money has no hold to draw
    (``scoring.held``) and is left out."""
    from target_gym.registry import GROUPS, REGISTRY
    from target_gym.scoring import held

    return [
        {
            "name": name,
            "group": GROUPS[spec.group],
            "expert": data[name]["pid"]["hold_tracking"],
            "oracle": data[name].get("mpc", {}).get("hold_tracking"),
            "ceiling": data[name]["ceiling"],
            "expert_gain": data[name]["pid"]["gain"],
            "oracle_gain": data[name].get("mpc", {}).get("gain"),
        }
        for name, spec in REGISTRY.items()
        if name in data and held(data[name])
    ]


def _decades(x: float, ref: float) -> float:
    return float(np.log10(x / ref)) if x > 0 else -np.inf


#: The static image's colours, light and dark: the docs' chart palette on
#: GitHub's own page backgrounds.
_INK = {
    False: dict(
        bg="#ffffff", text="#0b0b0b", sub="#52514e", muted="#898781",
        grid="#e1e0d9", conn="#c3c2b7", tick="#52514e",
        expert="#2a78d6", oracle="#eb6834",
    ),
    True: dict(
        bg="#0d1117", text="#f0efec", sub="#c3c2b7", muted="#898781",
        grid="#2c2c2a", conn="#383835", tick="#c3c2b7",
        expert="#3987e5", oracle="#d95926",
    ),
}  # fmt: skip


def results_svg(rows: list[dict], dark: bool = False) -> str:
    """The chart anchored on the expert, as a standalone image: each task's
    oracle hold and ceiling in decades from its expert's hold (left is
    cheaper), grouped by family and sorted by the room the task leaves."""
    from target_gym.registry import GROUPS

    ink, lo, hi = _INK[dark], -5.0, 1.5
    width, left, right, row_h, head_h = 680, 170, 664, 19, 26

    def x(v):
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * (right - left)

    def text(px, py, s, size=11, fill="sub", anchor="start", extra=""):
        return (
            f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" '
            f'fill="{ink[fill]}" text-anchor="{anchor}"{extra}>{s}</text>'
        )

    body, y = [], 58.0
    for label in GROUPS.values():
        group = [r for r in rows if r["group"] == label]
        group.sort(key=lambda r: -_decades(r["expert"], r["ceiling"]))
        if not group:
            continue
        body.append(text(0, y + 18, label, 12, "text", extra=' font-weight="500"'))
        body.append(
            f'<line x1="0" x2="{right}" y1="{y + 24}" y2="{y + 24}" '
            f'stroke="{ink["grid"]}"/>'
        )
        y += head_h
        for r in group:
            cy = y + row_h / 2
            has_oracle = r["oracle"] is not None
            oracle = _decades(r["oracle"], r["expert"]) if has_oracle else None
            ceiling = _decades(r["ceiling"], r["expert"])
            if not has_oracle:
                mark = "none"
            else:
                mark = "off-axis" if not np.isfinite(oracle) else f"{oracle:.2f}"
            parts = [
                text(left - 24, cy + 4, r["name"], 11.5, anchor="end", extra=_MONO)
            ]
            if has_oracle:
                parts.append(
                    f'<line x1="{x(0):.1f}" x2="{x(oracle):.1f}" y1="{cy}" '
                    f'y2="{cy}" stroke="{ink["conn"]}" stroke-width="2" '
                    'stroke-linecap="round"/>'
                )
            for v in (oracle, ceiling) if has_oracle else (ceiling,):
                if v < lo:
                    parts.append(text(x(lo) - 11, cy + 4, "‹", 12, "muted", "middle"))
                if v > hi:
                    parts.append(text(x(hi) + 9, cy + 4, "›", 12, "muted", "middle"))
            parts.append(
                f'<rect x="{x(ceiling) - 1:.1f}" y="{cy - 7}" width="2" '
                f'height="14" rx="1" fill="{ink["tick"]}"/>'
            )
            if has_oracle:
                parts.append(
                    f'<rect x="{x(oracle) - 5:.1f}" y="{cy - 5}" width="10" '
                    f'height="10" rx="1.5" fill="{ink["oracle"]}" '
                    f'stroke="{ink["bg"]}" stroke-width="2"/>'
                )
            parts.append(
                f'<circle cx="{x(0):.1f}" cy="{cy}" r="5.5" '
                f'fill="{ink["expert"]}" stroke="{ink["bg"]}" stroke-width="2"/>'
            )
            body.append(
                f'<g data-task="{r["name"]}" data-oracle="{mark}" '
                f'data-ceiling="{ceiling:.2f}">' + "".join(parts) + "</g>"
            )
            y += row_h
    top, axis = 52.0, []
    ticks = [(-5, "10⁵×"), (-4, "10⁴×"), (-3, "1000×"), (-2, "100×"),
             (-1, "10×"), (0, "expert"), (1, "10× costlier")]  # fmt: skip
    for v, label in ticks:
        dash = ' stroke-dasharray="3 3"' if v == 0 else ""
        axis.append(
            f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top}" y2="{y}" '
            f'stroke="{ink["muted" if v == 0 else "grid"]}"{dash}/>'
        )
        axis.append(text(x(v), y + 16, label, 11, "muted", "middle"))
    axis.append(
        text((left + right) / 2, y + 36,
             "Hold cost relative to the expert (log scale; left is cheaper)",
             12, anchor="middle")
    )  # fmt: skip
    legend = [
        text(0, 16, "Oracle and ceiling against each task's expert", 13, "text",
             extra=' font-weight="500"'),
        f'<circle cx="6" cy="36" r="5" fill="{ink["expert"]}"/>',
        text(16, 40, "Expert", 12),
        f'<rect x="76" y="31" width="10" height="10" rx="1.5" fill="{ink["oracle"]}"/>',
        text(92, 40, "Oracle (full-state MPC)", 12),
        f'<rect x="250" y="29" width="2" height="14" rx="1" fill="{ink["tick"]}"/>',
        text(258, 40, "Ceiling (instrument resolution)", 12),
    ]  # fmt: skip
    height = y + 48
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" '
        f'width="{width}" height="{height:.0f}" font-family="{_SANS}" role="img" '
        "aria-label=\"Each task's oracle hold cost and ceiling relative to its "
        'expert, in decades">'
        f'<rect class="bg" width="100%" height="100%" fill="{ink["bg"]}"/>'
        + "".join(legend + axis + body)
        + "</svg>\n"
    )


def _label_lines(label: str) -> list[str]:
    """A long capability label on two lines, so the radars fit side by side."""
    if len(label) > 12 and " " in label:
        head, tail = label.rsplit(" ", 1)
        return [head, tail]
    return [label]


def capability_svg(data: dict, dark: bool = False) -> str:
    """The expert's and the oracle's capability profiles from the records,
    as two standalone radars, hold and reach (docs/capability-profile.md):
    the expert on its 0.5 ring, the oracle where its records put it."""
    from target_gym import suite

    refs = suite.references(data)
    ink, n, big = _INK[dark], len(suite.AXES), 82.0
    width, height = 700, 330
    centres = {"hold": (180.0, 190.0), "reach": (520.0, 190.0)}
    edges = {"hold": "edge: ceiling", "reach": "edge: best known"}

    def at(cx, cy, k, r):
        # Rounded before use: maths libraries differ in the last bit, and a
        # point landing on 149.25 would print as 149.2 on one platform and
        # 149.3 on another, failing the docs check.
        a = 2.0 * math.pi * k / n  # clockwise from the top
        dx, dy, r = round(math.sin(a), 6), round(math.cos(a), 6), round(r, 4)
        return cx + big * r * dx, cy - big * r * dy

    def pts(xy):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)

    body = []
    for which, (cx, cy) in centres.items():
        for ring in (0.25, 0.5, 0.75, 1.0):
            ring_xy = [at(cx, cy, k, ring) for k in range(n)]
            body.append(
                f'<polygon points="{pts(ring_xy)}" fill="none" stroke="{ink["grid"]}"/>'
            )
        for k, axis in enumerate(suite.AXES):
            x, y = at(cx, cy, k, 1.0)
            body.append(
                f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
                f'stroke="{ink["grid"]}"/>'
            )
            known = any(not math.isnan(refs[w][which][axis]) for w in refs)
            lx, ly = at(cx, cy, k, 1.13)
            sin = round(math.sin(2.0 * math.pi * k / n), 6)
            anchor = "middle" if abs(sin) < 0.1 else ("start" if sin > 0 else "end")
            lines = _label_lines(suite.LABELS[axis])
            ly += (
                4.0
                - 6.0 * (len(lines) - 1)
                + (6.0 if abs(sin) < 0.1 and ly > cy else 0)
            )
            spans = "".join(
                f'<tspan x="{lx:.1f}" dy="{0 if i == 0 else 12}">{t}</tspan>'
                for i, t in enumerate(lines)
            )
            fill = ink["sub"] if known else ink["muted"]
            body.append(
                f'<text y="{ly:.1f}" font-size="10" fill="{fill}" '
                f'text-anchor="{anchor}">{spans}</text>'
            )
        for who in ("expert", "oracle"):
            r = [round(refs[who][which][a], 4) for a in suite.AXES]
            ks = [k for k in range(n) if not math.isnan(r[k])]
            xy = [at(cx, cy, k, r[k]) for k in ks]
            dash = ' stroke-dasharray="5 4"' if who == "expert" else ""
            fill = f'{ink[who]}" fill-opacity="0.12' if who == "oracle" else "none"
            body.append(
                f'<polygon points="{pts(xy)}" fill="{fill}" stroke="{ink[who]}" '
                f'stroke-width="2"{dash}/>'
            )
            body += [
                f'<circle data-radar="{which}" data-who="{who}" '
                f'data-axis="{suite.AXES[k]}" data-r="{r[k]:.2f}" cx="{x:.1f}" '
                f'cy="{y:.1f}" r="{3 if who == "oracle" else 0}" fill="{ink[who]}"/>'
                for k, (x, y) in zip(ks, xy)
            ]
        body.append(
            f'<text x="{cx:.1f}" y="62" font-size="12" fill="{ink["text"]}" '
            f'text-anchor="middle" font-weight="500">{which.capitalize()} '
            f'<tspan fill="{ink["muted"]}" font-weight="400">({edges[which]})'
            "</tspan></text>"
        )
    legend = [
        f'<text x="0" y="16" font-size="13" fill="{ink["text"]}" font-weight="500">'
        "Capability profiles of the expert and the oracle</text>",
        f'<line x1="0" y1="36" x2="18" y2="36" stroke="{ink["expert"]}" '
        'stroke-width="2" stroke-dasharray="5 4"/>',
        f'<text x="24" y="40" font-size="12" fill="{ink["sub"]}">Expert</text>',
        f'<rect x="84" y="31" width="10" height="10" rx="1.5" fill="{ink["oracle"]}"/>',
        f'<text x="100" y="40" font-size="12" fill="{ink["sub"]}">'
        "Oracle (full-state MPC)</text>",
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{_SANS}" role="img" '
        'aria-label="The expert and the oracle on each capability, hold and '
        'reach">'
        f'<rect class="bg" width="100%" height="100%" fill="{ink["bg"]}"/>'
        + "".join(legend + body)
        + "</svg>\n"
    )


_SANS = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
_MONO = ' font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'


def _glance() -> list[str]:
    rows = chart_rows(_protocol())
    return [
        "## At a glance",
        "",
        "How many times cheaper the oracle holds each target than the expert,",
        "and where the ceiling sits: tracking every quantity within its",
        "instrument's resolution. Switch the anchor to the ceiling to see how far",
        "each controller is from as good as a real plant can verify. Hover a row",
        "for the numbers, including the whole episode. Only tasks scored on",
        "tracking are drawn; a task charged in money is under Charter lines.",
        *(
            []
            if rows
            else [
                "",
                "The chart draws the earlier protocol's tracking records. No scored",
                "task has a record of that protocol that matches the frozen task, so",
                "the chart has no row. The [scored suite](#the-scored-suite) above",
                "gives the v1 results.",
            ]
        ),
        "",
        '<div class="tg-results-chart"></div>',
        '<script type="application/json" id="tg-results-data">'
        + json.dumps(rows, separators=(",", ":"))
        + "</script>",
    ]


def _room() -> list[str]:
    from target_gym.scoring import headroom, held, score

    data = _protocol()
    rows = {}
    for name, r in data.items():
        if not held(r):
            continue
        pid, mpc, c = r.get("pid"), r.get("mpc"), r["ceiling"]
        b = pid and pid["hold_tracking"]
        x = mpc and mpc["hold_tracking"]
        s = score(x, b, c) if pid and mpc else None
        rows[name] = (
            f"{_fmt(b)} | {_fmt(c)} | {headroom(b, c):.2f} | {_fmt(x)} | "
            f"{'—' if s is None or s != s else f'{s:.2f}'}"
        )
    if not rows:
        return []
    return [
        "## Room to grow",
        "",
        "**Hold** is the tracking cost per step once a controller has settled on",
        "each target, after a settle fixed per environment. The **ceiling** is",
        "tracking every quantity within its instrument's resolution: as good as a",
        "real plant can verify. **Room** is the number of decades from the expert's",
        "hold down to the ceiling; 0 means the expert is already there. The",
        "**oracle score** places the oracle between the expert (0) and the ceiling",
        "(1). Score a policy the same way with `target_gym.scoring.score_policy`.",
        f"{_seeds(r['seeds'] for r in data.values())} each.",
        "",
        "| environment | expert hold | ceiling | room (decades) | oracle hold | oracle score |",
        "| --- | --- | --- | --- | --- | --- |",
        *_grouped(rows, 6),
    ]


def _episode() -> list[str]:
    data = _protocol()
    rows, failing = {}, []
    for name, r in data.items():
        pid, mpc = r.get("pid"), r.get("mpc")
        ratio = pid["gain"] / mpc["gain"] if pid and mpc and mpc["gain"] > 0 else None
        rows[name] = (
            f"{_fmt(pid and pid['gain'])} | {_fmt(mpc and mpc['gain'])} | "
            f"{_fmt(ratio)} | {_fmt(r.get('pid') and r['pid']['transient_cost'])} | "
            f"{_fmt(r.get('mpc') and r['mpc']['transient_cost'])}"
        )
        for who, m in (("expert", pid), ("oracle", mpc)):
            if m and m["failure_rate"] > 0:
                failing.append(f"the {who} on `{name}` ({m['failure_rate']:.3g})")
    if not rows:
        return []
    lines = [
        "## Whole episode",
        "",
        "The **gain** is the mean cost per step after the plant's burn-in, moves",
        "between targets included: what the plant pays. **Oracle vs expert** is",
        "the expert's gain divided by the oracle's, so 10 means the oracle pays a",
        "tenth. The **transient** is the summed cost around each target change.",
        "",
        "| environment | expert gain | oracle gain | oracle vs expert | expert transient | oracle transient |",
        "| --- | --- | --- | --- | --- | --- |",
        *_grouped(rows, 6),
    ]
    if failing:
        lines += ["", "Trip rate per target change: " + ", ".join(failing) + "."]
    return lines


def _returns() -> list[str]:
    from target_gym.provenance import load_recorded_baselines

    recorded = _current(_scored(load_recorded_baselines()))
    rows, stale, losing, tripping, seeds = {}, [], [], [], []
    for name, row in recorded.items():
        if "pid_returns" not in row or "mpc_returns" not in row:
            continue
        pid = np.asarray(row["pid_returns"], dtype=float)
        mpc = np.asarray(row["mpc_returns"], dtype=float)
        steps = int(row["steps"])
        # Version-2 rewards are costs: a positive mean return can only come
        # from a row recorded against the version-1 reward, and is stale.
        # Worth shouting about rather than publishing.
        if max(pid.mean(), mpc.mean()) > 1e-9:
            stale.append(
                f"{name}: positive mean return, recorded against the version-1 reward"
            )
        won = int((mpc > pid).sum())
        flag = " ⚠️" if won < len(pid) / 2 else ""
        if flag:
            losing.append(f"`{name}`")
        if row["mpc_trips"]:
            tripping.append(f"`{name}` ({row['mpc_trips']})")
        seeds.append(len(pid))
        rows[name] = (
            f"{steps} | {_fmt(-pid.mean() / steps)} | {_fmt(-mpc.mean() / steps)} | "
            f"{won}/{len(pid)}{flag}"
        )
    if stale:
        raise SystemExit(
            "refusing to publish: "
            + "; ".join(stale)
            + "\nRe-record those environments before regenerating the page."
        )
    if not rows:
        return []
    lines = [
        "## Episode returns",
        "",
        "The cost per step over the whole test episode (minus the return divided by",
        "the episode length): reaching the targets and holding them, together.",
        f"{_seeds(seeds)}, paired: **oracle wins** counts the seeds where the oracle",
        "beat the expert.",
        "",
        "| environment | steps | expert cost/step | oracle cost/step | oracle wins |",
        "| --- | --- | --- | --- | --- |",
        *_grouped(rows, 5),
    ]
    if losing:
        lines += [
            "",
            "⚠️ The oracle loses more seeds than it wins here, so it is not an upper "
            "bound: " + ", ".join(losing) + ".",
        ]
    if tripping:
        lines += ["", "Oracle trips over the seeds: " + ", ".join(tripping) + "."]
    return lines


def _caveats() -> list[str]:
    from target_gym.registry import REGISTRY

    notes = [
        f"- [`{n}`](environments/{n}.md): {s.baselines_note}"
        for n, s in _scored(REGISTRY).items()
        if s.baselines_note
    ]
    return ["## Caveats", "", *notes] if notes else []


def _span(seeds) -> str:
    """Seeds as a reader scans them: ``200 to 209`` when they run on."""
    seeds = list(seeds)
    if seeds == list(range(seeds[0], seeds[-1] + 1)) and len(seeds) > 2:
        return f"{seeds[0]} to {seeds[-1]}"
    return ", ".join(map(str, seeds))


def _v1_row(task: str, rec=None, fingerprints=None) -> str | None:
    """``task``'s charter-lines row from its v1 record (``scripts/record_v1.py``):
    doing nothing as the null, the frozen expert as the reference and the
    observation-only MPC, on the record's seeds; it records no ceiling and no
    J2. None when there is no record or the tree has moved from its parts
    (a move a proof covers on the integration branch is no move, ``stamps``).
    A line whose code moved since (``v1.line_states`` against ``fingerprints``,
    the tree's by default) reads "not current", or "changed on purpose" when
    the move is listed for its re-record at the gate."""
    from target_gym import stamps, v1

    rec = v1.record(task) if rec is None else rec
    now = v1.manifest(task)["parts"]
    if not rec or set(rec["parts"]) != set(now):
        return None
    if v1.unaccepted(task, rec["parts"], now, numbers=True):
        return None
    lines = rec["lines"]
    if fingerprints is None:
        fingerprints = v1.line_fingerprints(task)
    states = v1.line_states(rec, fingerprints, task)

    def cell(name: str) -> str:
        if name not in lines:
            return "not recorded"
        if states.get(name) == stamps.ON_PURPOSE:
            return "changed on purpose"
        if states.get(name) == stamps.STALE:
            return "not current"
        trips = sum(row["policy_trips"] for row in lines[name]["scenarios"])
        return _fmt(lines[name]["J"]) + f" ({trips})"

    said = f"v1, seeds {_span(rec['seeds'])}"
    if "seeds" in lines.get("mpc", {}):
        said += f" (MPC {_span(lines['mpc']['seeds'])})"
    cells = [cell("nothing"), cell("expert"), cell("mpc"), "—", "—", said]
    return f"| {task} | {' | '.join(cells)} |"


#: The lines the suite table shows, by record key, with their headings.
SUITE_LINES = {
    "nothing": "Doing nothing",
    "mpc": "MPC on the observation",
    "ppo": "PPO",
    "sac": "SAC",
}


#: A room's line, as the room column names it.
ROOM_LINE = {"mpc": "MPC", "ppo": "PPO", "sac": "SAC"}


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _pct(x: float) -> str:
    return f"{100 * x:+,.1f} %"


def _suite() -> list[str]:
    """The scored suite's v1 records: each line's saving over the reference
    with its 95 % interval, the room and the line it comes from, and the
    episodes each line tripped in, of all it ran, with a link to each card."""
    from target_gym import charter, scorecard, v1

    savings, trips, runs = [], [], set()
    short: dict[str, list[str]] = {}
    for task in charter.FLAGSHIP:
        rec = v1.record(task)
        link = f"[`{task}`](cards/{task}.md)"
        if rec is None or rec["parts"] != v1.manifest(task)["parts"]:
            savings.append(f"| {link} | not current |" + " |" * len(SUITE_LINES))
            continue
        room = scorecard.lines(task)
        cells, counts = [], []
        for key in SUITE_LINES:
            line = rec["lines"].get(key)
            if line is None:
                cells.append("not recorded")
                counts.append("not recorded")
                continue
            low, high = line["saving_ci"]
            cells.append(f"{_pct(line['saving'])} [{_pct(low)}, {_pct(high)}]")
            seeds = line.get("seeds") or rec["seeds"]
            n_runs = line.get("training", {}).get("runs", 1)
            runs |= {n_runs} if "training" in line else set()
            of = len(line["scenarios"]) * len(seeds) * n_runs
            got = sum(
                int(sum(r["policy_trips"]))
                if isinstance(r["policy_trips"], list)
                else int(r["policy_trips"])
                for r in line["scenarios"]
            )
            counts.append(f"{got:,} of {of:,}")
            if key == "mpc" and len(seeds) < len(rec["seeds"]):
                short.setdefault(_span(seeds), []).append(f"`{task}`")
        head = f"{_pct(room['room'])} ({ROOM_LINE[room['room_line']]})"
        savings.append(f"| {link} | {head} | {' | '.join(cells)} |")
        trips.append(f"| {link} | {' | '.join(counts)} |")
    if not savings:
        return []
    heads = " | ".join(SUITE_LINES.values())
    rules = "---|" * len(SUITE_LINES)
    trained = " and ".join(str(n) for n in sorted(runs))
    note = [
        f"The MPC ran seeds {span} of each scenario on {_and(tasks)}."
        for span, tasks in short.items()
    ]
    return [
        "## The scored suite",
        "",
        "Each line's saving over the reference on the scoring seeds, 200 to 209",
        "of each scenario, with a 95 % interval, from the task's v1 record. The",
        "room is the best line's saving. PPO and SAC each trained",
        f"{trained} runs, and the intervals of PPO and SAC cover the runs too.",
        *(["", *note] if note else []),
        "",
        f"| Task | Room | {heads} |",
        f"|---|---|{rules}",
        *savings,
        "",
        "The episodes in which a line tripped at least once, of every episode",
        "the line ran: each scenario and seed, times the runs of a learned line.",
        "",
        f"| Task | {heads} |",
        f"|---|{rules}",
        *trips,
    ]


def _charter() -> list[str]:
    """Charter J3's four lines on J, from ``data/charter``; a scored task with
    no charter record matching the tree has its row from its v1 record, which
    replaces it once the task is frozen. Nothing until a task has a record."""
    from target_gym import charter

    def cell(ln) -> str:
        return ln if isinstance(ln, str) else _fmt(ln["J"]) + f" ({ln['trips']})"

    parts = {"best_null": "nulls", "reference": "reference", "mpc": "mpc"}
    parts["ceiling"] = "ceiling"
    rows = []
    for t in charter.FLAGSHIP:
        # A stale part reads "not current" and a record with nothing current has
        # no row (owner, 2026-11-25).
        r = charter.load(t)
        stale = set(charter.stale_parts(r, charter.current(t))) if r else None
        if not r or stale == set(charter.PARTS):
            if row := _v1_row(t):
                rows.append(row)
            continue
        r = {k: v for k, v in r.items() if k not in stale}
        lines = charter.j3(r)
        j2 = r.get("j2", {}).get("accepted")
        j2 = "not current" if "j2" in stale else "—" if j2 is None else j2
        cells = [
            "not current" if p in stale else cell(lines[k]) for k, p in parts.items()
        ]
        cells += [f"{j2}", "charter J3, seeds 100 to 109"]
        rows.append(f"| {t} | {' | '.join(cells)} |")
    if not rows:
        return []
    return [
        "## Charter lines",
        "",
        "Expected cost per step `J` over each task's weighted scenarios, trips in",
        "brackets. A row's record says where it comes from: charter J3, on seeds",
        "100 to 109, where the reference is the anchor; or, for a scored task with",
        "no charter record matching the tree, its v1 record on the scoring seeds,",
        "where the null is doing nothing, the reference is the frozen expert and",
        "the MPC reads only the observation. A v1 record holds no ceiling and no J2.",
        "",
        "| task | best null | reference | MPC | ceiling | accepted (J2) | record |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *rows,
    ]


def _unscored() -> list[str]:
    """Every task outside the suite, by status, with a link to its page."""
    from target_gym import charter
    from target_gym.registry import REGISTRY

    said = {
        charter.UNDER_REVIEW: "Under review",
        charter.EXTRA: "Extra, kept with its reason and never scored",
        charter.FIXTURE: "Test fixture",
    }
    lines = [
        "## Not scored",
        "",
        "These tasks are registered and run through `tg.make`, but their records",
        "are not held current, so no number is published for them. Each task's",
        "page says where it stands.",
        "",
    ]
    for status, label in said.items():
        names = [n for n in REGISTRY if charter.status(n) == status]
        links = ", ".join(f"[`{n}`](environments/{n}.md)" for n in names)
        lines += [f"- **{label}:** {links}."] if names else []
    return lines


def _page() -> str:
    from target_gym import charter

    sections = (
        _suite(),
        _glance(),
        _room(),
        _charter(),
        _episode(),
        _returns(),
        _caveats(),
    )
    names = [f"`{n}`" for n in charter.FLAGSHIP]
    intro = INTRO.format(scored=", ".join(names[:-1]) + " and " + names[-1])
    parts = [intro, *("\n".join(p) for p in (*sections, _unscored()) if p)]
    return "\n\n".join(s.strip("\n") for s in parts) + "\n"


def _scored(rows: dict) -> dict:
    """The rows of the scored tasks, in ``rows``' order."""
    from target_gym.charter import FLAGSHIP

    return {name: row for name, row in rows.items() if name in FLAGSHIP}


def _current(rows: dict) -> dict:
    """The scored tasks' rows as far as the tree still describes them
    (``records.current_parts``): a stale part is not published (owner,
    2026-11-25), and a row with nothing current is left out."""
    from target_gym import records
    from target_gym.provenance import fingerprints
    from target_gym.registry import REGISTRY

    kept = {
        n: records.current_parts(r, fingerprints(REGISTRY[n])) for n, r in rows.items()
    }
    return {n: r for n, r in _scored(kept).items() if r}


def _protocol() -> dict:
    """The recorded protocol rows the page publishes: the scored tasks',
    current ones only."""
    from target_gym.scoring import recorded

    return _current(_scored(recorded()))


def outputs() -> dict[str, str]:
    """Every generated file, by its path under ``docs/``."""
    data = _protocol()
    rows = chart_rows(data)
    return {PAGE: _page(), **{p: results_svg(rows, d) for d, p in IMAGES.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    for rel, content in outputs().items():
        path = args.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
