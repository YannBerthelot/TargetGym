"""The evidence behind ``certified.AUTO``: each estimator's error on one task's
reference, per scenario, at equal rollouts, with the uncertainty of each
comparison.

    python scripts/certified_compare.py cstr --episodes 1024 --out DIR
    python scripts/certified_compare.py --table evidence/certified_compare \
        --write docs/certified-evaluation.md

Runs, per scenario, ``"mc"`` on ``episodes`` episodes, ``"rqmc"`` on as many
in ``replicates`` replicates, ``"rqmc+anti"`` on half as many pairs (the same
rollouts), and on a task with slow noise (``certified.SLOW_NOISE``)
``"rqmc+kl"`` and ``"rqmc+kl+anti"`` too, each on its own seed, through one
``certified.Evaluator`` per method. Writes ``DIR/<task>.json``: per scenario
and method the value, its error, degrees of freedom, rollouts, trip rate and
seconds, and per comparison the factor, how many rollouts of the slower
method one rollout of the faster is worth, with its 95 % interval:

- each RQMC method over MC: ``(se_mc / se_x)^2``. ``se_mc^2`` has ``n - 1``
  degrees of freedom and ``se_x^2`` has ``replicates - 1``, so the estimate
  over the true factor is F-distributed on ``(n - 1, replicates - 1)``.
- A refinement over RQMC at equal rollouts: ``(se_rqmc / se_x)^2``, F on
  ``(replicates - 1, replicates - 1)``.

Where both runs kept their blocks (each episode's cost under MC, each
replicate's mean under RQMC), the interval comes instead from a bootstrap that
resamples each run's blocks (``boot_factor``), which takes no normal law. The
F interval assumes normal replicate means (and episode costs for MC), and a
heavy-tailed cost, such as a rare trip, widens the truth beyond it; outputs
written before 2026-12-26 hold no blocks and carry the F interval. A factor
holds at the budget it was measured at: an RQMC error need not fall as one
over the square root of the episodes. ``pick`` applies the rule
docs/certified-evaluation.md states: a method replaces a simpler one only when
the whole interval of its gain over that one lies above 1. The script
resumes: a method already in the output is not run again. ``--table`` prints
the table docs/certified-evaluation.md shows from a folder of outputs (the
committed ones are in evidence/certified_compare); with ``--write`` it puts
the table into that page between its markers (``MARKERS``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

#: Seed per method, so the estimates are independent of each other.
SEEDS = {"mc": 1, "rqmc": 2, "rqmc+anti": 3, "rqmc+kl": 4, "rqmc+kl+anti": 5}


def factor(se_slow, df_slow, se_fast, df_fast, level=0.95):
    """``(se_slow / se_fast)^2`` with its ``level`` interval, F on
    ``(df_slow, df_fast)``: ``[est / F_hi, est / F_lo]``."""
    from scipy import stats

    if not se_fast:
        return {"estimate": None, "interval": None, "note": "fast error is 0"}
    est = (se_slow / se_fast) ** 2
    q = (1.0 - level) / 2.0
    hi, lo = stats.f.ppf([1.0 - q, q], df_slow, df_fast)
    return {"estimate": est, "interval": [est / hi, est / lo]}


def boot_factor(slow, fast, level=0.95, draws=4000, seed=0):
    """``(se_slow / se_fast)^2`` from two methods' independent blocks (MC's
    episode costs, RQMC's replicate means), each error ``sd / sqrt(n)``, with
    the percentile ``level`` interval of a bootstrap that resamples each
    method's blocks on its own. Unlike :func:`factor` it takes no normal law,
    so a rare large cost widens it as it should."""
    import numpy as np

    slow, fast = np.asarray(slow, float), np.asarray(fast, float)

    def var(b):
        return b.var(axis=-1, ddof=1) / b.shape[-1]

    if not var(fast):
        return {"estimate": None, "interval": None, "note": "fast error is 0"}
    rng = np.random.default_rng(seed)
    rs = slow[rng.integers(0, slow.size, (draws, slow.size))]
    rf = fast[rng.integers(0, fast.size, (draws, fast.size))]
    vf = var(rf)
    ratios = var(rs)[vf > 0] / vf[vf > 0]
    q = (1.0 - level) / 2.0
    lo, hi = np.quantile(ratios, [q, 1.0 - q])
    return {"estimate": float(var(slow) / var(fast)), "interval": [float(lo), float(hi)],
            "law": "bootstrap"}  # fmt: skip


def _factor(slow, fast):
    """The bootstrap factor where both runs kept their blocks, else F's."""
    if slow.get("blocks") and fast.get("blocks"):
        return boot_factor(slow["blocks"], fast["blocks"])
    return dict(factor(slow["se"], slow["df"], fast["se"], fast["df"]), law="F")


def pick(row: dict, methods: list[str]) -> str:
    """The rule: start at MC; RQMC replaces it when RQMC's interval over MC
    lies above 1; a refinement then replaces the pick when the refinement's
    interval over the pick lies above 1 (the best such by estimate). A method
    is never taken on an interval that straddles 1: the simpler one is no worse
    within what was measured."""

    def above(f):
        return (
            f is not None and f.get("interval") is not None and f["interval"][0] > 1.0
        )

    factors = row["factors"]
    best = "rqmc" if above(factors.get("rqmc over mc")) else "mc"
    better = [
        (factors[f"{m} over {best}"]["estimate"], m)
        for m in methods
        if m.startswith("rqmc+") and above(factors.get(f"{m} over {best}"))
    ]
    return max(better)[1] if better else best


NAMES = {"rqmc+anti": "pairs", "rqmc+kl": "KL", "rqmc+kl+anti": "KL + pairs"}
#: Where the table sits in the docs page.
MARKERS = ("<!-- gains table: start -->\n\n", "\n<!-- gains table: end -->")


def _num(x: float, digits: int = 2) -> str:
    """``x`` to ``digits`` significant figures, thousands spaced."""
    if x >= 10**digits:
        return f"{round(x, digits - len(str(int(x)))):,.0f}".replace(",", " ")
    return f"{float(f'{x:.{digits}g}'):g}"


def _gain(f) -> str:
    lo, hi = f["interval"]
    return f"{_num(f['estimate'])} [{_num(lo)}, {_num(hi)}]"


def table(folder) -> str:
    """The markdown table of every output in ``folder``: per task and scenario,
    its weight, ``certified.AUTO``'s method (with the rule's pick beside it
    where the two differ), each RQMC method's gain over MC with its 95 %
    interval, and the MC episodes a 1 % error takes."""
    from target_gym import certified

    found = {
        p.stem: json.loads(p.read_text()) for p in pathlib.Path(folder).glob("*.json")
    }
    order = [t for t in certified.AUTO if t in found] + sorted(
        set(found) - set(certified.AUTO)
    )
    rows = [
        "| Task | Scenario | Weight | `auto` | RQMC over MC | Refinements over MC | MC episodes for 1 % |",
        "|---|---|---|---|---|---|---|",
    ]
    for task in order:
        d = found[task]
        name = task if d["episodes"] == 1024 else f"{task} ({d['episodes']})"
        for s, row in d["scenarios"].items():
            auto = certified._method(task, "auto", s)
            cell = f"{auto}" if auto == row["pick"] else f"{auto} (rule: {row['pick']})"
            f = row["factors"]
            if f["rqmc over mc"].get("interval") is None:
                gains, refine, need = "costs the same every episode", "", "-"
            else:
                gains = _gain(f["rqmc over mc"])
                refine = "; ".join(
                    f"{NAMES[k.split(' over ')[0]]} {_gain(v)}"
                    for k, v in f.items()
                    if k.endswith(" over mc") and k != "rqmc over mc"
                )
                need = _num(max(math.ceil(row["mc for 1 %"]["episodes"]), 1))
            rows.append(
                f"| {name} | {s} | {row['weight']:.2g} | {cell} | {gains} | {refine} | {need} |"
            )
            name = ""
    return "\n".join(rows) + "\n"


def _progress(done: int, total: int) -> None:
    path = os.environ.get("LAB_PROGRESS")
    if path:
        tmp = path + ".tmp"
        pathlib.Path(tmp).write_text(json.dumps({"done": done, "total": total}))
        os.replace(tmp, path)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("task", nargs="?")
    a.add_argument("--table", metavar="FOLDER")
    a.add_argument("--write", metavar="DOC")
    a.add_argument("--episodes", type=int, default=1024)
    a.add_argument("--replicates", type=int, default=32)
    a.add_argument("--out", default=".")
    a = a.parse_args()
    if a.table:
        text = table(a.table)
        if a.write is None:
            print(text, end="")
            return
        doc = pathlib.Path(a.write)
        page = doc.read_text()
        start, end = MARKERS
        i, j = page.index(start) + len(start), page.index(end)
        doc.write_text(page[:i] + text + page[j:])
        return

    import target_gym as tg
    from target_gym import certified

    path = pathlib.Path(a.out) / f"{a.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text()) if path.is_file() else {}
    out.update(task=a.task, episodes=a.episodes, replicates=a.replicates)
    runs = out.setdefault("runs", {})
    methods = ["mc", "rqmc", "rqmc+anti"]
    if a.task in certified.SLOW_NOISE:
        methods += ["rqmc+kl", "rqmc+kl+anti"]
    ref = tg.make_reference(a.task)
    for i, method in enumerate(methods):
        _progress(i, len(methods))
        if method in runs:
            continue
        n = a.episodes // 2 if method.endswith("+anti") else a.episodes
        t0 = time.perf_counter()
        ev = certified.Evaluator(
            a.task, ref, None, method=method, episodes=n, replicates=a.replicates
        )
        built = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = ev(None, seed=SEEDS[method])
        called = time.perf_counter() - t0
        runs[method] = {
            "build_s": built,
            "call_s": called,
            "scenarios": {
                s: {
                    "mean": v.mean,
                    "se": v.se,
                    "df": v.df,
                    "episodes": v.episodes,
                    "rollouts": v.episodes * (2 if method.endswith("+anti") else 1),
                    "trip_rate": v.trip_rate,
                    "blocks": None if v.blocks is None else list(v.blocks),
                }  # fmt: skip
                for s, v in res["scenarios"].items()
            },
        }
        path.write_text(json.dumps(out, indent=1))
        print(a.task, method, f"{built:.0f} s build, {called:.0f} s call", flush=True)
    out["scenarios"] = {}
    for s, w in certified.weights(a.task).items():
        r = {m: runs[m]["scenarios"][s] for m in methods}
        mc, rq = r["mc"], r["rqmc"]
        row = {"weight": w, "factors": {}}
        for m in methods[1:]:
            row["factors"][f"{m} over mc"] = _factor(mc, r[m])
        for m in methods[2:]:
            row["factors"][f"{m} over rqmc"] = _factor(rq, r[m])
        # The estimators share an expectation: each against MC, in its errors.
        row["z vs mc"] = {
            m: (r[m]["mean"] - mc["mean"]) / max((r[m]["se"] ** 2 + mc["se"] ** 2) ** 0.5, 1e-300)
            for m in methods[1:]
        }  # fmt: skip
        # MC episodes for a 1 % error, and the minutes they take at the
        # call's rate (compile excluded).
        if mc["mean"]:
            need = (mc["se"] * mc["episodes"] ** 0.5 / (0.01 * abs(mc["mean"]))) ** 2
            ran = mc["episodes"] * len(certified.weights(a.task))  # one call, all
            per = runs["mc"]["call_s"] / ran
            row["mc for 1 %"] = {"episodes": need, "minutes": need * per / 60.0}
        row["pick"] = pick(row, methods)
        out["scenarios"][s] = row
        print(
            a.task,
            s,
            row["pick"],
            {k: v["estimate"] for k, v in row["factors"].items()},
        )
    _progress(len(methods), len(methods))
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
