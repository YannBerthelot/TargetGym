"""Recorded results for learned policies, and the shape they are recorded in.

The library ships a tuned PID and an MPC upper bound for every environment so a
learned policy has something real to beat. This is where the learned side of that
comparison is kept. It is recorded rather than reproduced: training costs
GPU-hours, and the answer only moves when the environment or the agent moves.
Each record carries a fingerprint of what determines it, and a record whose
fingerprint no longer matches the tree is refused rather than believed.

The fingerprint here is :func:`~target_gym.provenance.environment_fingerprint`,
which is narrower than the baselines' one: a tabula-rasa agent never runs a PID,
so re-tuning a controller must not throw away its training run, while a change
to the reward or the integrator must.

An expert-based agent does run the PID, in training or at deployment, so what it
learned depends on the gains. ``record_result(..., expert_based=True)`` stamps
:func:`~target_gym.provenance.expert_fingerprint` beside the environment's, and
a retune then marks that record stale. Records without the field are judged on
the environment alone.

Writing results
---------------
Training happens outside this package: the dependency runs one way, from the
RL library to here, so that installing TargetGym never drags in an RL framework.
A runner calls :func:`record_result` with what it measured and this module
stamps the provenance.

On a scored task the result is ``tg.score``'s comparison with the frozen
reference (docs/rl-protocol.md, section 4), passed whole as ``score``. It is
stamped with the task's v1 parts (``v1.manifest``: plant, scoring and
reference), so a change to any of them marks it stale::

    import target_gym as tg
    from target_gym.rl_results import record_result

    result = tg.score("cstr", policies)     # one policy per training run
    record_result(
        env="cstr",
        algorithm="PPO",
        library="ajax",
        library_version=ajax.__version__,
        total_timesteps=204_800,
        config={"n_envs": 16, "gamma": 0.99},
        score=result,
    )

The older tracking protocol records ``returns``, one undiscounted return per
seed over the environment's own episode (``episode_steps``, the scored
configuration's ``max_steps_in_episode``: 1800 on plane), and may pass
``costs``, each scenario's cost per step on each of ``seeds``, one row per
training run, stamped with the charter's fingerprints of the reference it is
read against (``charter.current``), which only tasks with a charter record have.

``config`` is free-form and is stored verbatim. It is not fingerprinted: two
runs of the same agent at different learning rates are different *results*, not
stale ones. What the fingerprint protects is the claim that a number describes
*this* environment.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Iterable

from target_gym.provenance import (
    _ROOT,
    environment_fingerprint,
    expert_fingerprint,
)

RL_RESULTS_PATH = _ROOT / "data" / "rl_results.json"

#: Fields every record must carry. Kept explicit so a malformed record fails
#: when it is written rather than when someone reads it into a table.
REQUIRED_FIELDS = (
    "env",
    "env_version",
    "algorithm",
    "library",
    "env_fingerprint",
    "returns",
    "episode_steps",
    "total_timesteps",
    "recorded",
)


def result_key(env: str, algorithm: str, tag: str | None = None) -> str:
    """One record per environment, algorithm and optional variant tag."""
    return f"{env}/{algorithm}" + (f"/{tag}" if tag else "")


def load_results() -> dict:
    """Every recorded result, or an empty mapping if none exist yet."""
    if not RL_RESULTS_PATH.exists():
        return {}
    return json.loads(RL_RESULTS_PATH.read_text())


def record_result(
    env: str,
    algorithm: str,
    library: str,
    returns: Iterable[float] | None = None,
    episode_steps: int | None = None,
    total_timesteps: int | None = None,
    config: dict[str, Any] | None = None,
    library_version: str | None = None,
    tag: str | None = None,
    notes: str | None = None,
    expert_based: bool = False,
    costs: dict[str, list[list[float]]] | None = None,
    seeds: list[int] | None = None,
    score: dict | None = None,
) -> dict:
    """Stamp a measured result with its provenance and store it.

    ``score`` is ``tg.score``'s result for this task, the comparison with its
    frozen reference: kept with the task's v1 parts (``v1.manifest``), so a
    change to its plant, scoring or reference marks it stale. ``ValueError``
    for a score of another task or one that leaves out a scenario the score
    weighs. With a score, ``returns`` may be left out (none are stored) and
    ``episode_steps`` defaults to the environment's own episode.

    ``returns`` is one undiscounted episode return per seed, measured the same
    way the shipped baselines are, so the numbers sit in the same column as the
    PID's and the MPC's. Anything else (a training curve, a normalised score) is
    not comparable to them and does not belong here.

    ``expert_based`` says the agent ran the expert, in training or at
    deployment, and stamps ``expert_fingerprint`` so a retune marks the record
    stale. A driver must set it: left at False, the retune goes unnoticed.

    ``costs`` and ``seeds``, the charter's protocol: every scenario of the task,
    each run's cost on each seed. ``ValueError`` for another scenario set or a
    run without a cost per seed.
    """
    from target_gym.registry import REGISTRY

    if env not in REGISTRY:
        raise KeyError(f"unknown environment {env!r}")
    if total_timesteps is None:
        raise ValueError(f"{env}/{algorithm}: total_timesteps not given")
    values = [float(v) for v in returns or ()]
    if not values and score is None:
        raise ValueError(f"{env}/{algorithm}: no returns given")
    if episode_steps is None:
        if score is None:
            raise ValueError(f"{env}/{algorithm}: episode_steps not given")
        episode_steps = int(REGISTRY[env].make_test_params().max_steps_in_episode)

    record = {
        "env": env,
        # The citable identity, alongside the registry key: what that entry meant
        # when the number was measured.
        "env_version": REGISTRY[env].versioned_name,
        "algorithm": algorithm,
        "library": library,
        "library_version": library_version,
        "env_fingerprint": environment_fingerprint(REGISTRY[env]),
        "expert_fingerprint": (
            expert_fingerprint(REGISTRY[env]) if expert_based else None
        ),
        "n_seeds": len(values),
        "returns": [round(v, 6) for v in values],
        "episode_steps": int(episode_steps),
        "total_timesteps": int(total_timesteps),
        "config": config or {},
        "notes": notes,
        "recorded": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }

    if costs is not None:
        record |= _charter_costs(env, costs, seeds)
    if score is not None:
        record |= _scored(env, score)

    results = load_results()
    results[result_key(env, algorithm, tag)] = record
    results["_meta"] = {
        "note": (
            "Learned-policy results, recorded outside this package and checked "
            "here. Regenerate a stale entry by re-running its training; see "
            "docs/rl-baselines.md."
        ),
        "updated": record["recorded"],
    }
    RL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RL_RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return record


def _charter_stamp(env: str) -> dict:
    from target_gym import charter

    now = charter.current(env)
    return {"version": now["version"], "anchor": now["fingerprints"]["anchor"]}


def _charter_costs(env: str, costs: dict, seeds) -> dict:
    """The protocol's fields of a record, checked against the task's scenarios."""
    from target_gym import scenarios, scoring_runs
    from target_gym.registry import REGISTRY

    if env in scoring_runs.PROTOCOLS:
        names = set(scoring_runs.weights(env))
    else:
        names = set(scenarios.weights(REGISTRY[env]))
    seeds = [int(s) for s in seeds or ()]
    if set(costs) != names:
        raise ValueError(f"{env}: costs cover {sorted(costs)}, not {sorted(names)}")
    rows = {s: [[float(c) for c in run] for run in v] for s, v in costs.items()}
    if not seeds or any(len(r) != len(seeds) for v in rows.values() for r in v):
        raise ValueError(f"{env}: every run needs one cost per seed of {seeds}")
    return {"costs": rows, "seeds": seeds, "charter": _charter_stamp(env)}


#: What a record keeps of ``tg.score``'s result: the headline and its rows,
#: not the card's recorded lines.
SCORE_KEYS = (
    "task",
    "seeds",
    "saving",
    "saving_ci",
    "run_savings",
    "per_scenario",
    "worst",
    "probability_of_improvement",
    "ties",
    "scenarios",
    "read_state",
    "reference",
    "days",
)


def _v1_stamp(env: str) -> dict:
    from target_gym import v1

    now = v1.manifest(env)
    return {"stamp": now["stamp"], "parts": now["parts"]}


def _plain(value):
    """``value`` as JSON has it: NumPy scalars and arrays as Python ones."""
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON")


def _scored(env: str, score: dict) -> dict:
    """The fields of a record from ``tg.score``'s ``score``, checked against
    the task's scenarios, with the task's v1 parts."""
    from target_gym import certified

    if score.get("task") != env:
        raise ValueError(f"a score of {score.get('task')!r} recorded as {env!r}")
    names = list(certified.weights(env))
    got = [row["scenario"] for row in score.get("scenarios", ())]
    if sorted(got) != sorted(names):
        raise ValueError(f"{env}: the score covers {sorted(got)}, not {sorted(names)}")
    kept = {k: score[k] for k in SCORE_KEYS if k in score}
    kept = json.loads(json.dumps(kept, default=_plain))
    return {"score": kept, "v1": _v1_stamp(env)}


def is_current(record: dict) -> bool:
    """Whether a record still describes the environment as it stands now, if its
    agent ran the expert, that expert, on the charter's protocol, the
    reference it is read against, and for a score, the task's v1 parts. A
    stamp whose move a proof covers on the integration branch is current
    (``stamps.proven``); one changed on purpose is not."""
    from target_gym import stamps
    from target_gym.registry import REGISTRY

    env = record["env"]
    spec = REGISTRY.get(env)
    if spec is None:
        return False
    ran_at = record.get("commit")

    def same(stamp, got, now):
        return stamps.proven(env, stamp, got, now, ran_at=ran_at)

    if not same("env", record["env_fingerprint"], environment_fingerprint(spec)):
        return False
    expert = record.get("expert_fingerprint")
    if expert is not None and not same("expert", expert, expert_fingerprint(spec)):
        return False
    scored = record.get("v1")
    if scored is not None:
        now = _v1_stamp(env)
        got = scored.get("parts", {})
        if scored.get("stamp") != now["stamp"] or set(got) != set(now["parts"]):
            return False
        if not all(same(f"v1.{k}", got[k], v) for k, v in now["parts"].items()):
            return False
    stamp = record.get("charter")
    return stamp is None or stamp == _charter_stamp(record["env"])
