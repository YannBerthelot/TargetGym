"""The charter's comparison as one call (charter J4).

:func:`rollouts` runs a policy in the experts' form on every seed of a task at
once, compiled once: the episodes ``benchmark.run_policy`` runs one step at a
time, much faster. :func:`episode_costs` reads each as the task's evaluation
does, over its scored window and with its edge charge.

Kept out of every provenance fingerprint, like ``scoring_runs``: it decides how a
task is scored, not what the task is.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from target_gym import evaluation
from target_gym.benchmark import _per_seed, seed_keys

__all__ = ["BASELOAD", "episode_costs", "lines", "rollouts", "score", "trip_split"]


def rollouts(
    spec,
    params,
    policy,
    seeds,
    n_steps: int | None = None,
    apart: bool = False,
    terms: bool = False,
    env=None,
    uniforms=None,
    seed_params: bool = True,
) -> dict:
    """``policy``'s episodes on ``seeds`` of ``spec`` at ``params``, every seed at
    once in one compiled program; ``apart``, one seed at a time through one
    compiled program for a single episode, so that an episode gives the same
    numbers whichever seeds are run beside it. ``policy`` has the experts' form:
    ``memory = policy.reset(n)``, then ``action, memory = policy.step(memory,
    obs)`` for one episode, pure, so it is vmapped over the seeds. A policy
    with ``start(memory, state) -> memory`` reads each episode's state once, at
    its reset, as doing nothing reads where the reset left the actuators.

    Episode ``i`` is the one ``benchmark.run_policy`` runs on ``seeds[i]``: its
    reset and step keys, its parameters (``benchmark.seed_params``), and its plant
    frozen once it terminates. Returns per-episode, per-step ``reward``,
    ``tripped`` and, for a plant that stores what it buys, ``stored_value``, each
    ``(n, T)``; ``actions``, what the actuators did as fractions of their span,
    ``(n, T, n_act)``; and each episode's ``length``. With ``terms``, each
    reward term ``k`` at ``"term:k"``, ``(n, T)``, as ``benchmark.run_policy``
    records it.

    ``env`` runs the episodes on that environment instead of the task's own
    (a hidden plant, ``target_gym.transfer``). ``uniforms``, ``(n, d)``, gives
    each episode's reset its row to read its draws from
    (``certified.scripted_draws``), its steps still on their keys.

    ``seed_params=False`` runs every seed on ``params`` as given, without the
    plant's ``params_for_seed`` (the compressor's machine then drawn over its
    whole range rather than in the seed's tenth)."""
    env = spec.make_env() if env is None else env
    n = len(seeds)
    T = int(params.max_steps_in_episode) if n_steps is None else int(n_steps)
    per_seed = seed_params and hasattr(env, "params_for_seed")
    p = _per_seed(env, params, seeds, False) if per_seed else params
    pa = 0 if per_seed else None
    reset_keys, step_keys = seed_keys(seeds, T)
    stored = getattr(env, "stored_value", None)
    n_act = env.action_space(params).shape[0]
    at_reset = getattr(policy, "start", None)
    terms_fn = getattr(env, "reward_terms", None) if terms else None
    m = 1 if apart else n  # the episodes one call of the program runs

    def run(reset_keys, step_keys, p, memory, uniforms):
        if uniforms is None:
            obs, state = jax.vmap(env.reset_env, in_axes=(0, pa))(reset_keys, p)
        else:
            from target_gym.certified import scripted_reset

            reset = jax.vmap(scripted_reset(env), in_axes=(0, 0, pa))
            obs, state = reset(uniforms, reset_keys, p)
        if callable(at_reset):
            memory = jax.vmap(at_reset)(memory, state)
        step = jax.vmap(env.step_env, in_axes=(0, 0, 0, pa))
        act = jax.vmap(policy.step)

        def body(carry, keys):
            obs, state, memory, done = carry
            action, memory = act(memory, obs)
            action = jnp.reshape(jnp.asarray(action, jnp.float32), (m, n_act))
            obs_n, state_n, r, term, info = step(keys, state, action, p)
            live = ~done

            def freeze(new, old):
                shape = live.shape + (1,) * (new.ndim - 1)
                return jnp.where(jnp.reshape(live, shape), new, old)

            obs_n = freeze(obs_n, obs)
            state_n = jax.tree.map(freeze, state_n, state)
            tripped = info.get("tripped") if isinstance(info, dict) else None
            tripped = jnp.zeros(m, bool) if tripped is None else tripped.astype(bool)
            applied = info.get("applied_action") if isinstance(info, dict) else None
            applied = action if applied is None else jnp.reshape(applied, (m, n_act))
            out = {
                "reward": jnp.where(done, 0.0, r),
                "tripped": tripped & live,
                "terminated": done | term,
                "applied": applied,
            }
            if stored is not None:
                out["stored_value"] = jax.vmap(stored, in_axes=(0, pa))(state_n, p)
            if terms:
                step_terms = (
                    info.get("reward_terms") if isinstance(info, dict) else None
                )
                if step_terms is None and terms_fn is not None:
                    step_terms = jax.vmap(terms_fn, in_axes=(0, pa))(state_n, p)
                out |= {f"term:{k}": v for k, v in (step_terms or {}).items()}
            return (obs_n, state_n, memory, done | term), out

        start = (obs, state, memory, jnp.zeros(m, bool))
        _, out = jax.lax.scan(body, start, step_keys)
        return out

    program = jax.jit(run)
    if apart:
        parts = [
            program(
                reset_keys[i : i + 1],
                step_keys[:, i : i + 1],
                jax.tree.map(lambda x: x[i : i + 1], p) if per_seed else p,
                policy.reset(1),
                None if uniforms is None else uniforms[i : i + 1],
            )
            for i in range(n)
        ]
        out = {k: jnp.concatenate([o[k] for o in parts], axis=1) for k in parts[0]}
    else:
        out = program(reset_keys, step_keys, p, policy.reset(n), uniforms)
    out = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in out.items()}
    space = env.action_space(params)
    low = np.broadcast_to(np.asarray(space.low, float), (n_act,))
    span = np.broadcast_to(np.asarray(space.high, float), (n_act,)) - low
    out["actions"] = np.clip((out.pop("applied") - low) / span, 0.0, 1.0)
    ended = out.pop("terminated")
    first = np.where(ended.any(axis=1), ended.argmax(axis=1) + 1, T)
    out["reward"] = out["reward"].astype(float)
    out["length"] = np.minimum(first, T).astype(int)
    return out


def _episodes(out: dict) -> list:
    """Each episode of :func:`rollouts` as an ``eval.Episode``, cut at its
    length, its terms the reward terms and the store's value it recorded."""
    from target_gym.eval import Episode

    named = {k.removeprefix("term:"): k for k in out if k.startswith("term:")}
    if "stored_value" in out:
        named["stored_value"] = "stored_value"
    return [
        Episode(
            cost=-out["reward"][i, :L],
            in_band=np.zeros(L, bool),
            target_change=np.zeros(L, bool),
            failed=out["tripped"][i, :L],
            terms={k: np.asarray(out[v][i, :L], float) for k, v in named.items()},
            actions=out["actions"][i, :L],
        )
        for i, L in enumerate(np.asarray(out["length"], int))
    ]


def episode_costs(spec, out: dict) -> np.ndarray:
    """Each episode of :func:`rollouts` as ``evaluation.episode_cost`` reads it:
    its mean cost per step over the scored window, with the edge charge."""
    return np.asarray([evaluation.episode_cost(spec, e) for e in _episodes(out)], float)


# --- the charter's comparison -------------------------------------------------

#: The scenario a load-following plant spends holding full power, which J4 reads
#: apart from its load-following days.
BASELOAD = "baseload"


class _Pure:
    """A pure ``policy(obs) -> action`` in the experts' form, with no memory."""

    def __init__(self, f):
        self.f = f

    def reset(self, n_envs=None):
        return jnp.zeros(() if n_envs is None else (n_envs,), jnp.float32)

    def step(self, memory, obs):
        return self.f(obs), memory


def _form(policy, jit: bool):
    """How ``policy`` runs: compiled (the experts' ``reset``/``step`` form, or a
    pure callable), or on the host, one episode at a time (a ``FullState``, a
    callable that keeps its own memory, or ``jit=False``)."""
    from target_gym.api import Expert, FullState
    from target_gym.experts.pid import HostController

    if isinstance(policy, FullState):
        return "host", policy
    if isinstance(policy, HostController):
        # A PID holding its own memory (``make_pid``): its ``reset()`` and
        # ``step(obs)`` are not the experts' form, so compile its law as one.
        return ("compiled", Expert(policy.controller)) if jit else ("host", policy)
    if callable(getattr(policy, "step", None)) and callable(
        getattr(policy, "reset", None)
    ):
        return "compiled", policy
    if not callable(policy):
        raise TypeError(f"{policy!r} is not a policy")
    if not jit or callable(getattr(policy, "reset", None)):
        return "host", policy
    return "compiled", _Pure(policy)


def host_episode(spec, params, policy, seed, env=None, checkpoint=None) -> dict:
    """One episode of a host ``policy`` on ``params`` and ``seed``, reset first:
    its ``cost`` as the charter reads it, its ``trip`` (1 if it tripped), its
    actuators' ``travel`` and ``reversals``, and its cost by ``terms``: each
    reward term's mean a step over the scored window, and the edge charge where
    the task has one, which add up to the cost. ``env`` runs that environment
    instead of the task's own (a hidden plant). ``checkpoint`` keeps the run, so
    that a killed run resumes (``benchmark.run_policy``). The episode runs the
    parameters the plant's ``params_for_seed`` makes for ``seed``
    (``benchmark.seed_params``), as the compiled runner does, so a seed names
    the same episode on both paths."""
    from target_gym import eval as E
    from target_gym.api import as_policy
    from target_gym.benchmark import seed_params

    params = seed_params(spec.make_env() if env is None else env, params, int(seed))
    own = as_policy(policy)
    if callable(getattr(own, "reset", None)):
        own.reset()
    episode = E.run_episode(
        spec, params, own, seed=int(seed), env=env, checkpoint=checkpoint
    )
    return _episode_record(spec, episode)


def host_run(name, scenario, policy, seeds, params=None, env=None) -> dict:
    """``{"costs", "trips"}`` per seed of a host ``policy`` on a scored run
    (``scoring_runs``), one at a time as it keeps its own memory; ``params``
    and ``env`` as ``scoring_runs.stream`` takes them."""
    from target_gym import scoring_runs
    from target_gym.api import as_policy
    from target_gym.benchmark import CallablePolicy
    from target_gym.runners.runners import reads_state

    costs, trips = [], []
    for seed in seeds:
        own = as_policy(policy)
        if callable(getattr(own, "reset", None)):
            own.reset()
        call = own if reads_state(own) else (lambda o, s, own=own: own(o))
        adapter = CallablePolicy(
            lambda _t, call=call: call, name="policy", oracle=reads_state(own)
        )
        out = scoring_runs.run(name, scenario, adapter, [seed], params=params, env=env)
        costs += out["costs"]
        trips += out["trips"]
    return {"costs": costs, "trips": trips}


def _episode_record(spec, e) -> dict:
    """``host_episode``'s record of the episode ``e`` (an ``eval.Episode``)."""
    from target_gym import eval as E

    cost = evaluation.episode_cost(spec, e)
    window = evaluation.scored_window(spec, len(e.cost))
    edge = evaluation.of(spec).edge_charge
    terms = {
        k: float(np.mean(np.asarray(v, float)[window]))
        for k, v in e.terms.items()
        if k != edge
    }
    if edge is not None:
        terms["edge_charge"] = cost - evaluation.scored_cost(spec, e.cost)
    return {
        "cost": cost,
        "trip": int(np.any(e.failed)),
        "travel": E.travel(e.actions),
        "reversals": E.reversals(e.actions),
        "terms": terms,
    }


def _kept(spec, scenario, params, policy, seeds, episodes) -> dict:
    """``_scenario_run`` for a policy in the experts' form with ``start``: each
    seed's episode as kept in ``episodes``, the others run compiled and apart,
    then kept, each as ``host_episode`` records it."""
    kept = {
        int(s): None if episodes is None else episodes.get(scenario, int(s))
        for s in seeds
    }
    todo = [s for s, e in kept.items() if e is None]
    if todo:
        out = rollouts(spec, params, policy, todo, apart=True, terms=True)
        for seed, e in zip(todo, _episodes(out)):
            kept[seed] = _episode_record(spec, e)
            if episodes is not None:
                episodes.put(scenario, seed, kept[seed])
    runs = [kept[int(s)] for s in seeds]
    return {
        "costs": [r["cost"] for r in runs],
        "trips": [r["trip"] for r in runs],
        "travel": [r["travel"] for r in runs],
        "reversals": [r["reversals"] for r in runs],
    }


def _scenario_run(
    name, spec, scenario, params, form, policy, seeds, protocol, episodes=None
):
    """``{"costs", "trips", "travel", "reversals"}`` per seed of ``policy`` in one
    scenario, each cost as the charter reads it. ``episodes``, for a host policy
    or one that reads the state only at the reset, keeps them: ``get(scenario,
    seed)``, None if not kept, and ``put``; and, where it has one,
    ``checkpoint(scenario, seed)`` keeps a host episode in flight."""
    from target_gym import eval as E
    from target_gym import scoring_runs
    from target_gym.api import FullState

    if protocol:
        # A FullState that reads the state only at the reset runs compiled: on
        # the host one episode is a week of steps.
        inner = policy.policy if isinstance(policy, FullState) else None
        if all(callable(getattr(inner, m, None)) for m in ("reset", "step", "start")):
            form, policy = "compiled", inner
        if form == "compiled":
            out = scoring_runs.run_functional(
                name,
                scenario,
                policy.step,
                policy.reset(),
                seeds,
                start=getattr(policy, "start", None),
            )
            return {"costs": out["costs"], "trips": out["trips"]}
        return host_run(name, scenario, policy, seeds)
    if isinstance(policy, FullState):
        # Compiled, its episodes run apart, so one kept and assembled is the one a
        # whole run gives.
        inner = policy.policy
        if all(callable(getattr(inner, m, None)) for m in ("reset", "step", "start")):
            return _kept(spec, scenario, params, inner, seeds, episodes)
    if form == "compiled":
        out = rollouts(spec, params, policy, seeds)
        actions = [out["actions"][i, :L] for i, L in enumerate(out["length"])]
        return {
            "costs": [float(c) for c in episode_costs(spec, out)],
            "trips": [int(np.any(t)) for t in out["tripped"]],
            "travel": [E.travel(a) for a in actions],
            "reversals": [E.reversals(a) for a in actions],
        }
    runs = []
    for seed in seeds:
        kept = None if episodes is None else episodes.get(scenario, int(seed))
        if kept is None:
            keep = getattr(episodes, "checkpoint", None)
            ckpt = keep(scenario, int(seed)) if callable(keep) else None
            kept = host_episode(spec, params, policy, seed, checkpoint=ckpt)
            if episodes is not None:
                episodes.put(scenario, int(seed), kept)
        runs.append(kept)
    return {
        "costs": [r["cost"] for r in runs],
        "trips": [r["trip"] for r in runs],
        "travel": [r["travel"] for r in runs],
        "reversals": [r["reversals"] for r in runs],
    }


def lines(name: str) -> dict:
    """The recorded lines :func:`score` reports beside a policy's saving.

    On a frozen task they are its v1 record's: ``J``, each recorded baseline's cost
    (``nothing``, ``expert`` (the frozen reference), ``mpc``, ``ppo``, ``sac``);
    ``room``, the best of the MPC's and the learned agents' savings over the
    reference, with ``room_ci``, ``room_line`` (the line it is) and
    ``room_by_scenario``; and ``current``, whether the record was measured on the
    tree as it is now. ``record`` is ``"v1"``. On a scored task not frozen yet they
    are the charter record's, and ``record`` is ``"charter"``.
    """
    from target_gym import v1

    if name in v1.frozen():
        return _v1_lines(name)
    return _charter_lines(name)


def _v1_lines(name: str) -> dict:
    from target_gym import charter, v1

    rec = v1.record(name)
    if rec is None:
        return {"record": "v1", "current": False, "J": {}, "room": charter.NOT_MEASURED}
    got = rec["lines"]
    out = {
        "record": "v1",
        "current": rec["parts"] == v1.manifest(name)["parts"],
        "J": {line: got[line]["J"] for line in v1.LINES if line in got},
    }
    recorded = [line for line in v1.ROOM_LINES if line in got]
    if not recorded:
        return {**out, "room": charter.NOT_MEASURED, "room_by_scenario": {}}
    best = max(recorded, key=lambda line: got[line]["saving"])
    return {
        **out,
        "room": got[best]["saving"],
        "room_ci": list(got[best]["saving_ci"]),
        "room_line": best,
        "room_by_scenario": {
            r["scenario"]: r["saving"] for r in got[best]["scenarios"]
        },
    }


def _charter_lines(name: str) -> dict:
    """J3's lines from the task's charter record, each ``J``, its room, and
    whether the record was measured on this plant."""
    from target_gym import charter, scenarios, scoring_runs
    from target_gym.provenance import environment_fingerprint
    from target_gym.registry import get

    spec = get(name)
    protocol = name in scoring_runs.PROTOCOLS
    weights = scoring_runs.weights(name) if protocol else scenarios.weights(spec)
    record = charter.load(name)
    if record is None:
        return {
            "record": "charter",
            "current": False,
            "J": {},
            "room": charter.NOT_MEASURED,
        }
    lines = charter.j3(record)
    J = {k: v["J"] if isinstance(v, dict) else v for k, v in lines.items()}
    best = lines["best_null"]
    # A record of another suite (a plant since changed) has no room on this one.
    same = all(
        isinstance(lines[k], dict) and set(lines[k]["scenarios"]) == set(weights)
        for k in ("reference", "ceiling")
    )
    room = (
        charter.room(lines["reference"], lines["ceiling"], weights)
        if same
        else charter.NOT_MEASURED
    )
    stamp = environment_fingerprint(spec)
    return {
        "record": "charter",
        "current": record.get("version", {}).get("stamp") == stamp,
        "J": J,
        "best_null": best["name"] if isinstance(best, dict) else best,
        "room": room["J"] if isinstance(room, dict) else room,
        "room_by_scenario": (
            {s: v["room"] for s, v in room["scenarios"].items()}
            if isinstance(room, dict)
            else {}
        ),
    }


def trip_split(costs: dict, weights: dict) -> dict:
    """How much of a comparison is crashes and how much is holding.

    ``costs`` holds, per scenario, the ``policy`` and ``reference`` costs,
    ``(seeds,)`` or ``(runs, seeds)`` for the policy, and their
    ``policy_trips`` and ``reference_trips`` (the ``episodes`` of
    :func:`score`); ``weights`` the scenarios' shares, normalised here.
    Returns each side's weighted share of episodes with a trip
    (``policy_trip_share``, ``reference_trip_share``), the saving over the seed
    pairs where neither side tripped (``saving_trip_free``, NaN without such a
    pair, on ``trip_free_weight`` of the operating time, the scenarios with
    one), and ``policy_cost_from_trips``, the share of the policy's weighted J
    from its episodes with a trip. It is descriptive: the trip-free pairs are
    chosen by the outcome.
    """
    names = list(costs)
    w = np.array([float(weights[n]) for n in names])
    w = w / w.sum()
    pol_share = ref_share = from_trips = j_pol = 0.0
    clean_w, clean_pol, clean_ref = [], [], []
    for wi, n in zip(w, names):
        x = np.asarray(costs[n]["policy"], dtype=float)
        b = np.broadcast_to(np.asarray(costs[n]["reference"], dtype=float), x.shape)
        tx = np.asarray(costs[n]["policy_trips"]).reshape(x.shape) > 0
        tb = np.broadcast_to(np.asarray(costs[n]["reference_trips"]) > 0, x.shape)
        pol_share += wi * tx.mean()
        ref_share += wi * np.mean(np.asarray(costs[n]["reference_trips"]) > 0)
        from_trips += wi * np.mean(np.where(tx, x, 0.0))
        j_pol += wi * x.mean()
        clean = ~tx & ~tb
        if clean.any():
            clean_w.append(wi)
            clean_pol.append(x[clean].mean())
            clean_ref.append(b[clean].mean())
    out = {
        "policy_trip_share": float(pol_share),
        "reference_trip_share": float(ref_share),
        "trip_free_weight": float(sum(clean_w)),
        "saving_trip_free": float("nan"),
        "policy_cost_from_trips": (
            float(from_trips / j_pol) if j_pol > 0 else float("nan")
        ),
    }
    if clean_w:
        cw = np.asarray(clean_w) / sum(clean_w)
        ref = float(np.dot(cw, clean_ref))
        if ref > 0:
            out["saving_trip_free"] = float(1.0 - np.dot(cw, clean_pol) / ref)
    return out


def _part(costs: dict, names, weights: dict, tie: float) -> dict:
    """The headline on ``names`` alone, their weights renormalized."""
    from target_gym.scoring import headline

    head = headline({s: costs[s] for s in names}, {s: weights[s] for s in names}, tie)
    return {k: head[k] for k in ("saving", "saving_ci", "probability_of_improvement")}


def _by_scenario(policy, weights) -> dict[str, list]:
    """Each scenario's runs: one policy or a list for every scenario, or a
    mapping naming each scenario with its own."""
    if not isinstance(policy, dict):
        policy = dict.fromkeys(weights, policy)
    if set(policy) != set(weights):
        raise ValueError(
            f"policies for {sorted(policy)}; the task has {sorted(weights)}"
        )
    out = {
        s: list(p) if isinstance(p, (list, tuple)) else [p] for s, p in policy.items()
    }
    if len({len(r) for r in out.values()}) != 1:
        raise ValueError("every scenario needs the same number of runs")
    return out


def score(
    name: str, policy, seeds=None, jit: bool = True, episodes=None, unscored=False
) -> dict:
    """The charter's comparison of ``policy`` with scored task ``name``'s
    reference (charter J4): ``scoring.headline`` over every scenario, weighted by
    its share of operating time, on the scoring seeds, each episode read over the
    task's scored window with its edge charge; the reactor on its pinned 7-day
    streams. The reference runs beside the policy on the same seeds and worlds.

    ``policy`` is ``policy(obs) -> action``, compiled with JAX, or an object in
    the experts' form (``reset``, ``step(memory, obs)``), compiled too. A policy
    that keeps its own Python memory (it has ``reset`` but no ``step``), one that
    cannot be compiled (``jit=False``) or a ``FullState`` runs on the host, one
    episode at a time; on the reactor's runs, a ``FullState`` whose policy is in
    the experts' form with ``start(memory, state) -> memory``, reading the state
    once at the reset, runs compiled. A list of policies is one per training run; the interval
    then covers the runs too. A mapping gives each scenario its own policy, or
    its own list, for a controller built on each scenario's model such as an
    MPC; it names every scenario, with the same number of runs in each.

    ``seeds`` defaults to the scoring seeds (``charter.ANCHOR_SEEDS``), read
    once for a final result; choose checkpoints and settings on
    ``charter.VALIDATION_SEEDS`` instead. ``episodes`` keeps a host policy's
    episodes apart, one by one (``scripts/record_v1.py``'s ``Episodes``), for a
    single policy on a task not scored on runs. ``unscored`` measures a task
    outside the scored set against its frozen reference, for its own record
    (``scripts/record_v1.py``'s unscored mode): never a published score, so
    ``tg.score`` refuses one.

    Returns the headline's keys, then ``scenarios``, one row per scenario
    (its weight, both ``J``, the saving, the trips and the room),
    ``trip_split`` (:func:`trip_split` on those episodes), ``episodes``
    (every episode read, per scenario: ``policy`` and ``reference`` costs,
    ``policy_trips`` and ``reference_trips``, and, where measured, travel and
    reversals, per seed, per run and seed for a list of policies), ``lines``
    (:func:`lines`: on a frozen task, its v1 record's baselines and room, as its
    card shows them), ``reference`` (its rung,
    and its exits out of sample, on J2's hash seeds), ``read_state`` and, on the
    reactor, ``days``: the saving on baseload days and on load-following days.
    """
    from target_gym import charter, reference, scenarios, scoring_runs
    from target_gym.api import FullState, make_reference
    from target_gym.registry import get
    from target_gym.scoring import headline

    spec = get(name)
    if charter.status(name) != charter.SCORED and not unscored:
        raise ValueError(
            f"{name} is {charter.status(name)}, not scored: its charter lines are "
            f"not held current. The scored tasks: {list(charter.FLAGSHIP)}"
        )
    ref = make_reference(name)
    seeds = tuple(int(s) for s in (charter.ANCHOR_SEEDS if seeds is None else seeds))
    protocol = name in scoring_runs.PROTOCOLS
    weights = scoring_runs.weights(name) if protocol else scenarios.weights(spec)
    by_scenario = _by_scenario(policy, weights)
    if episodes is not None and (
        protocol or any(len(runs) != 1 for runs in by_scenario.values())
    ):
        raise ValueError("episodes are kept for one policy on a task not run on runs")
    costs, table = {}, []
    for s in weights:
        runs = by_scenario[s]
        params = None if protocol else ref.params(s)
        theirs = _scenario_run(name, spec, s, params, "compiled", ref, seeds, protocol)
        ours = [
            _scenario_run(
                name, spec, s, params, *_form(p, jit), seeds, protocol, episodes
            )
            for p in runs
        ]
        one = len(runs) == 1
        row = {
            "policy": ours[0]["costs"] if one else [o["costs"] for o in ours],
            "reference": theirs["costs"],
            "policy_trips": ours[0]["trips"] if one else [o["trips"] for o in ours],
            "reference_trips": theirs["trips"],
        }
        for key in ("travel", "reversals"):
            if key in theirs and all(key in o for o in ours):
                row[f"reference_{key}"] = theirs[key]
                row[f"policy_{key}"] = ours[0][key] if one else [o[key] for o in ours]
        costs[s] = row
    tie = charter.tie_tolerance(name)
    head = headline(costs, weights, tie)
    recorded = lines(name)
    for s, w in weights.items():
        table.append(
            {
                "scenario": s,
                "weight": float(w),
                "J_policy": float(np.mean(costs[s]["policy"])),
                "J_reference": float(np.mean(costs[s]["reference"])),
                "saving": head["per_scenario"][s],
                "policy_trips": int(np.sum(costs[s]["policy_trips"])),
                "reference_trips": int(np.sum(costs[s]["reference_trips"])),
                "room": recorded.get("room_by_scenario", {}).get(
                    s, charter.NOT_MEASURED
                ),
            }
        )
    frozen = reference.load(name)
    out = {
        "task": name,
        "seeds": list(seeds),
        **head,
        "scenarios": table,
        "trip_split": trip_split(costs, weights),
        # Every episode read, per scenario: costs, trips and, where measured,
        # travel and reversals, per seed (per run and seed for a list), so a
        # record can recompute the interval and check for chatter.
        "episodes": {
            s: {k: np.asarray(v).tolist() for k, v in row.items()}
            for s, row in costs.items()
        },
        "lines": recorded,
        "reference": {"rung": ref.rung, "exits": frozen.get("exits")},
        "read_state": any(
            isinstance(p, FullState) for runs in by_scenario.values() for p in runs
        ),
    }
    if protocol and BASELOAD in weights:
        follow = [s for s in weights if s != BASELOAD]
        out["days"] = {
            "baseload": _part(costs, [BASELOAD], weights, tie),
            "load_follow": _part(costs, follow, weights, tie),
        }
    return out
