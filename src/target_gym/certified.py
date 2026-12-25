"""Certified values: a policy's expected score on a scored task, with its error.

``value(task, policy)`` is the expectation of the per-seed cost ``tg.score``
averages: each scenario at the reference's parameters, read over the task's
scored window with its edge charge, the reactor on its 7-day runs, and the
scenarios weighted by their share of operating time. It comes with a standard
error, so it is a ground truth to check a learned critic or an off-policy
estimate against, to the precision asked for.

Two estimators, both unbiased:

- ``"mc"``: independent episodes, each on a fresh seed, run exactly as
  ``tg.score`` runs a seed. With ``seeds``, it runs those seeds, so on a v1
  record's seeds it gives the record's numbers.
- ``"rqmc"``: the reset's draws (initial state, the world a stream draws at
  reset) read scrambled Sobol points through :func:`scripted_draws`, while
  each step's draws stay on the episode's own key. Its error comes from
  independent replicates. Where the reset carries most of the variance it
  needs far fewer episodes.

``method="auto"`` takes the one measured better for the task.
``gap(task, policy, plant)`` is the sim-to-real gap: the value on a hidden
plant less the value on the design model, paired seed for seed on common
random numbers, so its error is far smaller than either value's.

Not hashed into any fingerprint (``provenance``): it measures, it changes no
task.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

#: The estimator measured best per task and scenario on tg.score's own cost
#: (scripts/certified_compare.py, certified_anti_compare.py). wind_turbine's
#: expected cost is set by rare trip cascades that RQMC's few replicates can
#: miss, so it is reported on its record's seeds. glass_furnace stays on MC:
#: RQMC's scripted reset breaks a held reading, and glass holds its batch line
#: between 30 min samples and its gas chromatograph's heating value between
#: 4 min results.
AUTO = {
    "wind_turbine": "seed_set",
    "cstr": "rqmc",
    "reactor": "rqmc",
    "hvac": "rqmc+kl",
    "distillation": {"normal": "rqmc+anti", "*": "rqmc"},
    "glass_furnace": "mc",
    "overhead_crane": "rqmc",
    "plane3d_racetrack": "rqmc",
    "plane3d_heading": "rqmc",
    "plane3d_circle": "rqmc",
    "plane3d_figure8": "rqmc",
    "plane": {
        "calm": "rqmc",
        "severe_zone": "rqmc",
        "wave_headwind_loss": "rqmc",
        "*": "rqmc+anti",
    },
    "plane_energy": "rqmc+anti",
    "plane_sine": "rqmc",
    "patrol": "rqmc",
    "patrol_range_bearing": "rqmc",
    # The reset holds a third of the variance at most (values_at on 128 reset
    # states, 2026-12-07), so RQMC gains 1.3x at best; MC reaches 1 % in 50.
    "cement_kiln": "mc",
    # unstable_cstr (bob, 2026-12-07): RQMC is worth 1.8 to 4.5 MC rollouts on
    # its events; its normal day cost nothing in 1 024 episodes either way.
    # Antithetic pairs 0.6 to 2.5x, inside 8 replicates' noise: not used.
    "unstable_cstr": "rqmc",
    # ph_neutralization (bob, 2026-12-07): RQMC is worth 1.2 to 2.9 MC rollouts;
    # antithetic pairs over it 7.1x on normal days, 12.3x on bad days (the
    # probes' noise cancels in a pair) and 1.8x on buffer loss.
    "ph_neutralization": "rqmc+anti",
    # compressor_surge (bob, 2026-12-07): RQMC is worth 9.7 to 90 MC rollouts;
    # antithetic pairs over it 4.7x on normal days, 1.2x on slow approaches
    # and 0.18x on fast ones.
    "compressor_surge": {"normal": "rqmc+anti", "*": "rqmc"},
    # An episode is fixed by its reset (the readings' noise is keyed there), and
    # RQMC beats MC 1.7x; mirrored pairs lose (0.7x) (2026-12-07).
    "four_tank": "rqmc",
    # No step noise: an episode is fixed by its reset. RQMC beats MC 12 to 210x
    # on the costed scenarios; normal and low-load days cost exactly 0.
    "boiler_drum": "rqmc",
    # RQMC beats MC 2.7 to 38x; mirrored pairs gain 4.8 and 21x more on the
    # price days and lose on the others (2026-12-07).
    "battery": {"price spike": "rqmc+anti", "negative price": "rqmc+anti", "*": "rqmc"},
}
#: Seeds the evaluator draws start here, clear of the scoring (200 to 209) and
#: validation (300 to 349) seeds and of every record's.
FIRST_SEED = 10_000_000
#: The most dimensions scipy's Sobol sequence has; draws past it are MC.
SOBOL_MAX_DIM = 21_201


class Value(NamedTuple):
    """An estimate and its standard error. ``scenarios`` maps each scenario to
    its own ``Value`` when the estimate is a suite's. On a seed set, ``se`` is 0
    and ``sample_se`` is what it would carry as an estimate of the expectation.
    ``trip_rate`` is the share of episodes with at least one trip (on a gap,
    the plant's), None where nothing reports trips."""

    mean: float
    se: float
    episodes: int
    method: str
    scenarios: dict | None = None
    trip_rate: float | None = None
    sample_se: float | None = None


class Plant(NamedTuple):
    """Where a policy runs instead of the design model: ``env``, and ``apply``,
    which turns any design params (a scenario's, the reference's, the
    stream's) into the plant's. ``target_gym.transfer`` builds them."""

    env: Any
    apply: Callable


# --- the estimator ---------------------------------------------------------------


def _seeds(seed: int, start: int, n: int) -> list[int]:
    base = FIRST_SEED + 100_000 * int(seed) + int(start)
    return list(range(base, base + n))


def _points(dim: int, n: int, seed: int, replicate: int) -> np.ndarray:
    from scipy.stats import qmc

    rng = np.random.default_rng([int(seed), int(replicate)])
    k = min(dim, SOBOL_MAX_DIM)
    u = qmc.Sobol(k, scramble=True, seed=rng).random(n)
    if dim > k:
        u = np.concatenate([u, rng.random((n, dim - k))], axis=1)
    return u


def _draw(dim: int, method: str, episodes: int, replicates: int, seed: int):
    """``(u, seeds)``: the points (None when ``dim`` is 0) and one fresh seed per
    episode, for ``method``."""
    if method == "mc":
        rng = np.random.default_rng([int(seed), 0])
        u = rng.random((episodes, dim)) if dim else None
        return u, _seeds(seed, 0, episodes)
    if method != "rqmc":
        raise ValueError(f"method {method!r}: 'mc', 'rqmc' or 'auto'")
    n, rest = divmod(int(episodes), int(replicates))
    if rest or n < 2 or n & (n - 1):
        raise ValueError(
            f"{episodes} episodes do not split into {replicates} nets of 2^k"
        )
    u = np.concatenate([_points(dim, n, seed, r) for r in range(replicates)])
    return (u if dim else None), _seeds(seed, 0, n * replicates)


def _estimate(costs, tripped, method: str, replicates: int) -> Value:
    c = np.asarray(costs, float)
    rate = None if tripped is None else float(np.mean(np.asarray(tripped) > 0))
    if method == "mc":
        se = float(c.std(ddof=1) / np.sqrt(c.size)) if c.size > 1 else float("nan")
        return Value(float(c.mean()), se, c.size, "mc", trip_rate=rate)
    means = c.reshape(replicates, -1).mean(axis=1)
    se = float(means.std(ddof=1) / np.sqrt(replicates))
    return Value(float(means.mean()), se, c.size, method, trip_rate=rate)


def integrate(
    f: Callable,
    dim: int,
    method: str = "rqmc",
    episodes: int = 1024,
    replicates: int = 8,
    seed: int = 0,
) -> Value:
    """The mean of ``f(u, seeds)`` over ``u`` in ``[0, 1)^dim``, with its
    standard error. ``f`` takes ``u`` of shape ``(n, dim)`` (None when ``dim``
    is 0) and one fresh seed per row, and returns the ``n`` episode costs, or
    ``(costs, tripped)`` with one flag per episode for the trip rate.

    ``"mc"`` draws independent points, ``se`` the sample deviation over
    ``sqrt(n)``. ``"rqmc"`` draws ``replicates`` independently scrambled Sobol
    nets of ``episodes / replicates`` points each, a power of two, ``se`` the
    deviation of their means over ``sqrt(replicates)``. Every row is run in
    one call of ``f``."""
    out = f(*_draw(dim, method, episodes, replicates, seed))
    costs, tripped = out if isinstance(out, tuple) else (out, None)
    return _estimate(costs, tripped, method, replicates)


# --- scripted draws --------------------------------------------------------------

_DRAWS = ("uniform", "normal", "truncated_normal", "randint", "bernoulli")


def _open(v):
    """``v`` kept off 0 and 1, where the normal's inverse is infinite."""
    return jnp.clip(v, 1e-7, 1.0 - 1e-7)


@contextlib.contextmanager
def scripted_draws(u, log=None, inline=False, raw=None):
    """Within the block, ``jax.random``'s draws read ``u`` (uniforms in (0, 1))
    in call order, keys ignored: a uniform as ``minval + (maxval - minval) u``,
    a normal by the inverse normal CDF, a truncated normal by its inverse CDF,
    ``randint`` as the floor of the uniform, ``bernoulli`` as ``u < p``.
    ``log`` collects each draw's kind, size, start and range. Draws that JAX
    makes internally (``exponential``, ``choice``, ...) stay on their keys.
    ``raw`` (booleans like ``u``) marks entries that already are standard normal
    values, which a normal draw returns as they are.

    Compiled helpers would replay draws baked into an earlier trace, so by
    default the compiled caches are cleared on entry and on exit. ``inline``
    turns jit off inside the block instead, so helpers are traced inline and no
    cache, the caller's included, is touched."""
    from jax.scipy.special import ndtr, ndtri

    u, pos = jnp.asarray(u), [0]
    flags = jnp.zeros(u.shape, bool) if raw is None else jnp.asarray(raw)
    original = {name: getattr(jax.random, name) for name in _DRAWS}

    def take(kind, shape, **info):
        shape = tuple(int(s) for s in shape)
        size = int(np.prod(shape)) if shape else 1
        if pos[0] + size > u.shape[-1]:
            raise ValueError(f"the script holds {u.shape[-1]} draws, more are needed")
        if log is not None:
            log.append({"kind": kind, "size": size, "start": pos[0], **info})
        v = u[pos[0] : pos[0] + size].reshape(shape)
        pos[0] += size
        return v

    def uniform(key, shape=(), dtype=jnp.float32, minval=0.0, maxval=1.0):
        shape = jnp.broadcast_shapes(tuple(shape), jnp.shape(minval), jnp.shape(maxval))
        v = take("uniform", shape, minval=minval, maxval=maxval)
        return (minval + (maxval - minval) * v).astype(dtype)

    def normal(key, shape=(), dtype=jnp.float32):
        start = pos[0]
        v = take("normal", shape)
        size = int(np.prod(jnp.shape(v))) if jnp.shape(v) else 1
        flag = flags[start : start + size].reshape(jnp.shape(v))
        return jnp.where(flag, v, ndtri(_open(v))).astype(dtype)

    def truncated_normal(key, lower, upper, shape=None, dtype=jnp.float32):
        if shape is None:
            shape = jnp.broadcast_shapes(jnp.shape(lower), jnp.shape(upper))
        lo, hi = ndtr(lower), ndtr(upper)
        v = take("truncated_normal", shape)
        return ndtri(_open(lo + v * (hi - lo))).astype(dtype)

    def randint(key, shape, minval, maxval, dtype=jnp.int32):
        shape = jnp.broadcast_shapes(tuple(shape), jnp.shape(minval), jnp.shape(maxval))
        v = take("randint", shape, minval=minval, maxval=maxval)
        x = jnp.floor(minval + (maxval - minval) * v)
        return jnp.clip(x, minval, jnp.asarray(maxval) - 1).astype(dtype)

    def bernoulli(key, p=0.5, shape=None):
        shape = jnp.shape(p) if shape is None else shape
        return take("bernoulli", shape, p=p) < p

    for name, fn in zip(
        _DRAWS, (uniform, normal, truncated_normal, randint, bernoulli)
    ):
        setattr(jax.random, name, fn)
    if not inline:
        jax.clear_caches()
    try:
        if inline:
            with jax.disable_jit():
                yield
        else:
            yield
    finally:
        for name, fn in original.items():
            setattr(jax.random, name, fn)
        if not inline:
            jax.clear_caches()


@contextlib.contextmanager
def mirrored():
    """Within the block, every normal draw is its antithetic twin: ``-x``, and a
    truncated normal ``Phi^-1(Phi(a) + Phi(b) - Phi(x))``, the same law. Other
    draws keep their values. Jit is off inside."""
    from jax.scipy.special import ndtr, ndtri

    original = {n: getattr(jax.random, n) for n in ("normal", "truncated_normal")}

    def normal(key, shape=(), dtype=jnp.float32, **kw):
        return -original["normal"](key, shape, dtype, **kw)

    def truncated_normal(key, lower, upper, shape=None, dtype=jnp.float32, **kw):
        x = original["truncated_normal"](key, lower, upper, shape, dtype, **kw)
        v = ndtr(jnp.asarray(lower)) + ndtr(jnp.asarray(upper)) - ndtr(x)
        return jnp.clip(ndtri(_open(v)), lower, upper).astype(dtype)

    jax.random.normal, jax.random.truncated_normal = normal, truncated_normal
    try:
        with jax.disable_jit():
            yield
    finally:
        for name, fn in original.items():
            setattr(jax.random, name, fn)


def scripted_reset(env):
    """``reset(u, key, params)``: ``env.reset_env`` with its draws read from
    ``u``; draws ``scripted_draws`` does not script stay on ``key``. The
    observation is read after the script, from the state, as every step reads
    it."""

    def reset(u, key, params):
        with scripted_draws(u, inline=True):
            _, state = env.reset_env(key, params)
        return env.get_obs(state, params), state

    return reset


def _inert(d) -> bool:
    """A draw that cannot vary: a zero-width uniform or a one-integer randint."""
    try:
        lo, hi = np.asarray(d["minval"], float), np.asarray(d["maxval"], float)
    except (KeyError, TypeError, jax.errors.ConcretizationTypeError):
        return False
    return bool(np.all(hi - lo <= (1 if d["kind"] == "randint" else 0)))


def reset_draws(env, params) -> list[dict]:
    """The draws ``env.reset_env`` makes, in order, each marked ``inert`` when
    it cannot vary."""
    room = 4096
    while True:
        log: list = []
        try:
            with scripted_draws(jnp.full(room, 0.5), log, inline=True):
                env.reset_env(jax.random.PRNGKey(0), params)
        except ValueError as e:
            if "more are needed" not in str(e) or room >= 1 << 22:
                raise
            room *= 4
            continue
        for d in log:
            d["inert"] = _inert(d)
        return log


# --- a task's episodes -----------------------------------------------------------


def _compiled(policy):
    from target_gym.api import FullState
    from target_gym.scorecard import _form

    inner = policy.policy if isinstance(policy, FullState) else None
    if all(callable(getattr(inner, m, None)) for m in ("reset", "step", "start")):
        return inner  # reads the state once, at the reset: runs compiled
    form, policy = _form(policy, True)
    if form != "compiled":
        raise TypeError(
            "certified values run the policy compiled, every episode at once: give "
            "it as policy(obs) -> action, in the experts' form (reset, step), or "
            "as a FullState whose policy reads the state only at the reset (start)"
        )
    return policy


def _host(policy) -> bool:
    """Whether ``tg.score`` runs ``policy`` on the host, one episode at a time
    (a ``FullState`` reading the state only at the reset runs compiled)."""
    from target_gym.api import FullState
    from target_gym.scorecard import _form

    inner = policy.policy if isinstance(policy, FullState) else None
    if all(callable(getattr(inner, m, None)) for m in ("reset", "step", "start")):
        return False
    return _form(policy, True)[0] == "host"


def _host_method(task, method, scenario):
    """A host policy's method: no scripted draws, so ``"mc"`` or
    ``"seed_set"``; under ``"auto"`` the task's if it is one of them."""
    picked = _method(task, method, scenario)
    if picked in ("mc", "seed_set"):
        return picked
    if method == "auto":
        return "mc"
    raise ValueError(
        f"a policy run on the host takes 'mc' or 'seed_set', not {method!r}: "
        "the other methods script the draws inside a compiled rollout"
    )


def _host_runs(task, scenario, policy, plant, seeds):
    """Each seed's cost and trip for a host ``policy``, as ``tg.score`` runs
    it, on the design model or ``plant``."""
    from target_gym import scorecard, scoring_runs
    from target_gym.api import make_reference
    from target_gym.registry import get

    spec, env = get(task), None if plant is None else plant.env
    if task in scoring_runs.PROTOCOLS:
        params = spec.make_test_params()
        params = params if plant is None else plant.apply(params)
        out = scorecard.host_run(task, scenario, policy, seeds, params, env)
        return np.asarray(out["costs"], float), np.asarray(out["trips"]) > 0
    params = make_reference(task).params(scenario)
    params = params if plant is None else plant.apply(params)
    runs = [scorecard.host_episode(spec, params, policy, s, env=env) for s in seeds]
    return (
        np.asarray([r["cost"] for r in runs], float),
        np.asarray([r["trip"] for r in runs]) > 0,
    )


def _host_seeds(task, method, episodes, replicates, seed, seeds):
    if method == "seed_set":
        return list(seed_set(task))
    if seeds is not None:
        return [int(s) for s in seeds]
    return list(_draw(0, "mc", episodes, replicates, seed)[1])


def _episodes(task, scenario, policy, plant):
    """``(run, draws)`` for one scenario: ``run(u, seeds)`` gives each seed's
    cost as ``tg.score`` reads it, the reset scripted by ``u``'s rows (full
    width, inert draws at 0.5) unless ``u`` is None; ``draws()`` lists the
    reset's draws."""
    from target_gym import scorecard, scoring_runs
    from target_gym.api import make_reference
    from target_gym.registry import get

    spec = get(task)
    env = None if plant is None else plant.env
    if task in scoring_runs.PROTOCOLS:
        params = spec.make_test_params()
        params = params if plant is None else plant.apply(params)

        def run(u, seeds):
            out = scoring_runs.run_functional(
                task, scenario, policy.step, policy.reset(), seeds, params=params,
                start=getattr(policy, "start", None), env=env, uniforms=u,
            )  # fmt: skip
            return np.asarray(out["costs"], float), np.asarray(out["trips"]) > 0

        def draws():
            stream, p = scoring_runs.stream(task, scenario, params=params, env=env)
            return reset_draws(stream, p)

        return run, draws
    params = make_reference(task).params(scenario)
    params = params if plant is None else plant.apply(params)

    def run(u, seeds):
        out = scorecard.rollouts(spec, params, policy, seeds, env=env, uniforms=u)
        return scorecard.episode_costs(spec, out), np.any(out["tripped"], axis=1)

    return run, lambda: reset_draws(spec.make_env() if env is None else env, params)


def _scripted(run, draws):
    """``run`` with RQMC's points on the live draws only, the inert at 0.5."""
    log = draws()
    width = sum(d["size"] for d in log)
    live = [d["start"] + k for d in log if not d["inert"] for k in range(d["size"])]

    def f(u, seeds):
        full = np.full((len(seeds), width), 0.5, np.float32)
        full[:, live] = u
        return run(jnp.asarray(full), seeds)

    return f, len(live)


def weights(task: str) -> dict[str, float]:
    """Each scenario of scored task ``task`` with its share of operating time,
    as ``tg.score`` weights it (the reactor's folded runs included)."""
    from target_gym import scenarios, scoring_runs
    from target_gym.registry import get

    if task in scoring_runs.PROTOCOLS:
        return scoring_runs.weights(task)
    return scenarios.weights(get(task))


def _suite(values: dict, weights: dict, method: str) -> Value:
    mean = sum(weights[s] * v.mean for s, v in values.items())
    se = float(np.sqrt(sum((weights[s] * v.se) ** 2 for s, v in values.items())))
    episodes = sum(v.episodes for v in values.values())
    rates = [v.trip_rate for v in values.values()]
    rate = (
        None
        if None in rates
        else sum(weights[s] * v.trip_rate for s, v in values.items())
    )
    sample = None
    if all(v.sample_se is not None for v in values.values()):
        sample = float(
            np.sqrt(sum((weights[s] * v.sample_se) ** 2 for s, v in values.items()))
        )
    return Value(float(mean), se, episodes, method, values, rate, sample)


def _of(policy, scenario):
    """``policy``, or its entry for ``scenario`` when it is a mapping."""
    if isinstance(policy, dict):
        if scenario not in policy:
            raise KeyError(f"the policy mapping has no {scenario!r}")
        return policy[scenario]
    return policy


def _only(out, scenario):
    """A one-plant evaluation's plant value in ``scenario``."""
    return out["plants"][0]["value"].scenarios[scenario]


def _method(task, method, scenario=None):
    """``method``, or under ``"auto"`` the task's (and scenario's) measured best:
    an ``AUTO`` entry is a method, or a mapping from scenario to method with
    ``"*"`` for the others."""
    if method != "auto":
        return method
    pick = AUTO.get(task, "mc")
    if isinstance(pick, dict):
        return pick.get(scenario, pick["*"]) if scenario is not None else "auto"
    return pick


def seed_set(task: str) -> tuple[int, ...]:
    """The published seeds ``method="seed_set"`` runs: the task's v1 record's
    scoring seeds, else the charter's (200 to 209)."""
    import json
    import pathlib

    from target_gym import charter

    path = pathlib.Path(__file__).parent / "data" / "v1_records" / f"{task}.json"
    if path.is_file():
        return tuple(int(x) for x in json.loads(path.read_text())["seeds"])
    return tuple(charter.ANCHOR_SEEDS)


def _on_seeds(c, t) -> Value:
    """A value exact on its seeds: se 0, the spread across them as sample_se."""
    c = np.asarray(c, float)
    spread = float(c.std(ddof=1) / np.sqrt(c.size)) if c.size > 1 else 0.0
    rate = float(np.mean(np.asarray(t) > 0))
    return Value(
        float(c.mean()), 0.0, c.size, "seed_set", trip_rate=rate, sample_se=spread
    )


def _mode(method):
    """``(points, antithetic, kl)`` of a method name such as ``"rqmc+kl"``."""
    parts = method.split("+")
    if parts[0] not in ("mc", "rqmc") or not set(parts[1:]) <= {"anti", "kl"}:
        raise ValueError(f"method {method!r}: mc or rqmc, with +anti or +kl")
    return parts[0], "anti" in parts, "kl" in parts


class Episodes(NamedTuple):
    """One scenario's episodes as :func:`sample` ran them: each one's cost and
    whether it tripped, in the order of its points, with what :func:`estimate`
    needs. ``draws`` is the reset's draw signature (kind and size of each),
    which two runs must share to be paired."""

    costs: np.ndarray
    tripped: np.ndarray
    method: str
    replicates: int
    seed: int
    draws: tuple


def sample(
    task: str,
    policy,
    scenario: str,
    *,
    plant: Plant | None = None,
    method: str = "auto",
    episodes: int = 1024,
    replicates: int = 8,
    seed: int = 0,
) -> Episodes:
    """``policy``'s episodes in one ``scenario`` of ``task``, on the design
    model or ``plant``. Two calls with the same ``method``, ``episodes``,
    ``replicates`` and ``seed`` run the same points and seeds, so a plant's
    episodes pair with the design's (:func:`paired`), and one design run serves
    every plant."""
    method = _method(task, method, scenario)
    if "+" in method:
        raise ValueError(f"sample runs mc, rqmc or seed_set, not {method!r}")
    policy = _compiled(policy)
    run, draws = _episodes(task, scenario, policy, plant)
    if method == "seed_set":  # the record's seeds, exact for those episodes
        c, t = run(None, list(seed_set(task)))
        return Episodes(np.asarray(c, float), np.asarray(t), method, 1, 0, ())
    if method == "mc":
        u, seeds = _draw(0, "mc", episodes, replicates, seed)
        c, t = run(None, seeds)
        return Episodes(np.asarray(c, float), np.asarray(t), "mc", replicates, seed, ())
    log = draws()
    f, dim = _scripted(run, lambda: log)
    c, t = f(*_draw(dim, method, episodes, replicates, seed))
    sign = tuple((d["kind"], d["size"]) for d in log)
    return Episodes(np.asarray(c, float), np.asarray(t), method, replicates, seed, sign)


def estimate(e: Episodes) -> Value:
    """The value and its standard error from :func:`sample`."""
    if e.method == "seed_set":
        return _on_seeds(e.costs, e.tripped)
    return _estimate(e.costs, e.tripped, e.method, e.replicates)


def paired(hidden: Episodes, design: Episodes) -> Value:
    """The gap ``hidden - design`` from two runs of :func:`sample` on the same
    points, its error that of the difference; the trip rate is the plant's."""
    same = ("method", "replicates", "seed", "draws")
    if any(getattr(hidden, k) != getattr(design, k) for k in same) or (
        hidden.costs.shape != design.costs.shape
    ):
        raise ValueError("the two runs are not on the same points and draws")
    if hidden.method == "seed_set":
        return _on_seeds(hidden.costs - design.costs, hidden.tripped)
    return _estimate(
        hidden.costs - design.costs, hidden.tripped, hidden.method, hidden.replicates
    )


def suite(task: str, values: dict) -> Value:
    """One ``Value`` per scenario of ``task`` combined over its suite, weighted
    by operating time, the errors as independent ones."""
    shares = weights(task)
    if set(values) != set(shares):
        raise KeyError(f"{task}'s suite is {sorted(shares)}")
    return _suite(values, shares, next(iter(values.values())).method)


def value(
    task: str,
    policy,
    scenario: str | None = None,
    *,
    plant: Plant | None = None,
    method: str = "auto",
    episodes: int = 1024,
    replicates: int = 8,
    seed: int = 0,
    seeds=None,
) -> Value:
    """The expected cost per step ``tg.score`` reads for ``policy`` on scored
    task ``task``, with its standard error: in ``scenario``, or over the suite
    weighted by operating time (``scenarios`` then holds each). A mapping
    gives each scenario its own policy, as ``tg.score`` takes one. ``plant``
    runs it on a hidden plant instead of the design model. ``episodes`` per
    scenario; ``seeds``, with ``"mc"``, runs exactly those. A policy run on the
    host takes ``"mc"`` or ``"seed_set"``, one episode at a time."""
    if scenario is None:
        values = {
            s: value(task, _of(policy, s), s, plant=plant, method=method,
                     episodes=episodes, replicates=replicates, seed=seed, seeds=seeds)
            for s in weights(task)
        }  # fmt: skip
        return suite(task, values)
    if _host(_of(policy, scenario)):
        method = _host_method(task, method, scenario)
        ss = _host_seeds(task, method, episodes, replicates, seed, seeds)
        c, t = _host_runs(task, scenario, _of(policy, scenario), plant, ss)
        return _on_seeds(c, t) if method == "seed_set" else _estimate(c, t, "mc", 1)
    method = _method(task, method, scenario)
    if method == "seed_set":
        run, _ = _episodes(task, scenario, _compiled(_of(policy, scenario)), plant)
        return _on_seeds(*run(None, list(seed_set(task))))
    if "+" in method:  # antithetic pairs or KL order: the compiled evaluator
        out = Evaluator(
            task, _of(policy, scenario), None, scenarios=[scenario],
            plants=[] if plant is None else [plant], method=method,
            episodes=episodes, replicates=replicates,
        )(None, seed=seed)  # fmt: skip
        return out["scenarios"][scenario] if plant is None else _only(out, scenario)
    if seeds is not None:
        if method != "mc":
            raise ValueError("seeds are run by 'mc' only")
        run, _ = _episodes(task, scenario, _compiled(_of(policy, scenario)), plant)
        c, t = run(None, [int(s) for s in seeds])
        return _estimate(c, t, "mc", replicates)
    e = sample(
        task, _of(policy, scenario), scenario, plant=plant, method=method,
        episodes=episodes, replicates=replicates, seed=seed,
    )  # fmt: skip
    return estimate(e)


def gap(
    task: str,
    policy,
    plant: Plant,
    scenario: str | None = None,
    *,
    method: str = "auto",
    episodes: int = 1024,
    replicates: int = 8,
    seed: int = 0,
) -> Value:
    """The sim-to-real gap: ``policy``'s value on ``plant`` less its value on
    the design model, each seed's episode on both (common random numbers), so
    the error is that of the difference. Over the suite when ``scenario`` is
    None. A plant whose reset makes other draws than the design's breaks the
    pairing and is refused under RQMC. A policy run on the host takes ``"mc"``
    or ``"seed_set"``, one episode at a time on each."""
    if scenario is None:
        values = {
            s: gap(task, _of(policy, s), plant, s, method=method, episodes=episodes,
                   replicates=replicates, seed=seed)
            for s in weights(task)
        }  # fmt: skip
        return suite(task, values)
    if _host(_of(policy, scenario)):
        method = _host_method(task, method, scenario)
        ss = _host_seeds(task, method, episodes, replicates, seed, None)
        h, t = _host_runs(task, scenario, _of(policy, scenario), plant, ss)
        d, _ = _host_runs(task, scenario, _of(policy, scenario), None, ss)
        diff = h - d
        return (
            _on_seeds(diff, t) if method == "seed_set" else _estimate(diff, t, "mc", 1)
        )
    method = _method(task, method, scenario)
    if method == "seed_set":
        pol = _compiled(_of(policy, scenario))
        seeds = list(seed_set(task))
        h, t = _episodes(task, scenario, pol, plant)[0](None, seeds)
        d, _ = _episodes(task, scenario, pol, None)[0](None, seeds)
        return _on_seeds(np.asarray(h) - np.asarray(d), t)
    if "+" in method:  # antithetic pairs or KL order: the compiled evaluator
        out = Evaluator(
            task, _of(policy, scenario), None, scenarios=[scenario], plants=[plant],
            method=method, episodes=episodes, replicates=replicates,
        )(None, seed=seed)  # fmt: skip
        return out["plants"][0]["gap"].scenarios[scenario]
    kw = dict(method=method, episodes=episodes, replicates=replicates, seed=seed)
    run = sample
    pol = _of(policy, scenario)
    return paired(
        run(task, pol, scenario, plant=plant, **kw), run(task, pol, scenario, **kw)
    )


# --- the value of a state --------------------------------------------------------


def _to_go(task, scenario, plant):
    """``(env, params, a, b, steps, stock, credit, keyed)`` for a scenario's
    remaining cost: the scored window ``[a, b)``, the episode's steps, the stock
    function of the edge charge (None without one), whether a gain is credited,
    and whether steps take a key (not on a stream)."""
    from target_gym import evaluation, scoring_runs
    from target_gym.api import make_reference
    from target_gym.registry import get

    spec, env = get(task), None if plant is None else plant.env
    if task in scoring_runs.PROTOCOLS:
        params = spec.make_test_params()
        params = params if plant is None else plant.apply(params)
        s, p = scoring_runs.stream(task, scenario, params=params, env=env)
        T, value = scoring_runs.scored_steps(task), scoring_runs._value(task, s)
        return s, p, 0, T, T, value, scoring_runs.PROTOCOLS[task].edge_credit, False
    params = make_reference(task).params(scenario)
    params = params if plant is None else plant.apply(params)
    env = spec.make_env() if env is None else env
    T = int(params.max_steps_in_episode)
    w, ev = evaluation.scored_window(spec, T), evaluation.of(spec)
    stock = None if ev.edge_charge is None else getattr(env, ev.edge_charge)
    return env, params, w.start, w.stop, T, stock, ev.edge_credit, True


def _replay(task, policy, state, obs, t, scenario, memory, plant, seed, start_value):
    """``value_at`` on seed ``seed``'s own step keys (``benchmark.episode_keys``)."""
    from target_gym.benchmark import episode_keys

    pol = _compiled(policy)
    env, params, a, b, T, stock, credit, keyed = _to_go(task, scenario, plant)
    if not 0 <= t <= T:
        raise ValueError(f"t must lie in [0, {T}]")
    table = episode_keys(jax.random.PRNGKey(int(seed)), 1, T)[1][:, 0]
    mem = pol.reset() if memory is None else memory
    before = jnp.float32(0.0)
    if stock is not None:
        before = stock(state, params) if start_value is None else start_value

    def body(c, k):
        ob, st, mem, cost, ahead, tripped = c
        action, mem = pol.step(mem, ob)
        ob, st, r, _, info = env.step_env(
            table[k] if keyed else None, st, action, params
        )
        cost = cost + jnp.where((k >= a) & (k < b), -r, 0.0)
        if stock is not None:
            ahead = jnp.where(k == a - 1, stock(st, params), ahead)
        trip = info.get("tripped", False) if isinstance(info, dict) else False
        return (ob, st, mem, cost, ahead, tripped | trip), None

    init = (obs, state, mem, jnp.float32(0.0), jnp.float32(before), jnp.bool_(False))
    run = jax.jit(lambda init: jax.lax.scan(body, init, jnp.arange(t, T))[0])
    _, last, _, cost, ahead, tripped = run(init)
    charge = 0.0
    if stock is not None and t < b:
        lost = (ahead if t <= a - 1 else jnp.float32(before)) - stock(last, params)
        charge = float(lost if credit else jnp.maximum(lost, 0.0))
    v = (float(cost) + charge) / (b - a)
    return Value(v, 0.0, 1, "seed_set", trip_rate=float(tripped), sample_se=None)


class StateEvaluator:
    """State values compiled once (``value_at``'s quantity), for critic checks
    and oracle targets beside training.

    Built for a task, a policy and its weights' shape (``theta``, None for a
    fixed controller; ``certified.Policy`` for one with weights), a scenario,
    a batch size of ``states`` and a first step ``t_min``. A call,
    ``sev(theta, states, obs, t, memory=None, seed=0)``, compiles nothing. With
    ``population=P``, ``theta`` carries P members, each run on every state.
    Returns ``(mean, se, trip_rate)`` arrays of shape ``(S,)``, or ``(P, S)``."""

    def __init__(
        self,
        task: str,
        policy,
        theta,
        scenario: str,
        states,
        obs,
        *,
        t_min: int = 0,
        memory=None,
        plant: Plant | None = None,
        episodes: int = 64,
        population: int | None = None,
    ):
        pol = self.policy = _as_policy(policy)
        env, params, a, b, T, stock, credit, keyed = _to_go(task, scenario, plant)
        self.T, self.t_min, self.episodes = T, int(t_min), episodes
        self.stock, self.params, self.population = stock, params, population
        if not 0 <= self.t_min <= T:
            raise ValueError(f"t_min must lie in [0, {T}]")
        H = max(T - self.t_min, 1)

        def one(theta, state, ob, mem, t0, before, key):
            def body(c, j):
                ob, state, mem, cost, ahead, tripped = c
                k = t0 + j
                live = k < T
                action, mem_n = pol.step(theta, mem, ob)
                key_k = jax.random.fold_in(key, k) if keyed else None
                ob_n, state_n, r, _, info = env.step_env(key_k, state, action, params)

                def keep(new, old):
                    return jnp.where(live, new, old)

                ob_n = keep(ob_n, ob)
                state_n = jax.tree.map(keep, state_n, state)
                mem_n = jax.tree.map(keep, mem_n, mem)
                cost = cost + jnp.where(live & (k >= a) & (k < b), -r, 0.0)
                if stock is not None:  # the store after the step before the window
                    at = live & (k == a - 1)
                    ahead = jnp.where(at, stock(state_n, params), ahead)
                trip = info.get("tripped", False) if isinstance(info, dict) else False
                tripped = tripped | (live & jnp.asarray(trip, bool))
                return (ob_n, state_n, mem_n, cost, ahead, tripped), None

            init = (ob, state, mem, jnp.float32(0.0), before, jnp.bool_(False))
            out, _ = jax.lax.scan(body, init, jnp.arange(H))
            last_obs, last, last_memory, cost, ahead, tripped = out
            charge = jnp.float32(0.0)
            if stock is not None:
                # Before the window the store at its start still lies ahead.
                lost = jnp.where(t0 <= a - 1, ahead, before) - stock(last, params)
                lost = lost if credit else jnp.maximum(lost, 0.0)
                charge = jnp.where(t0 < b, lost, 0.0)
            return (cost + charge) / (b - a), tripped

        run = jax.vmap(one, in_axes=(None, None, None, None, None, None, 0))
        run = jax.vmap(run, in_axes=(None, 0, 0, 0, 0, 0, 0))
        if population is not None:
            run = jax.vmap(run, in_axes=(0, None, None, 0, None, None, None))
        n = int(jax.tree.leaves(states)[0].shape[0])
        self.n = n
        mem = self._memory(theta, memory)
        t = jnp.full((n,), self.t_min, jnp.int32)
        start = jnp.zeros(n, jnp.float32)
        keys = jnp.zeros((n, episodes, 2), jnp.uint32)
        self.compiled = (
            jax.jit(run).lower(theta, states, obs, mem, t, start, keys).compile()
        )

    def _memory(self, theta, memory):
        """Each state's memory, per member under a population."""
        n, pol = self.n, self.policy
        if memory is not None:
            if self.population is None:
                return memory
            return jax.tree.map(lambda m: jnp.stack([m] * self.population), memory)
        if self.population is None:
            return jax.tree.map(lambda m: jnp.stack([m] * n), pol.reset(theta))
        per = jax.vmap(pol.reset)(theta)
        return jax.tree.map(lambda m: jnp.repeat(m[:, None], n, axis=1), per)

    def __call__(self, theta, states, obs, t, memory=None, seed=0, start_value=None):
        n, T = self.n, self.T
        t = np.broadcast_to(np.asarray(t, np.int32), (n,))
        if t.min() < self.t_min or t.max() > T:
            raise ValueError(f"t must lie in [{self.t_min}, {T}] for this evaluator")
        if self.stock is not None and start_value is None:
            start_value = jax.vmap(self.stock, in_axes=(0, None))(states, self.params)
        start = np.zeros(n, np.float32) if start_value is None else start_value
        start = np.broadcast_to(np.asarray(start, np.float32), (n,))
        seeds = _seeds(seed, 0, n * self.episodes)
        keys = _keys(seeds).reshape(n, self.episodes, 2)
        mem = self._memory(theta, memory)
        c, tr = self.compiled(theta, states, obs, mem, t, start, keys)
        c, tr = np.asarray(c, float), np.asarray(tr)
        se = (
            c.std(axis=-1, ddof=1) / np.sqrt(c.shape[-1])
            if c.shape[-1] > 1
            else np.zeros(c.shape[:-1])
        )
        return c.mean(axis=-1), se, tr.mean(axis=-1)


def values_at(
    task: str,
    policy,
    states,
    obs,
    t,
    scenario: str,
    *,
    memory=None,
    plant: Plant | None = None,
    episodes: int = 64,
    seed: int = 0,
    start_value=None,
) -> list[Value]:
    """:func:`value_at` for a batch: ``states``, ``obs`` (and ``memory``,
    ``start_value``, ``t`` where given per state) carry a leading axis, run in
    one compiled program. Returns one ``Value`` per state. For repeated calls,
    build a :class:`StateEvaluator` once instead."""
    t_min = int(np.min(np.asarray(t)))
    sev = StateEvaluator(
        task, policy, None, scenario, states, obs, t_min=t_min, memory=memory,
        plant=plant, episodes=episodes,
    )  # fmt: skip
    mean, se, rate = sev(None, states, obs, t, memory, seed, start_value)
    return [
        Value(float(m), float(e), episodes, "mc", trip_rate=float(r))
        for m, e, r in zip(mean, se, rate)
    ]


def value_at(
    task: str,
    policy,
    state,
    obs,
    t,
    scenario: str,
    *,
    memory=None,
    plant: Plant | None = None,
    episodes: int = 64,
    seed: int = 0,
    start_value=None,
    seed_set: int | None = None,
) -> Value:
    """The value of simulator state ``state``, seen as ``obs``, before step
    ``t`` of ``scenario``: the expected remaining scored cost to the window's
    end, plus the remaining edge charge, over the window's length (``value``'s
    units), from ``episodes`` runs on fresh step keys. ``memory`` is the
    policy's carry there (its reset by default). Where the edge charge is not
    credited and ``t`` is past the window's start, ``start_value`` is the store
    at the window's start (by default ``state``'s own). It is the value given
    the whole state, hidden parts included (docs: "The value of a state").

    ``seed_set=i`` replays exactly the rest of seed ``i``'s own episode, as
    ``tg.score`` runs it, for a state taken from that episode: one run, se 0.
    It is that path's remaining cost, not an expectation."""
    if seed_set is not None:
        return _replay(
            task, policy, state, obs, int(t), scenario, memory, plant, seed_set,
            start_value,
        )  # fmt: skip
    batch = jax.tree.map(lambda x: jnp.asarray(x)[None], (state, obs))
    mem = (
        None if memory is None else jax.tree.map(lambda m: jnp.asarray(m)[None], memory)
    )
    sv = None if start_value is None else jnp.asarray(start_value)[None]
    return values_at(
        task, policy, batch[0], batch[1], jnp.asarray(t)[None], scenario,
        memory=mem, plant=plant, episodes=episodes, seed=seed, start_value=sv,
    )[0]  # fmt: skip


# --- KL-ordered slow noise --------------------------------------------------------

#: Per task, the state field of an AR(1) disturbance drawn at reset and driven
#: by one normal innovation per step, which "+kl" rebuilds from its
#: Karhunen-Loeve coordinates.
SLOW_NOISE = {"hvac": "weather_dev"}


@contextlib.contextmanager
def _overriding(position, value):
    """Within the block, normal draw element ``position`` (in call order) is
    ``value``; every other draw stays on its key. Jit is off inside, so a
    plant's jitted helpers are traced inline."""
    original = jax.random.normal
    pos = [0]

    def normal(key, shape=(), dtype=jnp.float32, **kw):
        x = original(key, shape, dtype, **kw)
        size = int(np.prod(shape)) if shape else 1
        at = position - pos[0]
        pos[0] += size
        if 0 <= at < size:
            x = x.reshape(-1).at[at].set(value).reshape(x.shape)
        return x

    jax.random.normal = normal
    try:
        with jax.disable_jit():
            yield
    finally:
        jax.random.normal = original


@functools.lru_cache(maxsize=8)
def ar1_kl_basis(n: int, phi: float):
    """``V sqrt(lambda)`` for a unit-variance stationary AR(1) of ``n`` points
    (correlation ``phi^|i-j|``), modes by decreasing variance."""
    i = np.arange(n)
    lam, V = np.linalg.eigh(phi ** np.abs(i[:, None] - i[None, :]))
    order = np.argsort(lam)[::-1]
    return (V[:, order] * np.sqrt(np.clip(lam[order], 0.0, None))).astype(np.float32)


def _identify(env, params, field):
    """``(reset entry, step entry, phi)`` of ``field``'s AR(1): the reset's and a
    step's normal draw that alone move it, found by nudging one scripted draw
    at a time, and its decay; checked against the AR(1) law."""
    n_r = sum(d["size"] for d in reset_draws(env, params))
    space = env.action_space(params)
    action = (jnp.asarray(space.low) + jnp.asarray(space.high)) / 2.0

    def reset(u, raw):
        with scripted_draws(u, raw=raw, inline=True):
            return env.reset_env(jax.random.PRNGKey(0), params)[1]

    def step(state, row, raw):
        with scripted_draws(row, raw=raw, inline=True):
            return env.step_env(jax.random.PRNGKey(1), state, action, params)[1]

    def f(state):
        return float(np.asarray(getattr(state, field)))

    log: list = []
    with scripted_draws(jnp.full(4096, 0.5), log, inline=True):
        env.step_env(
            jax.random.PRNGKey(1), reset(jnp.full(n_r, 0.5), None), action, params
        )
    n_s = sum(d["size"] for d in log)
    half_r, no_r = jnp.full(n_r, 0.5), jnp.zeros(n_r, bool)
    half_s, no_s = jnp.full(n_s, 0.5), jnp.zeros(n_s, bool)
    base = reset(half_r, no_r)
    mean = f(base)
    e_r = [
        e
        for e in range(n_r)
        if abs(f(reset(half_r.at[e].set(0.8413), no_r)) - mean) > 1e-9
    ]
    after = f(step(base, half_s, no_s))
    e_s = [
        e
        for e in range(n_s)
        if abs(f(step(base, half_s.at[e].set(0.8413), no_s)) - after) > 1e-9
    ]
    if len(e_r) != 1 or len(e_s) != 1:
        raise RuntimeError(f"{field}: no single reset and step draw drive it")
    one = reset(half_r.at[e_r[0]].set(1.0), no_r.at[e_r[0]].set(True))
    sd = f(one) - mean
    decay = step(one, half_s.at[e_s[0]].set(0.0), no_s.at[e_s[0]].set(True))
    phi = (f(decay) - mean) / sd
    kick = f(step(base, half_s.at[e_s[0]].set(1.0), no_s.at[e_s[0]].set(True))) - mean
    if not 0.0 < phi < 1.0 or abs(kick - sd * np.sqrt(1.0 - phi**2)) > 1e-3 * abs(sd):
        raise RuntimeError(
            f"{field} is not a stationary AR(1) (phi {phi}, kick {kick})"
        )
    return e_r[0], e_s[0], float(phi)


# --- the compiled evaluator ------------------------------------------------------


class Policy(NamedTuple):
    """A policy with weights: ``step(theta, memory, obs) -> (action, memory)``,
    ``reset(theta) -> memory`` for one episode, and optionally ``start(theta,
    memory, state) -> memory``, read once at the reset. Weights are data to
    :class:`Evaluator`, so new weights compile nothing."""

    step: Callable
    reset: Callable
    start: Callable | None = None


def _as_policy(policy) -> Policy:
    if isinstance(policy, Policy):
        return policy
    p = _compiled(policy)
    start = getattr(p, "start", None)
    return Policy(
        lambda theta, m, o: p.step(m, o),
        lambda theta: p.reset(),
        (lambda theta, m, s: start(m, s)) if callable(start) else None,
    )


def _keys(seeds) -> np.ndarray:
    """``jax.random.PRNGKey(s)`` for each seed, built on the host (no compile)."""
    s = np.asarray(seeds, np.uint64)
    return np.stack([s >> 32, s & 0xFFFFFFFF], axis=1).astype(np.uint32)


class Evaluator:
    """Certified values compiled once, for probes beside training.

    Built for a task, a policy, its weights' shape (``theta``, None for a fixed
    controller), scenarios (all by default) and hidden plants: every program is
    traced and compiled here, ahead of time. A call, ``ev(theta, seed)``, only
    runs them: new weights, seeds and plants compile nothing. The same ``seed``
    reuses the same points and keys, so two checkpoints' values are paired on
    common random numbers. With ``population=P``, ``theta`` carries a leading
    axis of P members, all run in one call.

    A call returns ``{"design": Value, "scenarios": {s: Value}, "plants":
    [{"value": Value, "gap": Value}]}`` (a list of these with ``population``),
    the design value over the chosen scenarios weighted by operating time."""

    def __init__(
        self,
        task: str,
        policy,
        theta,
        *,
        scenarios=None,
        plants=(),
        method: str = "auto",
        episodes: int = 256,
        replicates: int = 8,
        population: int | None = None,
    ):
        self.task, self.method = task, method
        self.policy, self.plants = _as_policy(policy), list(plants)
        self.episodes, self.replicates, self.population = (
            episodes,
            replicates,
            population,
        )
        shares = weights(task)
        self.scenarios = list(scenarios or shares)
        total = sum(shares[s] for s in self.scenarios)
        self.shares = {s: shares[s] / total for s in self.scenarios}
        self.methods = {s: _method(task, method, s) for s in self.scenarios}
        self.modes = {s: _mode(m) for s, m in self.methods.items()}
        for points, _, kl in self.modes.values():
            if kl and (points != "rqmc" or task not in SLOW_NOISE):
                raise ValueError(f"'+kl' needs 'rqmc' and a task in SLOW_NOISE: {task}")
            _draw(1, points, episodes, replicates, 0)  # checks the episode split
        labels = set(self.methods.values())
        self.label = labels.pop() if len(labels) == 1 else "auto"
        self._programs = {
            s: (
                self._build(s, None, theta),
                self._build(s, self.plants, theta) if self.plants else None,
            )
            for s in self.scenarios
        }

    def _build(self, scenario, plants, theta):
        pol, n = self.policy, self.episodes
        points, anti, kl = self.modes[scenario]
        if plants is None:
            env, P, a, b, T, stock, credit, keyed = _to_go(self.task, scenario, None)
        else:
            parts = [_to_go(self.task, scenario, p) for p in plants]
            env, first_params, a, b, T, stock, credit, keyed = parts[0]
            P = jax.tree.map(lambda *x: jnp.stack(x), *[q[1] for q in parts])
        one_params = P if plants is None else jax.tree.map(lambda x: x[0], P)
        log = reset_draws(env, one_params) if points == "rqmc" else []
        width = max(1, sum(d["size"] for d in log))
        live = [d["start"] + k for d in log if not d["inert"] for k in range(d["size"])]
        extra, slow = 0, None
        if kl:  # the slow noise's whole path from its KL coordinates
            e_r, e_s, phi = _identify(env, one_params, SLOW_NOISE[self.task])
            live = [e for e in live if e != e_r]
            basis, extra = jnp.asarray(ar1_kl_basis(T + 1, phi)), T + 1
            flags = jnp.zeros(width, bool).at[e_r].set(True)
            slow = (e_r, e_s, phi, basis, flags)
        live = np.array(live, int)

        def episode(theta, p, u, key):
            if not anti:
                return rollout(theta, p, u, key, False)
            c1, t1 = rollout(theta, p, u, key, False)
            c2, t2 = rollout(theta, p, u, key, True)
            return 0.5 * (c1 + c2), t1 | t2

        def rollout(theta, p, u, key, mirror):
            k_reset, k_steps = jax.random.split(key)
            eps = jnp.zeros(T)
            if slow is not None:
                e_r, e_s, phi, basis, flags = slow
                from jax.scipy.special import ndtri

                X = basis @ ndtri(_open(u[width:]))
                eps = (X[1:] - phi * X[:-1]) / np.sqrt(1.0 - phi**2)
                with scripted_draws(
                    u[:width].at[e_r].set(X[0]), raw=flags, inline=True
                ):
                    _, state = env.reset_env(k_reset, p)
                obs = env.get_obs(state, p)  # as in scripted_reset
            elif points == "rqmc":
                obs, state = scripted_reset(env)(u, k_reset, p)
            else:
                obs, state = env.reset_env(k_reset, p)
            mem = pol.reset(theta)
            if pol.start is not None:
                mem = pol.start(theta, mem, state)
            before = jnp.float32(0.0) if stock is None else stock(state, p)

            def body(c, k):
                obs, state, mem, cost, before, tripped = c
                action, mem = pol.step(theta, mem, obs)
                key_k = jax.random.fold_in(k_steps, k) if keyed else None
                with contextlib.ExitStack() as stack:
                    if mirror:  # the slow noise's path stays shared by the pair
                        stack.enter_context(mirrored())
                    if slow is not None:
                        stack.enter_context(_overriding(slow[1], eps[k]))
                    obs, state, r, _, info = env.step_env(key_k, state, action, p)
                cost = cost + jnp.where((k >= a) & (k < b), -r, 0.0)
                if stock is not None and a > 0:
                    before = jnp.where(k == a - 1, stock(state, p), before)
                trip = info.get("tripped", False) if isinstance(info, dict) else False
                return (obs, state, mem, cost, before, tripped | trip), None

            init = (obs, state, mem, jnp.float32(0.0), before, jnp.bool_(False))
            (_, last, _, cost, before, tripped), _ = jax.lax.scan(
                body, init, jnp.arange(T)
            )
            if stock is not None:
                lost = before - stock(last, p)
                cost = cost + (lost if credit else jnp.maximum(lost, 0.0))
            return cost / (b - a), tripped

        runs = jax.vmap(episode, in_axes=(None, None, 0, 0))
        if plants is not None:
            runs = jax.vmap(runs, in_axes=(None, 0, None, None))
        if self.population is not None:
            runs = jax.vmap(runs, in_axes=(0, None, None, None))
        u = jnp.full((n, width + extra), 0.5, jnp.float32)
        keys = jnp.zeros((n, 2), jnp.uint32)
        compiled = jax.jit(runs).lower(theta, P, u, keys).compile()
        return compiled, P, width, live, extra

    def __call__(self, theta, seed: int = 0):
        out = {}
        for s, (design, hidden) in self._programs.items():
            keys = _keys(_seeds(seed, 0, self.episodes))
            u, d = None, len(design[3])
            if self.modes[s][0] == "rqmc" and d + design[4]:
                u, _ = _draw(
                    d + design[4], "rqmc", self.episodes, self.replicates, seed
                )

            def run(prog):
                compiled, P, width, live, extra = prog
                full = np.full((self.episodes, width + extra), 0.5, np.float32)
                if u is not None:
                    full[:, live] = u[:, :d]
                    full[:, width:] = u[:, d:]
                c, t = compiled(theta, P, full, keys)
                return np.asarray(c, float), np.asarray(t)

            out[s] = (run(design), run(hidden) if hidden is not None else None)
        members = range(self.population) if self.population else [None]
        return (
            [self._estimates(out, i) for i in members]
            if self.population
            else (self._estimates(out, None))
        )

    def _estimates(self, out, i):
        def pick(x):
            return x if i is None else x[i]

        def est(c, t, s):
            return _estimate(c, t, self.methods[s], self.replicates)

        scen = {s: est(*map(pick, d), s) for s, (d, _) in out.items()}
        plants = []
        for j in range(len(self.plants)):
            vals, gaps = {}, {}
            for s, (d, h) in out.items():
                hc, ht = pick(h[0])[j], pick(h[1])[j]
                vals[s] = est(hc, ht, s)
                gaps[s] = est(hc - pick(d[0]), ht, s)
            plants.append(
                {"value": _suite(vals, self.shares, self.label),
                 "gap": _suite(gaps, self.shares, self.label)}
            )  # fmt: skip
        return {
            "design": _suite(scen, self.shares, self.label),
            "scenarios": scen,
            "plants": plants,
        }
