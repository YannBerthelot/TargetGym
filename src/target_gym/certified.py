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
import warnings
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

#: The estimator measured best per task and scenario on tg.score's own cost,
#: by the rule docs/certified-evaluation.md states ("How many episodes"), from
#: the outputs of scripts/certified_compare.py in evidence/certified_compare
#: (2026-12-25: each task's reference, 1 024 rollouts per method, 32
#: replicates, so nets of 32 points against value's default of 128; 256
#: rollouts on the 3D aircraft). The gains' intervals take the F law, which
#: assumes normal costs; the docs state the limits of that assumption. A
#: scenario that costs the same on every episode stays on MC. tests/certified/test_compare_script.py holds
#: AUTO to those outputs.
AUTO = {
    # The owner's call ahead of the data (2026-12-25): MC, which reaches 1 %
    # within a minute per scenario on the re-frozen plant, never tripped in
    # 1 024 episodes per scenario. Before its re-freeze, rare trip cascades
    # kept it on its record's seeds.
    "wind_turbine": "mc",
    "cstr": "rqmc",
    "reactor": "rqmc",
    "hvac": "rqmc+kl",
    "distillation": {"normal": "rqmc+anti", "*": "rqmc"},
    # Since the scripted reset reads its own state (2026-12-07), RQMC keeps
    # glass's held readings, but gains only on pull_down.
    "glass_furnace": {"pull_down": "rqmc", "*": "mc"},
    "overhead_crane": "rqmc",
    "plane3d_racetrack": {
        "worst_zone": "rqmc+anti",
        "low_hold_wind": "rqmc+anti",
        "design_wind_low": "rqmc+anti",
        "*": "rqmc",
    },
    "plane3d_heading": "rqmc",
    "plane3d_circle": "rqmc",
    "plane3d_figure8": "rqmc",
    "plane": {
        "worst_zone": "rqmc+anti",
        "long_zone": "rqmc+anti",
        "heavy_high": "rqmc+anti",
        "light_low": "rqmc+anti",
        "*": "rqmc",
    },
    "plane_energy": "rqmc+anti",
    "plane_sine": "rqmc",
    "patrol": "rqmc",
    "patrol_range_bearing": "rqmc",
    # Not measured: its reset lines the kiln out with a 4 000-step march that a
    # scripted reset would unroll, and the reset holds a third of the variance
    # at most (values_at on 128 reset states, 2026-12-07), so RQMC gains 1.3x
    # at best; MC reaches 1 % in 50 episodes.
    "cement_kiln": "mc",
    "unstable_cstr": {"normal": "mc", "*": "rqmc"},
    "ph_neutralization": {"bad_day": "rqmc", "*": "rqmc+anti"},
    "compressor_surge": {"normal": "rqmc+anti", "*": "rqmc"},
    "four_tank": "rqmc",
    "boiler_drum": {"normal": "mc", "low_load": "mc", "*": "rqmc"},
    "battery": {
        "normal": "mc",
        "wrong estimate": "mc",
        "price spike": "rqmc+anti",
        "negative price": "rqmc+anti",
        "*": "rqmc",
    },
}
__all__ = [
    "AUTO", "Episodes", "Evaluator", "Plant", "Policy", "SLOW_NOISE",
    "StateEvaluator", "StateValues", "Value", "across", "across_parts", "combine", "differential",
    "episode_key", "estimate", "gap", "ratio",
    "integrate", "joint_draws", "mirrored", "paired", "reset_draws", "sample",
    "scripted_draws",
    "scripted_reset", "seed_set", "suite", "value", "value_at", "values_at",
    "weights", "window",
]  # fmt: skip

#: Seeds the evaluator draws start here, clear of the scoring (200 to 209) and
#: validation (300 to 349) seeds and of every record's.
FIRST_SEED = 10_000_000
#: The seeds of ``seed=k`` start at ``FIRST_SEED + SEED_STRIDE * k``, so one call
#: draws at most this many: past it, two ``seed`` values would share episodes.
SEED_STRIDE = 100_000
#: The fewest RQMC replicates: below it the error itself is too noisy to use.
MIN_REPLICATES = 4
#: The most dimensions scipy's Sobol sequence has; draws past it are MC.
SOBOL_MAX_DIM = 21_201


class _Blocks(tuple):
    """The independent blocks behind a ``Value``'s error, shown by their count."""

    def __repr__(self):
        return f"<{len(self)} blocks>"


class Value(NamedTuple):
    """An estimate and its standard error. ``scenarios`` maps each scenario to
    its own ``Value`` when the estimate is a suite's. On a seed set, ``se`` is 0
    and ``sample_se`` is what it would carry as an estimate of the expectation.
    ``trip_rate`` is the share of rollouts with at least one trip (on a gap,
    the plant's), None where nothing reports trips. ``episodes`` counts
    independent episodes; under ``"+anti"`` each is a pair of two rollouts.

    ``df`` is the degrees of freedom of the error (of ``sample_se`` on a seed
    set): ``n - 1`` for ``n`` MC episodes, ``replicates - 1`` under RQMC, one
    less than a suite's aligned blocks. :meth:`interval` builds the Student t
    interval on it. ``blocks`` holds the independent draws behind the error:
    each episode's cost under MC (each pair's under ``"+anti"``), each
    replicate's mean under RQMC, each seed's cost on a seed set. Values run on
    the same ``seed`` line up block for block, which a suite's error uses.
    ``weights`` holds the weights a suite (or :func:`combine`) gave its
    ``scenarios``, so that two suites without aligned blocks still pair
    scenario by scenario."""

    mean: float
    se: float
    episodes: int
    method: str
    scenarios: dict | None = None
    trip_rate: float | None = None
    sample_se: float | None = None
    df: float | None = None
    blocks: tuple | None = None
    weights: dict | None = None

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """The two-sided ``level`` interval of the mean: ``mean +- t se``, ``t``
        Student's on ``df`` (the normal quantile when ``df`` is unknown). On a
        seed set ``se`` is 0, so the interval is the mean itself."""
        from scipy import stats

        q = (1.0 + level) / 2.0
        mult = stats.norm.ppf(q) if self.df is None else stats.t.ppf(q, self.df)
        half = float(mult * self.se) if self.se else 0.0
        return self.mean - half, self.mean + half


class Plant(NamedTuple):
    """Where a policy runs instead of the design model: ``env``, and ``apply``,
    which turns any design params (a scenario's, the reference's, the
    stream's) into the plant's. ``target_gym.transfer`` builds them."""

    env: Any
    apply: Callable


# --- the estimator ---------------------------------------------------------------


def _check_count(n: int) -> None:
    if int(n) < 1:
        raise ValueError(
            f"{n} episodes: a value needs at least 1 (one episode gives se nan "
            "and df 0)"
        )
    if int(n) > SEED_STRIDE:
        raise ValueError(
            f"one call draws at most {SEED_STRIDE} seeds ({n} asked), the stride "
            "between two seed= values: split the run over seed=0, 1, ..."
        )


#: The largest ``seed``: a ``jax.random.PRNGKey`` holds 32 bits a word, and a
#: seed past ``2**32`` would wrap, differently on each path.
MAX_SEED = (2**32 - FIRST_SEED) // SEED_STRIDE - 1


def _check_seed(seed: int) -> None:
    if not 0 <= int(seed) <= MAX_SEED:
        raise ValueError(f"seed={seed}: the seed lies in [0, {MAX_SEED}]")


def _seeds(seed: int, start: int, n: int) -> list[int]:
    _check_count(int(start) + int(n))
    _check_seed(seed)
    base = FIRST_SEED + SEED_STRIDE * int(seed) + int(start)
    return list(range(base, base + n))


def _points(dim: int, n: int, seed: int, replicate: int) -> np.ndarray:
    from scipy.stats import qmc

    rng = np.random.default_rng([int(seed), int(replicate)])
    k = min(dim, SOBOL_MAX_DIM)
    u = qmc.Sobol(k, scramble=True, seed=rng).random(n)
    if dim > k:
        u = np.concatenate([u, rng.random((n, dim - k))], axis=1)
    return u


def _unknown_method(method, seed_set: bool = True) -> ValueError:
    """The refusal of ``method``, naming every method the call takes: the
    compiled evaluator's, and ``'seed_set'`` besides where ``seed_set``."""
    kl = ", ".join(sorted(SLOW_NOISE))
    names = (
        f"'mc' or 'rqmc', either with '+anti'; 'rqmc' also with '+kl' on a task "
        f"with slow noise ({kl}); " + ("'seed_set'; " if seed_set else "") + "or 'auto'"
    )
    return ValueError(f"method {method!r}: {names}")


def _split_count(replicates: int, episodes: int) -> int:
    """The smallest count above ``episodes`` that splits into ``replicates``
    nets of 2^k points, k >= 1."""
    n = 2
    while replicates * n <= episodes:
        n *= 2
    return replicates * n


def _draw(dim: int, method: str, episodes: int, replicates: int, seed: int):
    """``(u, seeds)``: the points (None when ``dim`` is 0) and one fresh seed per
    episode, for ``method``."""
    _check_seed(seed)
    _check_count(episodes)
    if method == "mc":
        rng = np.random.default_rng([int(seed), 0])
        u = rng.random((episodes, dim)) if dim else None
        return u, _seeds(seed, 0, episodes)
    if method != "rqmc":
        raise _unknown_method(method)
    if int(replicates) < MIN_REPLICATES:
        raise ValueError(
            f"{replicates} replicates: RQMC needs at least {MIN_REPLICATES} for "
            "an error worth using"
        )
    n, rest = divmod(int(episodes), int(replicates))
    if rest or n < 2 or n & (n - 1):
        raise ValueError(
            f"{episodes} episodes do not split into {replicates} nets of 2^k "
            f"points (k >= 1): pass {replicates} x 2^k, such as "
            f"{_split_count(int(replicates), int(episodes))}"
        )
    u = np.concatenate([_points(dim, n, seed, r) for r in range(replicates)])
    return (u if dim else None), _replicate_seeds(seed, n, replicates)


def _replicate_seeds(seed: int, n: int, replicates: int) -> list[int]:
    """RQMC's seeds: replicate ``r`` takes ``n`` from its own block of
    ``SEED_STRIDE // replicates``, so two calls on the same ``seed`` and
    ``replicates`` share replicate ``r``'s first seeds whatever their ``n``,
    and no seed serves two replicates (a suite's scenarios may run different
    episodes and stay aligned replicate by replicate)."""
    block = SEED_STRIDE // int(replicates)
    if int(n) > block:
        raise ValueError(
            f"{n} episodes per replicate: at most {block} at {replicates} "
            "replicates; split the run over seed=0, 1, ..."
        )
    return [x for r in range(int(replicates)) for x in _seeds(seed, r * block, n)]


def _rate(tripped) -> float | None:
    """The share of rollouts that tripped: a flag or a trip count per episode
    counts once, and an antithetic pair's share of its two (0, 0.5 or 1) as
    it is."""
    if tripped is None:
        return None
    return float(np.mean(np.clip(np.asarray(tripped, float), 0.0, 1.0)))


def _estimate(costs, tripped, method: str, replicates: int) -> Value:
    c = np.asarray(costs, float)
    rate = _rate(tripped)
    if method.split("+")[0] == "mc":
        se = float(c.std(ddof=1) / np.sqrt(c.size)) if c.size > 1 else float("nan")
        return Value(
            float(c.mean()), se, c.size, method, trip_rate=rate, df=c.size - 1,
            blocks=_Blocks(c.tolist()),
        )  # fmt: skip
    means = c.reshape(replicates, -1).mean(axis=1)
    se = float(means.std(ddof=1) / np.sqrt(replicates))
    return Value(
        float(means.mean()), se, c.size, method, trip_rate=rate, df=replicates - 1,
        blocks=_Blocks(means.tolist()),
    )  # fmt: skip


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
#: Depth of ``get_obs`` calls under :func:`_flagging_observations`: a draw
#: logged while it is above 0 is logged with ``obs`` true.
_IN_OBS = [0]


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
            log.append(
                {"kind": kind, "size": size, "start": pos[0], "obs": _IN_OBS[0] > 0,
                 **info}
            )  # fmt: skip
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


@contextlib.contextmanager
def _flagging_observations(env):
    """Within the block, draws made inside ``env.get_obs`` (called as
    ``self.get_obs``), or inside the ``get_obs`` of an environment ``env``
    wraps as ``inner`` (a transfer plant), are logged with ``obs`` true. An
    env whose instance takes no attribute flags nothing."""
    with contextlib.ExitStack() as stack:
        seen = set()
        while env is not None and id(env) not in seen:
            seen.add(id(env))
            stack.enter_context(_flagging_one(env))
            env = vars(env).get("inner") if hasattr(env, "__dict__") else None
        yield


@contextlib.contextmanager
def _flagging_one(env):
    method = type(env).get_obs
    had = "get_obs" in vars(env) if hasattr(env, "__dict__") else False

    def get_obs(*args, **kwargs):
        _IN_OBS[0] += 1
        try:
            return method(env, *args, **kwargs)
        finally:
            _IN_OBS[0] -= 1

    try:
        saved = vars(env).get("get_obs") if had else None
        object.__setattr__(env, "get_obs", get_obs)
    except (AttributeError, TypeError):
        yield
        return
    try:
        yield
    finally:
        if had:
            object.__setattr__(env, "get_obs", saved)
        else:
            object.__delattr__(env, "get_obs")


def _reset_state(env, params, u):
    """The state ``env.reset_env`` returns with its draws read from ``u``."""
    with scripted_draws(jnp.asarray(u, jnp.float32), inline=True):
        return env.reset_env(jax.random.PRNGKey(0), params)[1]


def _moves_nothing(env, params, width, entries) -> bool:
    """Whether moving ``entries`` together from 0.1 to 0.9, the rest held at
    0.5, leaves the reset's state unchanged, leaf for leaf."""
    lo, hi = np.full(width, 0.5), np.full(width, 0.5)
    lo[entries], hi[entries] = 0.1, 0.9
    a, b = _reset_state(env, params, lo), _reset_state(env, params, hi)
    return all(
        bool(np.array_equal(np.asarray(x), np.asarray(y)))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


def reset_draws(env, params) -> list[dict]:
    """The draws ``env.reset_env`` makes, in order, each marked ``inert`` when
    it cannot change the episode: it cannot vary (a zero-width uniform, a
    one-integer randint), or it only feeds the observation ``reset_env``
    returns, which :func:`scripted_reset` replaces by its own (checked: moving
    all such draws together leaves the reset's state unchanged)."""
    room = 4096
    while True:
        log: list = []
        try:
            with (
                scripted_draws(jnp.full(room, 0.5), log, inline=True),
                _flagging_observations(env),
            ):
                env.reset_env(jax.random.PRNGKey(0), params)
        except ValueError as e:
            if "more are needed" not in str(e) or room >= 1 << 22:
                raise
            room *= 4
            continue
        for d in log:
            d["inert"] = _inert(d)
        seen = [d for d in log if d["obs"] and not d["inert"]]
        if seen:
            width = sum(d["size"] for d in log)
            entries = [d["start"] + k for d in seen for k in range(d["size"])]
            if _moves_nothing(env, params, width, entries):
                for d in seen:
                    d["inert"] = True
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


def _host(policy, jit: bool = True) -> bool:
    """Whether ``tg.score`` runs ``policy`` on the host, one episode at a time
    (a ``FullState`` reading the state only at the reset runs compiled);
    ``jit=False`` runs a plain callable there, as ``tg.score`` does."""
    from target_gym.api import FullState
    from target_gym.scorecard import _form

    inner = policy.policy if isinstance(policy, FullState) else None
    if all(callable(getattr(inner, m, None)) for m in ("reset", "step", "start")):
        return False
    return _form(policy, jit)[0] == "host"


def _plant(plant):
    """``plant`` as a :class:`Plant`: a ``transfer`` ``PlantId`` is built."""
    if plant is None or (hasattr(plant, "env") and hasattr(plant, "apply")):
        return plant
    from target_gym import transfer

    if isinstance(plant, transfer.PlantId):
        return transfer.plant(plant)
    raise TypeError(f"{plant!r} is not a Plant: build one with transfer.plant")


def _seeds_method(method: str, seeds) -> str:
    """The method a call with ``seeds`` runs: ``"mc"`` on exactly those seeds
    (``"auto"`` included); any other method refuses them."""
    if seeds is None:
        return method
    if method not in ("auto", "mc"):
        raise ValueError(f"seeds= runs 'mc' on exactly those seeds, not {method!r}")
    return "mc"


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


def _episodes(task, scenario, policy, plant, drawn: bool = False):
    """``(run, draws)`` for one scenario: ``run(u, seeds)`` gives each seed's
    cost as ``tg.score`` reads it, the reset scripted by ``u``'s rows (full
    width, inert draws at 0.5) unless ``u`` is None; ``draws()`` lists the
    reset's draws. ``drawn`` seeds are the oracle's own draws, not a
    protocol's: they skip the plant's ``params_for_seed``, which places the
    compressor's machine in the seed's tenth of its range, so that any count
    samples the machine over its whole range (re-audit round 6)."""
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
        out = scorecard.rollouts(
            spec, params, policy, seeds, env=env, uniforms=u, seed_params=not drawn
        )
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


def _family(method: str) -> str:
    return method.split("+")[0]


def _grouped(values: dict) -> dict | None:
    """Each value's blocks grouped so that block ``r`` of every value is drawn
    together and apart from every other block, or None when they do not line
    up. Values run on the same ``seed`` share their seeds (and scrambles),
    whatever each one's episodes: under RQMC, replicate ``r`` of each is drawn
    together, so the replicates are independent; under MC (and on a seed set),
    episode ``i`` of each meets the same seed, so with ``r`` the fewest
    episodes, block ``j`` gathers each value's episodes ``i = j mod r``, on
    seeds no other block meets. A value equal on every block (a scenario
    that costs the same on every episode) adds only a constant, so it lines
    up with any others, whatever its method."""
    if any(v.blocks is None for v in values.values()):
        return None
    blocks = {k: np.asarray(v.blocks, float) for k, v in values.items()}
    varying = {k for k, b in blocks.items() if np.ptp(b) > 0}
    if not varying:
        varying = set(values)
    families = {_family(values[k].method) for k in varying}
    if len(families) > 1:
        return None
    sizes = [blocks[k].size for k in varying]
    r = min(sizes)
    if r < 2 or any(n % r for n in sizes):
        return None
    if families == {"rqmc"} and len(set(sizes)) > 1:
        return None
    return {
        k: b.reshape(-1, r).mean(axis=0) if k in varying else np.full(r, b[0])
        for k, b in blocks.items()
    }


def _aligned(values: dict, weights: dict):
    """The sum ``sum_s w_s b_{s,r}`` for each aligned block ``r``
    (:func:`_grouped`), or None when the values' blocks do not line up."""
    g = _grouped(values)
    return None if g is None else sum(weights[k] * g[k] for k in values)


def _count(episodes, scenario) -> int:
    """The episodes of ``scenario``: ``episodes``, or its entry when it is a
    mapping from scenario to count."""
    if isinstance(episodes, Mapping):
        if scenario not in episodes:
            raise KeyError(f"episodes names no {scenario!r}: {sorted(episodes)}")
        return int(episodes[scenario])
    return int(episodes)


def _counts_cover(episodes, scenarios) -> None:
    """Refuses a count mapping that leaves out a scenario to run."""
    if isinstance(episodes, Mapping):
        missing = sorted(set(scenarios) - set(episodes))
        if missing:
            raise KeyError(f"episodes names no {missing}")


def _terms(values: dict, weights: dict) -> dict:
    """``sum_k w_k values[k]`` as weighted scenario terms: a part without
    blocks of its own that was itself combined (a suite mixing MC and RQMC)
    is opened into its weighted parts, so twin scenarios of two suites meet."""
    out = {}
    for k, v in values.items():
        if v.blocks is None and v.scenarios and v.weights:
            inner = _terms(v.scenarios, v.weights)
            out.update({(k,) + j: (x, weights[k] * w) for j, (x, w) in inner.items()})
        else:
            out[(k,)] = (v, weights[k])
    return out


def _by_family(values: dict, weights: dict):
    """``(spread, df)`` of ``sum_k w_k values[k]`` from its scenario terms
    aligned within each method family, the families' errors added (the bound
    across families, whose correlation is unknown), or None when a family's
    terms do not align or no term has blocks."""
    terms = _terms(values, weights)
    if any(v.blocks is None for v, _ in terms.values()):
        return None
    families: dict = {}
    for k, (v, w) in terms.items():
        families.setdefault(_family(v.method), {})[k] = (v, w)
    spread, dfs = 0.0, []
    for group in families.values():
        total = _aligned({k: v for k, (v, _) in group.items()},
                         {k: w for k, (_, w) in group.items()})  # fmt: skip
        if total is None:
            return None
        spread += float(total.std(ddof=1) / np.sqrt(total.size))
        dfs.append(total.size - 1)
    return spread, min(dfs)


def _suite(values: dict, weights: dict, method: str) -> Value:
    """The suite's value: its error from the aligned blocks' sums; where the
    parts mix method families, from each family's aligned sums with the
    families' errors added; or the bound ``sum_s |w_s| se_s``, which holds
    whatever the correlation."""
    mean = sum(weights[s] * v.mean for s, v in values.items())
    episodes = sum(v.episodes for v in values.values())
    rates = [v.trip_rate for v in values.values()]
    rate = (
        None
        if None in rates or min(weights[s] for s in values) < 0
        else sum(weights[s] * v.trip_rate for s, v in values.items())
    )
    seeds_only = all(v.method == "seed_set" for v in values.values())
    total, blocks = _aligned(values, weights), None
    fam = None if total is not None or seeds_only else _by_family(values, weights)
    if total is not None:
        spread = float(total.std(ddof=1) / np.sqrt(total.size))
        df, blocks = total.size - 1, _Blocks(total.tolist())
    elif fam is not None:
        spread, df = fam
    else:
        key = "sample_se" if seeds_only else "se"
        parts = [getattr(v, key) for v in values.values()]
        spread = (
            None
            if None in parts
            else float(
                sum(abs(weights[s]) * getattr(v, key) for s, v in values.items())
            )
        )
        dfs = [v.df for v in values.values()]
        df = None if None in dfs else min(dfs)
    if seeds_only:
        se, sample = 0.0, spread
    else:
        se, sample = spread, None
    return Value(
        float(mean), se, episodes, method, values, rate, sample, df, blocks,
        dict(weights),
    )  # fmt: skip


def _label(values) -> str:
    methods = {v.method for v in values}
    return methods.pop() if len(methods) == 1 else "auto"


def combine(values: Mapping, weights: Mapping | None = None) -> Value:
    """``sum_k w_k values[k]``, equal weights ``1 / n`` (the mean) by default,
    with the error of that sum. Values run on the same ``seed`` (scenarios of
    one call, a policy and the reference, several plants) share their seeds and
    scrambles, so their errors are correlated: the error comes from their
    aligned blocks, block by block, and without blocks from the bound
    ``sum_k |w_k| se_k``, which holds whatever the correlation. ``scenarios``
    of the result holds the parts, keyed as given."""
    values = dict(values)
    if weights is None:
        weights = {k: 1.0 / len(values) for k in values}
    return _suite(values, dict(weights), _label(values.values()))


def ratio(num: Value, den: Value) -> Value:
    """``num / den`` with its error: the delta method on the two values'
    aligned blocks, ``z_r = (n_r - q d_r) / mean(d)`` with ``q`` the ratio,
    ``df`` one less than the blocks. A saving over a reference is ``1 -
    ratio(policy, reference)``, both run on the same ``seed``. Without aligned
    blocks the error is the bound ``(se_n + |q| se_d) / |mean(d)|``. The result
    keeps the linearised blocks ``q + z_r``, so it combines further. A
    ``den`` whose mean is 0 is refused (ValueError)."""
    if den.mean == 0:
        raise ValueError("the ratio's denominator costs 0: no ratio to take")
    q = num.mean / den.mean
    seeds_only = num.method == den.method == "seed_set"
    g = _grouped({"n": num, "d": den})
    blocks = None
    if g is not None:
        z = (g["n"] - q * g["d"]) / den.mean
        spread, df = float(z.std(ddof=1) / np.sqrt(z.size)), z.size - 1
        blocks = _Blocks((q + z).tolist())
    else:
        key = "sample_se" if seeds_only else "se"
        fam = None if seeds_only else _by_family(
            {"n": num, "d": den}, {"n": 1.0 / den.mean, "d": -q / den.mean}
        )  # fmt: skip
        se_n, se_d = getattr(num, key), getattr(den, key)
        if fam is not None:  # the delta method, family by family
            spread, df = fam
        else:
            spread = (
                None if None in (se_n, se_d) else (se_n + abs(q) * se_d) / abs(den.mean)
            )
            df = None if None in (num.df, den.df) else min(num.df, den.df)
    se, sample = (0.0, spread) if seeds_only else (spread, None)
    return Value(
        float(q), se, num.episodes + den.episodes, _label([num, den]),
        {"num": num, "den": den}, None, sample, df, blocks,
    )  # fmt: skip


def across_parts(values) -> tuple[float, float]:
    """``(s2, c)``, the two parts of :func:`across`'s error ``se^2 = s2 / P +
    c`` over ``P`` plants: ``s2`` the variance of the plants' means (``ddof=1``),
    the spread between the plants, and ``c`` the mean covariance of two plants'
    errors, the noise the plants share (they run on the same seeds). ``c``
    comes from their aligned blocks, clipped at 0, and without blocks is
    bounded by the mean ``se^2``."""
    s2, c, _ = _across_parts(list(values))
    return s2, c


def _across_parts(values) -> tuple[float, float, float | None]:
    """:func:`across_parts` and the df ``c`` rests on: the aligned blocks'
    where the plants carry blocks, else the fewest of the plants' own (None,
    taken as known, where a plant gives none)."""
    P = len(values)
    if P < 2:
        raise ValueError("a family mean needs at least two plants")
    m = np.array([v.mean for v in values], float)
    seeds_only = all(v.method == "seed_set" for v in values)
    key = "sample_se" if seeds_only else "se"
    ses = [getattr(v, key) for v in values]
    if None in ses:
        raise ValueError("each plant's value needs its error")
    v_hat = float(np.mean(np.square(ses)))
    shared = combine(dict(enumerate(values)))
    if shared.blocks is not None:
        bar = getattr(shared, key) ** 2
        c, nu = max((P * bar - v_hat) / (P - 1), 0.0), shared.df
    else:
        dfs = [v.df for v in values]
        c, nu = v_hat, None if None in dfs else min(dfs)
    return float(m.var(ddof=1)), float(c), nu


def across(values) -> Value:
    """The mean of values measured on a random sample of plants (or members),
    as an estimate of the mean over the family they were drawn from, with its
    error: the spread between the plants over their count, plus the noise
    the plants share (they run on the same seeds), ``se^2 = s^2 / P + c``
    (:func:`across_parts` gives the two). ``c``, the mean covariance of two
    plants' errors, comes from their aligned blocks, and without blocks is
    bounded by the mean ``se^2``. ``df`` joins the two parts by
    Welch-Satterthwaite, ``(s^2/P + c)^2 / ((s^2/P)^2 / (P - 1) + c^2 / nu)``,
    ``nu`` the df of the aligned blocks (without blocks, the fewest of the
    plants' own): ``P - 1`` where the spread dominates, falling toward ``nu``
    where the shared noise does. The plants are taken to be drawn
    independently from the family; an interval on these plants alone is
    :func:`combine`'s."""
    values = list(values)
    s2, c, nu = _across_parts(values)
    P = len(values)
    a = s2 / P
    den = a**2 / (P - 1) + (0.0 if nu is None or c == 0 else c**2 / nu)
    df = float((a + c) ** 2 / den) if den > 0 else float(P - 1)
    seeds_only = all(v.method == "seed_set" for v in values)
    spread = float(np.sqrt(s2 / P + c))
    rates = [v.trip_rate for v in values]
    rate = None if None in rates else float(np.mean(rates))
    se, sample = (0.0, spread) if seeds_only else (spread, None)
    return Value(
        float(np.mean([v.mean for v in values])), se, sum(v.episodes for v in values),
        _label(values), None, rate, sample, df,
    )  # fmt: skip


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
    return Value(
        float(c.mean()), 0.0, c.size, "seed_set", trip_rate=_rate(t),
        sample_se=spread, df=c.size - 1, blocks=_Blocks(c.tolist()),
    )  # fmt: skip


def _known(method) -> None:
    """Refuses a method name ``value`` does not take, naming those it does."""
    parts = method.split("+")
    if parts[0] not in ("mc", "rqmc") or not set(parts[1:]) <= {"anti", "kl"}:
        raise _unknown_method(method)


def _mode(method):
    """``(points, antithetic, kl)`` of a method name such as ``"rqmc+kl"``."""
    if method == "seed_set":
        raise ValueError(
            "the Evaluator draws fresh episodes, so it takes no 'seed_set': "
            "certified.value(..., method='seed_set') runs the seed set"
        )
    parts = method.split("+")
    if parts[0] not in ("mc", "rqmc") or not set(parts[1:]) <= {"anti", "kl"}:
        raise _unknown_method(method, seed_set=False)
    return parts[0], "anti" in parts, "kl" in parts


def _signature(log) -> tuple:
    """A reset's draws as two runs must share them to be paired: each one's
    kind, size and whether it is inert."""
    return tuple((d["kind"], d["size"], bool(d["inert"])) for d in log)


def _joint_draws(design_log, plant_logs) -> list[dict]:
    """The draws the design model and its plants share under RQMC, which
    pairs them through the same points on the same draws: each draw inert only
    where it is inert on the design and on every plant (a plant that keeps the
    reset's reading in its memory makes a draw live that the design ignores).
    Refuses a plant whose reset makes draws of other kinds or sizes."""
    want = [(d["kind"], d["size"]) for d in design_log]
    for i, log in enumerate(plant_logs):
        if [(d["kind"], d["size"]) for d in log] != want:
            raise ValueError(
                f"plant {i}'s reset makes other draws than the design model's, "
                "so RQMC cannot pair them: run it with method='mc'"
            )
    return [
        dict(d, inert=bool(d["inert"]) and all(log[k]["inert"] for log in plant_logs))
        for k, d in enumerate(design_log)
    ]


class Episodes(NamedTuple):
    """One scenario's episodes as :func:`sample` ran them: each one's cost and
    whether it tripped, in the order of its points, with what :func:`estimate`
    needs. ``draws`` is the reset's draw signature (kind, size and whether it
    is inert, of each), which two runs must share to be paired."""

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
    draws: list[dict] | None = None,
) -> Episodes:
    """``policy``'s episodes in one ``scenario`` of ``task``, on the design
    model or ``plant``. Two calls with the same ``method``, ``episodes``,
    ``replicates`` and ``seed`` run the same points and seeds, so a plant's
    episodes pair with the design's (:func:`paired`). Under RQMC the points
    lie on the reset's live draws: pass ``draws=joint_draws(task, policy,
    scenario, plants)`` to the design's call and to every plant's, so that
    one design run serves every plant even where a plant uses a draw the
    design ignores (``draws`` is unused under MC and on a seed set).

    ``sample`` returns raw episodes, so it runs no refinement of the
    estimator: under ``"auto"`` it runs the points of the task's pick
    (``"rqmc"`` where the pick is ``"rqmc+anti"``), and a refinement asked
    by name is refused."""
    if method != "auto" and "+" in method:
        raise ValueError(
            f"sample runs mc, rqmc or seed_set, not {method!r}: pass "
            f"{_family(method)!r} for its points"
        )
    method = _family(_method(task, method, scenario))
    kw = dict(episodes=episodes, replicates=replicates, seed=seed)
    log = None if draws is None else [dict(d) for d in draws]
    pol, plant = _compiled(policy), _plant(plant)
    return _sample(task, pol, scenario, plant, method, log, **kw)


def joint_draws(task: str, policy, scenario: str, plants=()) -> list[dict]:
    """The reset draws ``policy``'s runs on the design model and on every one
    of ``plants`` share under RQMC, for :func:`sample`'s ``draws``: each draw
    of the design's reset, held fixed (inert) only where it is inert on the
    design and on every plant. Refuses (ValueError) a plant whose reset makes
    draws of other kinds or sizes; run that one with ``method="mc"``."""
    pol = _compiled(policy)
    return _joint_draws(
        _episodes(task, scenario, pol, None)[1](),
        [_episodes(task, scenario, pol, _plant(p))[1]() for p in plants],
    )


def _sample(task, policy, scenario, plant, method, log, *, episodes, replicates, seed):
    """:func:`sample` on a resolved method, RQMC's points laid on ``log``'s
    live draws (the run's own draws when None)."""
    run, draws = _episodes(task, scenario, policy, plant, drawn=method != "seed_set")
    if method == "seed_set":  # the record's seeds, exact for those episodes
        c, t = run(None, list(seed_set(task)))
        return Episodes(np.asarray(c, float), np.asarray(t), method, 1, 0, ())
    if method == "mc":
        u, seeds = _draw(0, "mc", episodes, replicates, seed)
        c, t = run(None, seeds)
        return Episodes(np.asarray(c, float), np.asarray(t), "mc", replicates, seed, ())
    own = draws()
    if log is None:
        log = own
    elif len(log) != len(own) or any(
        d["inert"] and not o["inert"] for d, o in zip(log, own)
    ):
        raise ValueError(
            "draws holds fixed a reset draw this run uses (or lists other "
            "draws): pass joint_draws over this run's plant too"
        )
    f, dim = _scripted(run, lambda: log)
    c, t = f(*_draw(dim, method, episodes, replicates, seed))
    sign = _signature(log)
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
    by operating time. The scenarios of one call share their seeds, so their
    errors are correlated: the suite's error comes from the per-block suite
    sums (per replicate under RQMC, per episode under MC), and without blocks
    it is the bound ``sum_s w_s se_s``. Labelled ``"auto"`` when the scenarios'
    methods differ."""
    shares = weights(task)
    if set(values) != set(shares):
        raise KeyError(f"{task}'s suite is {sorted(shares)}")
    methods = {v.method for v in values.values()}
    return _suite(values, shares, methods.pop() if len(methods) == 1 else "auto")


def value(
    task: str,
    policy,
    scenario: str | None = None,
    *,
    plant: Plant | None = None,
    method: str = "auto",
    episodes: int | Mapping[str, int] = 1024,
    replicates: int = 8,
    seed: int = 0,
    seeds=None,
    jit: bool = True,
) -> Value:
    """The expected cost per step ``tg.score`` reads for ``policy`` on scored
    task ``task``, with its standard error: in ``scenario``, or over the suite
    weighted by operating time (``scenarios`` then holds each). A mapping
    gives each scenario its own policy, as ``tg.score`` takes one. ``plant``
    (a :class:`Plant` or a ``transfer`` ``PlantId``) runs it on a hidden plant
    instead of the design model. ``episodes`` per scenario, or a mapping from
    scenario to its own count (a scenario of small weight can run fewer; the
    suite's error stays aligned). ``seeds`` runs
    ``"mc"`` on exactly those seeds (under ``"auto"`` too; another method
    refuses them). A policy run on the host takes ``"mc"`` or ``"seed_set"``,
    one episode at a time; ``jit=False`` runs a plain ``policy(obs)`` there,
    as ``tg.score`` does, for NumPy or SciPy code that cannot be traced.

    Each call compiles its programs anew, so a repeat call pays the compile
    again: for repeated queries build an :class:`Evaluator`."""
    method, plant = _seeds_method(method, seeds), _plant(plant)
    if scenario is None:
        _counts_cover(episodes, weights(task))
        values = {
            s: value(task, _of(policy, s), s, plant=plant, method=method,
                     episodes=episodes, replicates=replicates, seed=seed, seeds=seeds,
                     jit=jit)
            for s in weights(task)
        }  # fmt: skip
        return suite(task, values)
    episodes = _count(episodes, scenario)
    if _host(_of(policy, scenario), jit):
        method = _host_method(task, method, scenario)
        ss = _host_seeds(task, method, episodes, replicates, seed, seeds)
        c, t = _host_runs(task, scenario, _of(policy, scenario), plant, ss)
        return _on_seeds(c, t) if method == "seed_set" else _estimate(c, t, "mc", 1)
    method = _method(task, method, scenario)
    if method == "seed_set":
        run, _ = _episodes(task, scenario, _compiled(_of(policy, scenario)), plant)
        return _on_seeds(*run(None, list(seed_set(task))))
    if "+" in method:  # antithetic pairs or KL order: the compiled evaluator
        _known(method)
        out = Evaluator(
            task, _of(policy, scenario), None, scenarios=[scenario],
            plants=[] if plant is None else [plant], method=method,
            episodes=episodes, replicates=replicates,
        )(None, seed=seed)  # fmt: skip
        return out["scenarios"][scenario] if plant is None else _only(out, scenario)
    if seeds is not None:
        run, _ = _episodes(task, scenario, _compiled(_of(policy, scenario)), plant)
        c, t = run(None, [int(s) for s in seeds])
        return _estimate(c, t, "mc", replicates)
    e = sample(
        task, _of(policy, scenario), scenario, plant=plant, method=method,
        episodes=episodes, replicates=replicates, seed=seed,
    )  # fmt: skip
    return estimate(e)


def _is_plant(x) -> bool:
    if hasattr(x, "env") and hasattr(x, "apply"):
        return True
    from target_gym import transfer

    return isinstance(x, transfer.PlantId)


def _plant_by_name(gap_fn):
    """Calls before 0.10.0 passed the plant third, ``gap(task, policy, plant,
    scenario)``, the scenario by position or by name: rewrite them as
    ``gap(task, policy, scenario, plant=plant)``, with a DeprecationWarning,
    before Python binds the arguments."""

    @functools.wraps(gap_fn)
    def wrapper(task, policy, *args, **kwargs):
        if args and "plant" not in kwargs and _is_plant(args[0]):
            import warnings

            warnings.warn(
                "gap(task, policy, plant, scenario) is deprecated: pass the plant "
                "as plant=, gap(task, policy, scenario, plant=plant)",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["plant"], args = args[0], args[1:]
        return gap_fn(task, policy, *args, **kwargs)

    return wrapper


@_plant_by_name
def gap(
    task: str,
    policy,
    scenario: str | None = None,
    *,
    plant: Plant | None = None,
    method: str = "auto",
    episodes: int | Mapping[str, int] = 1024,
    replicates: int = 8,
    seed: int = 0,
    seeds=None,
    jit: bool = True,
) -> Value:
    """The sim-to-real gap: ``policy``'s value on ``plant`` less its value on
    the design model, each seed's episode on both (common random numbers), so
    the error is that of the difference. In ``scenario``, or over the suite
    when it is None, as :func:`value` takes them: ``plant`` is a keyword, as
    in :func:`value` (the older ``gap(task, policy, plant, scenario)`` still
    runs, with a DeprecationWarning). A plant whose reset makes other draws
    than the design's breaks the pairing and is refused (ValueError) under
    RQMC. ``episodes``, ``seeds`` and ``jit`` as in :func:`value`; a policy run
    on the host takes ``"mc"`` or ``"seed_set"``, one episode at a time on
    each."""
    if plant is None:
        raise TypeError("gap needs the plant: gap(task, policy, scenario, plant=...)")
    method, plant = _seeds_method(method, seeds), _plant(plant)
    if scenario is None:
        _counts_cover(episodes, weights(task))
        values = {
            s: gap(task, _of(policy, s), s, plant=plant, method=method,
                   episodes=episodes, replicates=replicates, seed=seed, seeds=seeds,
                   jit=jit)
            for s in weights(task)
        }  # fmt: skip
        return suite(task, values)
    episodes = _count(episodes, scenario)
    if _host(_of(policy, scenario), jit):
        method = _host_method(task, method, scenario)
        ss = _host_seeds(task, method, episodes, replicates, seed, seeds)
        h, t = _host_runs(task, scenario, _of(policy, scenario), plant, ss)
        d, _ = _host_runs(task, scenario, _of(policy, scenario), None, ss)
        diff = h - d
        return (
            _on_seeds(diff, t) if method == "seed_set" else _estimate(diff, t, "mc", 1)
        )
    method = _method(task, method, scenario)
    pol = _compiled(_of(policy, scenario))
    if method in ("seed_set", "mc") and (seeds is not None or method == "seed_set"):
        ss = list(seed_set(task)) if seeds is None else [int(s) for s in seeds]
        h, t = _episodes(task, scenario, pol, plant)[0](None, ss)
        d, _ = _episodes(task, scenario, pol, None)[0](None, ss)
        diff = np.asarray(h) - np.asarray(d)
        return _on_seeds(diff, t) if seeds is None else _estimate(diff, t, "mc", 1)
    log = None
    if method.startswith("rqmc"):  # refused before anything runs
        log = _joint_draws(
            _episodes(task, scenario, pol, None)[1](),
            [_episodes(task, scenario, pol, plant)[1]()],
        )
    if "+" in method:  # antithetic pairs or KL order: the compiled evaluator
        _known(method)
        out = Evaluator(
            task, _of(policy, scenario), None, scenarios=[scenario], plants=[plant],
            method=method, episodes=episodes, replicates=replicates,
        )(None, seed=seed)  # fmt: skip
        return out["plants"][0]["gap"].scenarios[scenario]
    kw = dict(episodes=episodes, replicates=replicates, seed=seed)
    return paired(
        _sample(task, pol, scenario, plant, method, log, **kw),
        _sample(task, pol, scenario, None, method, log, **kw),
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
        _check_continuing(task, params)
        s, p = scoring_runs.stream(task, scenario, params=params, env=env)
        T, value = scoring_runs.scored_steps(task), scoring_runs._value(task, s)
        return s, p, 0, T, T, value, scoring_runs.PROTOCOLS[task].edge_credit, False
    params = make_reference(task).params(scenario)
    params = params if plant is None else plant.apply(params)
    _check_continuing(task, params)
    env = spec.make_env() if env is None else env
    T = int(params.max_steps_in_episode)
    w, ev = evaluation.scored_window(spec, T), evaluation.of(spec)
    stock = None if ev.edge_charge is None else getattr(env, ev.edge_charge)
    return env, params, w.start, w.stop, T, stock, ev.edge_credit, True


def _check_continuing(task, params) -> None:
    """Refuses params whose episodes end at a trip: these paths run every step
    of the episode and freeze nothing after an end."""
    if not bool(np.asarray(getattr(params, "continuing", True))):
        raise ValueError(
            f"{task}: these params end an episode at a trip (continuing=False); "
            "the state values and the Evaluator run continuing plants only"
        )


def _check_start_value(task, credit, start_value, charge=True) -> None:
    """Refuses ``start_value`` where the edge charge is credited (the charge
    then reads the state's own store) or left out (``charge=False``): the
    value would be ignored."""
    if not charge and start_value is not None:
        raise ValueError(
            "charge=False leaves the edge charge out, so start_value, the "
            "store it reads, has no place there"
        )
    if credit and start_value is not None:
        raise ValueError(
            f"{task}'s edge charge is credited, so it reads each state's own "
            "store: start_value has no place there"
        )


def window(task: str, scenario: str) -> tuple[int, int, int]:
    """``(a, b, T)``: ``scenario``'s scored window ``[a, b)`` and its episodes'
    length ``T``, in the steps ``value_at``'s ``t`` counts (on the reactor, its
    scored run's)."""
    _, _, a, b, T, *_ = _to_go(task, scenario, None)
    return a, b, T


def differential(task: str, scenario: str, v_at: float, t: int, rho: float) -> float:
    """The differential (relative) value ``h_t(s)`` of a state whose
    :func:`value_at` is ``v_at`` before step ``t``, given the policy's average
    cost ``rho`` (its :func:`value`, in the same units): the remaining window's
    total cost less ``rho`` for each step left in it, ``(b - a) v_at - (b -
    clip(t, a, b)) rho``. An average-reward critic estimates this, up to a
    constant, on states of one time step, while ``b - t`` is much longer than
    the plant's mixing time. A critic trained on the reward learns no edge
    charge: take ``v_at`` from ``value_at(..., charge=False)`` on a task that
    carries one. Before the window's start (``t < a``) such a critic also
    counts the unscored steps ``t .. a - 1``, which ``value_at`` leaves out:
    compare there only from ``t >= a`` (a UserWarning says so)."""
    a, b, _ = window(task, scenario)
    if int(t) < a:
        warnings.warn(
            f"t = {int(t)} lies before {task}'s scored window starts at {a}: a "
            "critic trained on the reward counts the unscored steps up to it, "
            "which value_at leaves out",
            UserWarning,
            stacklevel=2,
        )
    return float((b - a) * v_at - (b - min(max(int(t), a), b)) * rho)


def _replay(
    task, policy, state, obs, t, scenario, memory, plant, seed, start_value, charge
):
    """``value_at`` on seed ``seed``'s own step keys (``benchmark.episode_keys``)."""
    from target_gym.benchmark import episode_keys

    pol = _compiled(policy)
    env, params, a, b, T, stock, credit, keyed = _to_go(task, scenario, plant)
    if not 0 <= t <= T:
        raise ValueError(f"t must lie in [0, {T}]")
    _check_start_value(task, credit, start_value, charge)
    stock = stock if charge else None
    table = episode_keys(jax.random.PRNGKey(int(seed)), 1, T)[1][:, 0]
    mem = memory
    if memory is None:  # the policy started afresh at this state
        mem = pol.reset()
        if callable(getattr(pol, "start", None)):
            mem = pol.start(mem, state)
    before = jnp.float32(0.0)
    if stock is not None:
        before = stock(state, params) if start_value is None else start_value
    end_inside = stock is not None and b < T

    def body(c, k):
        ob, st, mem, cost, ahead, end, tripped = c
        action, mem = pol.step(mem, ob)
        ob, st, r, _, info = env.step_env(
            table[k] if keyed else None, st, action, params
        )
        cost = cost + jnp.where((k >= a) & (k < b), -r, 0.0)
        if stock is not None:
            ahead = jnp.where(k == a - 1, stock(st, params), ahead)
        if end_inside:  # the store after the window's last step
            end = jnp.where(k == b - 1, stock(st, params), end)
        trip = info.get("tripped", False) if isinstance(info, dict) else False
        return (ob, st, mem, cost, ahead, end, tripped | trip), None

    b0 = jnp.float32(before)
    init = (obs, state, mem, jnp.float32(0.0), b0, b0, jnp.bool_(False))
    run = jax.jit(lambda init: jax.lax.scan(body, init, jnp.arange(t, T))[0])
    _, last, _, cost, ahead, end, tripped = run(init)
    charge = 0.0
    if stock is not None and t < b:
        final = end if end_inside else stock(last, params)
        lost = (ahead if t <= a - 1 else jnp.float32(before)) - final
        charge = float(lost if credit else jnp.maximum(lost, 0.0))
    v = (float(cost) + charge) / (b - a)
    return Value(v, 0.0, 1, "seed_set", trip_rate=float(tripped), sample_se=None)


class StateValues(NamedTuple):
    """A :class:`StateEvaluator` call: per state (per member and state under a
    population), the value, its standard error over the runs and the share
    of runs that tripped."""

    mean: np.ndarray
    se: np.ndarray
    trip_rate: np.ndarray


#: Folded into a run's key for its fresh measurement-noise key.
_NOISE = 0x4E4F4953


class StateEvaluator:
    """State values compiled once (``value_at``'s quantity), for critic checks
    and oracle targets beside training.

    Built for a task, a policy and its weights' shape (``theta``, None for a
    fixed controller; ``certified.Policy`` for one with weights), a scenario,
    a batch size of ``states`` and a first step ``t_min``. A call,
    ``sev(theta, states, obs, t, memory=None, seed=0, start_value=None)``,
    compiles nothing. With ``population=P``, ``theta`` carries P members, each
    run on every state. Returns :class:`StateValues` (``mean``, ``se``,
    ``trip_rate``) of shape ``(S,)``, or ``(P, S)``.

    ``memory`` is the policy's carry at each state; by default the policy
    starts afresh there (its reset, then its ``start`` on the state). With
    ``resample_noise``, each run draws its own measurement-noise path (a fresh
    ``sensor_key``, and on a hidden plant a fresh key for the plant's own
    noise operators, folded from that run's ``sensor_key``), so the value
    averages over the instruments' future noise instead of holding the state's
    own (the default). The first action still reads the given ``obs``, with
    the state's own noise, and every reading after ``t`` is fresh, so a
    reading held over several steps can change inside its hold. A policy
    started afresh then runs its ``start`` on each run's own state, so one
    keyed by :func:`episode_key` draws its own noise in each run too. ``charge=False`` leaves
    out the edge charge, so the value is the remaining scored cost alone, as a
    critic trained on the reward sees it."""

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
        resample_noise: bool = False,
        charge: bool = True,
    ):
        pol = self.policy = _as_policy(_of(policy, scenario))
        env, params, a, b, T, stock, credit, keyed = _to_go(
            task, scenario, _plant(plant)
        )
        stock = stock if charge else None  # the reward's own cost, no edge charge
        self.T, self.t_min, self.episodes = T, int(t_min), episodes
        self.stock, self.params, self.population = stock, params, population
        self.task, self.credit, self.charge = task, credit, charge
        if not 0 <= self.t_min <= T:
            raise ValueError(f"t_min must lie in [0, {T}]")
        if resample_noise and not hasattr(states, "sensor_key"):
            raise ValueError(f"{task}'s states hold no sensor_key to draw afresh")
        H = max(T - self.t_min, 1)
        end_inside = stock is not None and b < T
        # A fresh policy starts on each run's own state, so a start that reads
        # the state (an episode_key) sees the run's own sensor_key.
        self._start_inside = resample_noise and pol.start is not None
        # A hidden plant keeps its own noise operators' key in the state's
        # memory, folded from the reset's key: a fresh path redraws it too.
        replant = resample_noise and "_key" in (getattr(states, "transfer", None) or {})
        if replant:
            from target_gym.transfer.plants import _PLANT

        def one(theta, state, ob, mem, t0, before, key, fresh):
            if resample_noise:
                noise = jax.random.fold_in(key, _NOISE)
                state = state.replace(sensor_key=noise)
            if replant:
                plant_key = jax.random.key_data(jax.random.fold_in(noise, _PLANT))
                state = state.replace(transfer={**state.transfer, "_key": plant_key})
            if self._start_inside:
                began = pol.start(theta, mem, state)
                mem = jax.tree.map(lambda n, o: jnp.where(fresh, n, o), began, mem)

            def body(c, j):
                ob, state, mem, cost, ahead, end, tripped = c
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
                if end_inside:  # and after the window's last step
                    end = jnp.where(live & (k == b - 1), stock(state_n, params), end)
                trip = info.get("tripped", False) if isinstance(info, dict) else False
                tripped = tripped | (live & jnp.asarray(trip, bool))
                return (ob_n, state_n, mem_n, cost, ahead, end, tripped), None

            init = (ob, state, mem, jnp.float32(0.0), before, before, jnp.bool_(False))
            out, _ = jax.lax.scan(body, init, jnp.arange(H))
            last_obs, last, last_memory, cost, ahead, end, tripped = out
            charge = jnp.float32(0.0)
            if stock is not None:
                # Before the window the store at its start still lies ahead.
                final = end if end_inside else stock(last, params)
                lost = jnp.where(t0 <= a - 1, ahead, before) - final
                lost = lost if credit else jnp.maximum(lost, 0.0)
                charge = jnp.where(t0 < b, lost, 0.0)
            return (cost + charge) / (b - a), tripped

        run = jax.vmap(one, in_axes=(None, None, None, None, None, None, 0, None))
        run = jax.vmap(run, in_axes=(None, 0, 0, 0, 0, 0, 0, None))
        if population is not None:
            run = jax.vmap(run, in_axes=(0, None, None, 0, None, None, None, None))
        n = int(jax.tree.leaves(states)[0].shape[0])
        self.n = n
        _check_count(n * episodes)
        mem = self._memory(theta, memory, states)
        t = jnp.full((n,), self.t_min, jnp.int32)
        start = jnp.zeros(n, jnp.float32)
        keys = jnp.zeros((n, episodes, 2), jnp.uint32)
        fresh = jnp.bool_(memory is None)
        self.compiled = (
            jax.jit(run).lower(theta, states, obs, mem, t, start, keys, fresh).compile()
        )

    def _memory(self, theta, memory, states):
        """Each state's memory, per member under a population: ``memory``, or
        the policy started afresh at each state (its reset, then its start)."""
        n, pol, P = self.n, self.policy, self.population
        if memory is not None:
            if P is None:
                return memory
            return jax.tree.map(lambda m: jnp.stack([m] * P), memory)
        if self._start_inside:  # each run starts on its own state (see one)
            start = None
        else:
            start = (
                None if pol.start is None else jax.vmap(pol.start, in_axes=(None, 0, 0))
            )
        if P is None:
            mem = jax.tree.map(lambda m: jnp.stack([m] * n), pol.reset(theta))
            return mem if start is None else start(theta, mem, states)
        per = jax.vmap(pol.reset)(theta)
        mem = jax.tree.map(lambda m: jnp.repeat(m[:, None], n, axis=1), per)
        if start is None:
            return mem
        return jax.vmap(start, in_axes=(0, 0, None))(theta, mem, states)

    def __call__(
        self, theta, states, obs, t, memory=None, seed=0, start_value=None
    ) -> StateValues:
        """The values of ``states`` (seen as ``obs``) before steps ``t`` (one
        per state, or one for all), on weights ``theta``. ``memory`` is each
        state's policy carry (by default the policy starts afresh there).
        ``start_value`` is the store at the window's start, for an uncredited
        edge charge read past the window's start (by default each state's
        own; refused where the charge is credited). The same ``seed``, the
        same step keys."""
        n, T = self.n, self.T
        t = np.broadcast_to(np.asarray(t, np.int32), (n,))
        if t.min() < self.t_min or t.max() > T:
            raise ValueError(f"t must lie in [{self.t_min}, {T}] for this evaluator")
        _check_start_value(self.task, self.credit, start_value, self.charge)
        if self.stock is not None and start_value is None:
            start_value = jax.vmap(self.stock, in_axes=(0, None))(states, self.params)
        start = np.zeros(n, np.float32) if start_value is None else start_value
        start = np.broadcast_to(np.asarray(start, np.float32), (n,))
        seeds = _seeds(seed, 0, n * self.episodes)
        keys = _keys(seeds).reshape(n, self.episodes, 2)
        mem = self._memory(theta, memory, states)
        fresh = jnp.bool_(memory is None)
        c, tr = self.compiled(theta, states, obs, mem, t, start, keys, fresh)
        c, tr = np.asarray(c, float), np.asarray(tr)
        se = (
            c.std(axis=-1, ddof=1) / np.sqrt(c.shape[-1])
            if c.shape[-1] > 1
            else np.zeros(c.shape[:-1])
        )
        return StateValues(c.mean(axis=-1), se, tr.mean(axis=-1))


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
    resample_noise: bool = False,
    charge: bool = True,
) -> list[Value]:
    """:func:`value_at` for a batch: ``states``, ``obs`` (and ``memory``,
    ``start_value``, ``t`` where given per state) carry a leading axis, run in
    one compiled program. Returns one ``Value`` per state. Each call compiles
    its program: for repeated calls build a :class:`StateEvaluator` once."""
    t_min = int(np.min(np.asarray(t)))
    sev = StateEvaluator(
        task, policy, None, scenario, states, obs, t_min=t_min, memory=memory,
        plant=plant, episodes=episodes, resample_noise=resample_noise, charge=charge,
    )  # fmt: skip
    mean, se, rate = sev(None, states, obs, t, memory, seed, start_value)
    return [
        Value(float(m), float(e), episodes, "mc", trip_rate=float(r), df=episodes - 1)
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
    resample_noise: bool = False,
    replay_seed: int | None = None,
    seed_set: int | None = None,
    charge: bool = True,
) -> Value:
    """The value of simulator state ``state``, seen as ``obs``, before step
    ``t`` of ``scenario``: the expected remaining scored cost to the window's
    end, plus the remaining edge charge, over the window's length (``value``'s
    units), from ``episodes`` runs on fresh step keys. Undiscounted, over a
    finite window, and indexed by time: ``t`` matters, though no observation
    shows it (docs: "The value of a state" converts it to a differential or
    discounted critic's quantity; :func:`differential`).

    ``memory`` is the policy's carry there; by default the policy starts
    afresh at ``state`` (its reset, then its ``start`` on the state), which is
    the value of handing over to a restarted controller, not of the one that
    ran to ``t``. Where the edge charge is not credited and ``t`` is past the
    window's start, ``start_value`` is the store at the window's start (by
    default ``state``'s own); where the charge is credited it is refused
    (ValueError). Params whose episodes end at a trip (``continuing=False``)
    are refused too. It is the value given the whole state, hidden
    parts included, the measurement-noise path (``sensor_key``) among them;
    ``resample_noise`` averages over that noise instead (the first action
    still reads ``obs``, so a reading held across ``t`` can change inside its
    hold; :class:`StateEvaluator`). ``charge=False``
    leaves out the edge charge ``C_t``: the reward carries none, so a critic
    trained on it learns the remaining scored cost alone (a task without an
    edge charge gives the same value either way).

    ``replay_seed=i`` (formerly ``seed_set``) replays exactly the rest of seed
    ``i``'s own episode, as ``tg.score`` runs it, for a state taken from that
    episode: one run, se 0. It is that path's remaining cost, not an
    expectation."""
    replay = replay_seed if replay_seed is not None else seed_set
    if replay is not None:
        return _replay(
            task, _of(policy, scenario), state, obs, int(t), scenario, memory,
            _plant(plant), replay, start_value, charge,
        )  # fmt: skip
    batch = jax.tree.map(lambda x: jnp.asarray(x)[None], (state, obs))
    mem = (
        None if memory is None else jax.tree.map(lambda m: jnp.asarray(m)[None], memory)
    )
    sv = None if start_value is None else jnp.asarray(start_value)[None]
    return values_at(
        task, policy, batch[0], batch[1], jnp.asarray(t)[None], scenario,
        memory=mem, plant=plant, episodes=episodes, seed=seed, start_value=sv,
        resample_noise=resample_noise, charge=charge,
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
    # ``_overriding`` counts normal elements only: the step entry's index among
    # them, checked by moving the field through the override itself.
    d = next(d for d in log if d["start"] <= e_s[0] < d["start"] + d["size"])
    if d["kind"] != "normal":
        raise RuntimeError(f"{field}'s step draw is a {d['kind']}, not a normal")
    normal = sum(
        x["size"] for x in log if x["kind"] == "normal" and x["start"] < d["start"]
    )
    normal += e_s[0] - d["start"]
    with _overriding(normal, 1.0):
        moved = f(env.step_env(jax.random.PRNGKey(1), base, action, params)[1])
    if abs(moved - after - sd * np.sqrt(1.0 - phi**2)) > 1e-3 * abs(sd):
        raise RuntimeError(f"{field}: the override does not reach its innovation")
    return e_r[0], normal, float(phi)


# --- the compiled evaluator ------------------------------------------------------


class Policy(NamedTuple):
    """A policy with weights: ``step(theta, memory, obs) -> (action, memory)``,
    ``reset(theta) -> memory`` for one episode, and optionally ``start(theta,
    memory, state) -> memory``, read once at the reset. Weights are data to
    :class:`Evaluator`, so new weights compile nothing."""

    step: Callable
    reset: Callable
    start: Callable | None = None


#: The tag ``episode_key`` folds into a state's ``sensor_key`` before its salt,
#: ASCII "PLCY" like base's ``_SENSORS`` and ``_ACTUATOR``: the readings key
#: their noise as ``fold_in(fold_in(sensor_key, stream), update)`` on small
#: stream indices, so a policy keyed on the salt alone would repeat a reading's
#: noise (re-audit 2 of 2026-12-26).
_POLICY = 0x504C4359


def episode_key(state, salt: int = 0):
    """A key of the episode's own for a policy that draws noise, read in its
    ``start`` at the reset (``Policy.reset`` takes no key, so a key fixed there
    repeats one noise path in every episode and the error leaves that noise
    out). It is ``fold_in(fold_in(state.sensor_key, tag), salt)`` where the
    state holds a sensor key (every task but the reactor's stream), the tag
    keeping its noise apart from every reading's; otherwise it is a key
    folded from a hash of the reset state's values. The same state gives the
    same key, so the same ``seed`` reruns the same noise. From one state, as in
    :func:`value_at`, the runs share the state's key: pass
    ``resample_noise=True`` there to give each run its own."""
    key = getattr(state, "sensor_key", None)
    if key is not None:
        return jax.random.fold_in(jax.random.fold_in(key, _POLICY), salt)
    h = jnp.uint32(0x9E3779B9)
    for i, x in enumerate(jax.tree.leaves(state)):
        x = jnp.ravel(jnp.asarray(x))
        if jnp.issubdtype(x.dtype, jnp.floating):
            bits = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
        else:
            bits = x.astype(jnp.uint32)
        odd = jnp.arange(bits.size, dtype=jnp.uint32) * jnp.uint32(2) + jnp.uint32(1)
        h = h * jnp.uint32(0x01000193) + jnp.sum(bits * odd) + jnp.uint32(i)
    return jax.random.fold_in(jax.random.PRNGKey(salt), h)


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


def _evaluator_method(task, method, scenario):
    """The Evaluator's method: under ``"auto"`` a seed-set pick runs ``"mc"``,
    since the Evaluator draws fresh episodes (no task's ``auto`` is a seed set
    since wind_turbine moved to MC on 2026-12-25)."""
    picked = _method(task, method, scenario)
    return "mc" if picked == "seed_set" and method == "auto" else picked


class Evaluator:
    """Certified values compiled once, for probes beside training.

    Built for a task, a policy, its weights' shape (``theta``, None for a fixed
    controller), scenarios (all by default) and hidden plants: every program is
    traced and compiled here, ahead of time. A call, ``ev(theta, seed)``, only
    runs them: new weights, seeds and plants compile nothing. The same ``seed``
    reuses the same points and keys, so two checkpoints' values are paired on
    common random numbers. With ``population=P``, ``theta`` carries a leading
    axis of P members, all run in one call. A mapping gives each scenario its
    own policy. Under ``"auto"``, a seed-set pick runs ``"mc"``.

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
        episodes: int | Mapping[str, int] = 256,
        replicates: int = 8,
        population: int | None = None,
    ):
        self.task, self.method = task, method
        self.plants = [_plant(p) for p in plants]
        self.episodes, self.replicates, self.population = (
            episodes,
            replicates,
            population,
        )
        shares = weights(task)
        self.scenarios = list(scenarios or shares)
        _counts_cover(episodes, self.scenarios)
        self.counts = {s: _count(episodes, s) for s in self.scenarios}
        self.policy = {s: _as_policy(_of(policy, s)) for s in self.scenarios}
        total = sum(shares[s] for s in self.scenarios)
        self.shares = {s: shares[s] / total for s in self.scenarios}
        self.methods = {s: _evaluator_method(task, method, s) for s in self.scenarios}
        self.modes = {s: _mode(m) for s, m in self.methods.items()}
        for s, (points, _, kl) in self.modes.items():
            if kl and (points != "rqmc" or task not in SLOW_NOISE):
                raise ValueError(
                    f"{task} {self.methods[s]!r}: '+kl' runs under 'rqmc' on a "
                    f"task with slow noise: {', '.join(sorted(SLOW_NOISE))}"
                )
            _draw(1, points, self.counts[s], replicates, 0)  # checks the split
        labels = set(self.methods.values())
        self.label = labels.pop() if len(labels) == 1 else "auto"
        self._logs = {}  # under RQMC with plants: the draws they share
        self._draw_logs = {}  # each reset's draws, by scenario and params
        self._programs = {}
        for s in self.scenarios:
            hidden = self._build(s, self.plants, theta) if self.plants else None
            self._programs[s] = (self._build(s, None, theta), hidden)

    def _stack(self, scenario, plants):
        """``(env, P, a, b, T, stock, credit, keyed)`` for ``plants`` in one
        program: their params stacked, refused (ValueError) unless they share
        the first plant's environment and params layout and, under RQMC, the
        design model's reset draws."""
        parts = [_to_go(self.task, scenario, p) for p in plants]
        env, first = parts[0][0], parts[0][1]
        built = self.plants[0].env if self.plants else plants[0].env
        for i, (p, q) in enumerate(zip(plants, parts)):
            same = p.env == built
            if not same or jax.tree.structure(q[1]) != jax.tree.structure(first):
                raise ValueError(
                    f"plant {i} is not run by the same environment as plant 0 "
                    "(another split or task): build an Evaluator per split"
                )
        if self.modes[scenario][0] == "rqmc":
            log = _joint_draws(
                self._reset_draws(scenario, *_to_go(self.task, scenario, None)[:2]),
                [self._reset_draws(scenario, q[0], q[1]) for q in parts],
            )
            built = self._logs.setdefault(scenario, log)
            if any(b["inert"] and not d["inert"] for b, d in zip(built, log)):
                raise ValueError(
                    "these plants use reset draws the evaluator was built to hold "
                    "fixed: build an Evaluator with them"
                )
        P = jax.tree.map(lambda *x: jnp.stack(x), *[q[1] for q in parts])
        return (env, P) + parts[0][2:]

    def _reset_draws(self, scenario, env, params):
        """``reset_draws(env, params)``, run once per scenario and distinct
        params (a call that swaps plants in meets the same ones again)."""
        leaves = tuple(np.asarray(x).tobytes() for x in jax.tree.leaves(params))
        key = (scenario, id(env), jax.tree.structure(params), leaves)
        if key not in self._draw_logs:
            self._draw_logs[key] = (env, reset_draws(env, params))
        return self._draw_logs[key][1]

    def _build(self, scenario, plants, theta):
        pol, n = self.policy[scenario], self.counts[scenario]
        points, anti, kl = self.modes[scenario]
        if plants is None:
            env, P, a, b, T, stock, credit, keyed = _to_go(self.task, scenario, None)
        else:
            env, P, a, b, T, stock, credit, keyed = self._stack(scenario, plants)
        one_params = P if plants is None else jax.tree.map(lambda x: x[0], P)
        log = []
        if points == "rqmc":
            log = self._logs.get(scenario) or reset_draws(env, one_params)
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
        # The store's value after the window's last step: read inside the scan
        # when the window ends before the episode (hvac's tail days).
        end_inside = stock is not None and b < T

        def episode(theta, p, u, key):
            if not anti:
                return rollout(theta, p, u, key, False)
            c1, t1 = rollout(theta, p, u, key, False)
            c2, t2 = rollout(theta, p, u, key, True)
            f32 = jnp.float32
            return 0.5 * (c1 + c2), 0.5 * (t1.astype(f32) + t2.astype(f32))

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
            if mirror:  # the reset's reading opens the twin's mirrored noise path
                with mirrored():
                    obs = env.get_obs(state, p)
            mem = pol.reset(theta)
            if pol.start is not None:
                mem = pol.start(theta, mem, state)
            before = jnp.float32(0.0) if stock is None else stock(state, p)

            def body(c, k):
                obs, state, mem, cost, before, after, tripped = c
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
                if end_inside:
                    after = jnp.where(k == b - 1, stock(state, p), after)
                trip = info.get("tripped", False) if isinstance(info, dict) else False
                return (obs, state, mem, cost, before, after, tripped | trip), None

            init = (obs, state, mem, jnp.float32(0.0), before, before, jnp.bool_(False))
            (_, last, _, cost, before, after, tripped), _ = jax.lax.scan(
                body, init, jnp.arange(T)
            )
            if stock is not None:
                lost = before - (after if end_inside else stock(last, p))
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

    def __call__(self, theta, seed: int = 0, plants=None):
        """Runs the compiled programs on weights ``theta`` (None for a fixed
        controller) and ``seed``: the same seed, the same points and keys.
        ``plants`` swaps in as many other plants as the Evaluator was built
        with, of the same split, as data: nothing compiles."""
        if plants is not None:
            plants = [_plant(p) for p in plants]
            if len(plants) != len(self.plants):
                raise ValueError(
                    f"built for {len(self.plants)} plants, given {len(plants)}"
                )
        out = {}
        for s, (design, hidden) in self._programs.items():
            n, d = self.counts[s], len(design[3])
            if self.modes[s][0] == "rqmc":  # the same seeds as value's RQMC
                u, ss = _draw(d + design[4], "rqmc", n, self.replicates, seed)
            else:
                u, ss = None, _seeds(seed, 0, n)
            keys = _keys(ss)

            def run(prog, P=None):
                compiled, P0, width, live, extra = prog
                full = np.full((n, width + extra), 0.5, np.float32)
                if u is not None:
                    full[:, live] = u[:, :d]
                    full[:, width:] = u[:, d:]
                c, t = compiled(theta, P0 if P is None else P, full, keys)
                return np.asarray(c, float), np.asarray(t)

            if hidden is not None and plants is not None:
                P = self._stack(s, plants)[1]
                if jax.tree.structure(P) != jax.tree.structure(hidden[1]):
                    raise ValueError("these plants' params do not fit the program")
                out[s] = (run(design), run(hidden, P))
            else:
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
