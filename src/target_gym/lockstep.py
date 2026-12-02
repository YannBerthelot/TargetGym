"""Episodes of a host MPC stepped in lockstep, their solves batched (opt-in).

A record's MPC line runs each episode on the host, one solve at a time
(``scorecard.host_episode``). The episodes of one scenario are independent and
plan on one model, so B of them can share each solve: :class:`Batch` runs B
episodes side by side, each through the path ``tg.score`` takes, and every
solve and replay certificate of the shared solver (``oracles.Shooting``'s
``solve`` and ``resolve``, ``oracles.Oracle``'s replay) that the episodes ask
for at the same time runs as one ``jax.vmap`` of it.

- Each episode runs in a thread of its own, one thread at a time
  (:class:`Lockstep`), so the order of everything is fixed. A call waits until
  every other episode waits too or has ended; then the calls of one function
  on arguments of one shape run as one vmapped call, padded to a size in
  ``sizes`` with copies of the first, and each episode gets its own answer.
- Control flow stays each episode's: a cold retry (G11), K7's rungs, a trip's
  restart and a shorter last horizon are the episode's own calls. A batched
  while loop runs to its slowest lane; the others' answers are kept as their
  last iteration left them (``jax.lax.while_loop`` under ``vmap``).
- The policies must be built alike, by one builder on one configuration: the
  vmapped function is the first policy's, and every policy's per-episode state
  reaches it as arguments. They share the first one's estimator, which keeps no
  state of its own (``estimation.Estimator``).

Where it pays (measured on bob, 2026-11-30): on a GPU, time and memory (wind
2.3x to 2.6x faster an episode at B 4 to 16); on a CPU, memory only. There the
solve is compute-bound, a call of B lanes costs about B serial ones, and the
lanes wait for the slowest, so an episode runs as fast as alone or slower, in
2.5 to 7 times less memory.

What it does not keep: bit-identity with the serial path. A vmapped kernel may
round otherwise than the unbatched one, so a solve can stop at another point
within the solver's tolerance. A result is reproducible on one CPU at one batch
size, as the serial path's is on one CPU.
"""

from __future__ import annotations

import functools
import threading
import time

import jax
import jax.numpy as jnp

from target_gym.estimation import Estimator
from target_gym.oracles.controller import Oracle
from target_gym.oracles.shooting import Shooting

#: Each episode's thread stack: XLA compiles on the calling thread.
STACK = 256 * 2**20
#: Where the types of objects that hold no policy part come from.
_LIBRARIES = {"builtins", "functools", "jax", "jaxlib", "numpy", "scipy", "flax"}


class _Raised:
    def __init__(self, error):
        self.error = error


class Lockstep:
    """``lanes`` jobs run as threads taking turns; ``lane_fn`` calls batched.

    ``sizes``: the batch sizes a group of waiting calls is padded to, the
    smallest that holds it (default: ``lanes`` alone, one compile a function).
    ``calls`` lists each batched call: its function, lanes, size and seconds.
    """

    def __init__(self, lanes: int, sizes=None):
        self.n = int(lanes)
        self.sizes = tuple(sorted(sizes or (self.n,)))
        if self.sizes[-1] < self.n:
            raise ValueError(f"sizes {self.sizes} cannot hold {self.n} lanes")
        self._go = [threading.Semaphore(0) for _ in range(self.n)]
        self._back = threading.Semaphore(0)
        self._waiting, self._orders, self._answers = {}, {}, {}
        self._batched: dict = {}
        self.calls: list[dict] = []

    def lane_fn(self, lane: int, kind, fn):
        """``fn`` as job ``lane`` calls it: batched with the calls of the same
        ``kind`` that wait with it. ``kind`` names the function: calls of one
        kind all run the first caller's ``fn``."""

        def call(*args, **kwargs):
            return self._wait(lane, kind, fn, args, kwargs)

        return call

    def _wait(self, lane, kind, fn, args, kwargs):
        leaves, tree = jax.tree_util.tree_flatten((args, kwargs))
        leaves = [jnp.asarray(x) for x in leaves]  # in the caller's x64 mode
        shapes = tuple((x.shape, x.dtype) for x in leaves)
        self._waiting[lane] = ((kind, tree, shapes), fn, leaves, tree)
        while True:
            self._back.release()
            self._go[lane].acquire()
            group = self._orders.pop(lane, None)
            if group is None:
                break
            self._execute(group)  # on this thread: its JAX config is the callers'
        out = self._answers.pop(lane)
        if isinstance(out, _Raised):
            raise out.error
        return out

    def _execute(self, group):
        key, fn, first, tree = self._waiting[group[0]]
        size = next(s for s in self.sizes if s >= len(group))
        rows = [self._waiting[i][2] for i in group]
        rows += [first] * (size - len(group))
        stacked = [jnp.stack(column) for column in zip(*rows)]
        if (key, size) not in self._batched:
            self._batched[key, size] = jax.jit(
                jax.vmap(lambda a, k: fn(*a, **k))
            )  # fmt: skip
        t0 = time.perf_counter()
        try:
            args, kwargs = jax.tree_util.tree_unflatten(tree, stacked)
            out = jax.block_until_ready(self._batched[key, size](args, kwargs))
            answers = [
                jax.tree_util.tree_map(lambda a, j=j: a[j], out)
                for j in range(len(group))
            ]
        except Exception as error:  # every lane of the group gets it
            answers = [_Raised(error)] * len(group)
        self.calls.append({
            "kind": key[0], "lanes": len(group), "size": size,
            "seconds": time.perf_counter() - t0,
        })  # fmt: skip
        self._answers.update(zip(group, answers))

    def run(self, jobs) -> list:
        """Run ``jobs`` (callables, at most ``lanes``) to their ends; their
        results in order, or the first job's error, in job order."""
        if len(jobs) > self.n:
            raise ValueError(f"{len(jobs)} jobs for {self.n} lanes")
        n, results, errors, done = len(jobs), {}, {}, set()

        def main(i):
            self._go[i].acquire()
            try:
                results[i] = jobs[i]()
            except BaseException as error:  # handed to the caller of run
                errors[i] = error
            finally:
                done.add(i)
                self._back.release()

        old = threading.stack_size(STACK)
        try:
            threads = [
                threading.Thread(target=main, args=(i,), daemon=True) for i in range(n)
            ]
            for t in threads:
                t.start()
        finally:
            threading.stack_size(old)
        while len(done) < n:
            for i in range(n):  # each runs until it waits or ends
                if i not in done and i not in self._waiting:
                    self._go[i].release()
                    self._back.acquire()
            if errors:
                raise errors[min(errors)]
            groups: dict = {}
            for i in sorted(self._waiting):
                groups.setdefault(self._waiting[i][0], []).append(i)
            for group in groups.values():
                self._orders[group[0]] = group
                self._go[group[0]].release()
                self._back.acquire()
                for i in group:
                    del self._waiting[i]
        for t in threads:
            t.join()
        if errors:
            raise errors[min(errors)]
        return [results[i] for i in range(n)]


def _parts(obj, path=(), seen=None, depth=5):
    """``(path, parent, name, part)`` for every solver, oracle and estimator
    reachable from ``obj`` through instance attributes of Python classes (not
    a function, a jitted one, a class or an array: their types are a library's)."""
    seen = set() if seen is None else seen
    for name, value in list(getattr(obj, "__dict__", {}).items()):
        home = type(value).__module__.split(".")[0]
        if id(value) in seen or depth <= 0 or not hasattr(value, "__dict__"):
            continue
        if home in _LIBRARIES or isinstance(value, type):
            continue
        seen.add(id(value))
        if isinstance(value, (Shooting, Oracle, Estimator)):
            yield path + (name,), obj, name, value
        if not isinstance(value, (Shooting, Estimator)):
            yield from _parts(value, path + (name,), seen, depth - 1)


class Batch:
    """``policies``, built alike (the module's docstring), run as lanes of one
    :class:`Lockstep`: their solver calls batched, their estimator the first
    one's. Keep one ``Batch`` per scenario: its compiled calls serve every
    ``episodes`` call on it."""

    def __init__(self, policies, sizes=None):
        self.policies = list(policies)
        self.lock = Lockstep(len(self.policies), sizes)
        found = [list(_parts(p)) for p in self.policies]
        first = {path: part for path, _, _, part in found[0]}
        for lane, parts in enumerate(found):
            if [p[0] for p in parts] != list(first):
                raise ValueError("the policies are not built alike")
            for path, parent, name, part in parts:
                self._tie(lane, path, parent, name, part, first[path])

    def _tie(self, lane, path, parent, name, part, model):
        fn = self.lock.lane_fn
        if isinstance(part, Estimator):
            setattr(parent, name, model)
        elif isinstance(part, Oracle):
            part._certify = fn(lane, ("replay", path), model._replay)
        else:  # the shared solver's problem
            if (part.n, part.S, part.nx) != (model.n, model.S, model.nx):
                raise ValueError(f"{'.'.join(path)}: the policies are not built alike")
            part.solve = fn(lane, ("solve", path), model._solve)
            resolve = functools.partial(model._solve, shift=False)
            part.resolve = fn(lane, ("resolve", path), resolve)

    def episodes(self, spec, params, seeds) -> list[dict]:
        """``scorecard.host_episode`` of each seed, on the first policies."""
        from target_gym import scorecard

        if len(seeds) > len(self.policies):
            raise ValueError(f"{len(seeds)} seeds for {len(self.policies)} policies")
        return self.lock.run([
            functools.partial(scorecard.host_episode, spec, params, policy, int(seed))
            for policy, seed in zip(self.policies, seeds)
        ])  # fmt: skip
