"""Env-stepping throughput for the GPU study (docs/proposals/gpu-warp-study.md).

Times a jitted ``lax.scan`` of a vmapped step over ``batch`` environments. Keys
and uniform actions are drawn inside the loop, so memory does not grow with
the run's length, and the observation, reward, done flag and measured reward
are summed per lane so the compiler keeps them. Three modes:

- ``step``: gymnax's ``step``, which computes a reset every step and keeps it
  where an episode ended; what an RL loop pays today.
- ``step_env``: ``step_env`` alone. The trip restart (``base.failure_kernel``)
  still computes a fresh plant every step.
- ``plant``: ``step_env`` with the restart's fresh plant not computed, the
  work a per-world kernel would do on a step with no trip.
- ``compact``: ``plant``, then a reset of at most ``batch // 64`` worlds
  (those whose episode ended or tripped, found with ``jnp.nonzero``) scattered
  back: the JAX-only way to pay for resets only where they happen.
- ``compact_cond``: ``compact`` inside a batch-level ``lax.cond``, skipped on
  steps where no world needs a reset.

Prints one JSON line per batch size: steps/s (best of three timed groups of at
least ``--min-seconds``) and the compile time.

    python bench_step.py --env wind_turbine --mode step --batch 100 1000 100000
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp


def skip_restart():
    """Replace ``base.failure_kernel`` by one that never computes the restart's
    fresh plant: the state stays the proposal (``plant`` mode)."""
    import target_gym.base as base

    def failure_kernel(env, key, state, new_state, params):
        tripped = env.is_terminated(new_state, params)
        continuing = jnp.asarray(getattr(params, "continuing", False), bool)
        return new_state, tripped, new_state, tripped & ~continuing

    base.failure_kernel = failure_kernel


_SCAN = jax.lax.scan


def unroll_inner(limit=32):
    """Make every ``lax.scan`` of at most ``limit`` steps unroll fully: the
    plants' sub-step loops then compile into the step instead of nested
    ``while`` loops. The rollout's own scan calls the saved original."""

    def scan(f, init, xs=None, length=None, **kw):
        n = length if length is not None else len(jax.tree.leaves(xs)[0])
        if n <= limit:
            kw["unroll"] = True
        return _SCAN(f, init, xs, length, **kw)

    jax.lax.scan = scan


def compacted(env, vstep, batch, k, skip_when_none=False):
    """``vstep`` followed by a reset of the (at most ``k``) worlds that ended
    or tripped, gathered by index and scattered back."""
    vreset = jax.vmap(env.reset_env, in_axes=(0, None))

    def step(keys, state, actions, params):
        obs, state, reward, done, info = vstep(keys, state, actions, params)
        limit = getattr(params, "max_steps_in_episode", 1 << 30)
        need = done | info["tripped"] | (state.time >= limit)

        def reset(obs, state):
            idx = jnp.nonzero(need, size=k, fill_value=batch)[0]
            obs_r, fresh = vreset(keys[jnp.minimum(idx, batch - 1)], params)
            state = jax.tree.map(
                lambda a, b: a.at[idx].set(b, mode="drop"), state, fresh
            )
            return obs.at[idx].set(obs_r, mode="drop"), state

        if skip_when_none:
            obs, state = jax.lax.cond(
                jnp.any(need), reset, lambda o, s: (o, s), obs, state
            )
        else:
            obs, state = reset(obs, state)
        return obs, state, reward, done | need, info

    return step


def build(name, mode, batch, steps):
    from target_gym.registry import REGISTRY

    spec = REGISTRY[name]
    env, params = spec.make_env(), spec.make_test_params()
    space = env.action_space(params)
    shape = tuple(space.shape)
    low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float32), shape)
    high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float32), shape)
    fn = env.step if mode == "step" else env.step_env
    vstep = jax.vmap(fn, in_axes=(0, 0, 0, None))
    if mode.startswith("compact"):
        vstep = compacted(
            env, vstep, batch, max(8, batch // 64), mode == "compact_cond"
        )

    def body(carry, _):
        state, acc, key = carry
        key, k_env, k_act = jax.random.split(key, 3)
        keys = jax.random.split(k_env, batch)
        actions = jax.random.uniform(k_act, (batch, *shape), minval=low, maxval=high)
        # step: (obs, state, reward, terminated, truncated, info); step_env: 5.
        out = vstep(keys, state, actions, params)
        obs, state, reward, done, info = out[0], out[1], out[2], out[3], out[-1]
        acc = (
            acc
            + jnp.sum(obs.reshape(batch, -1), axis=1)
            + reward
            + done
            + info["measured_reward"]
        )
        return (state, acc, key), None

    def run(state, acc, key):
        (state, acc, key), _ = _SCAN(body, (state, acc, key), None, steps)
        return state, acc, key

    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    _, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    return jax.jit(run, donate_argnums=(0, 1)), state


def profiler_api():
    """libcudart's profiler start and stop, so ``nsys --capture-range=
    cudaProfilerApi`` records the timed calls only, not compilation."""
    import ctypes
    import glob
    import sys

    found = glob.glob(
        f"{sys.prefix}/lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*"
    )
    if not found:  # a CPU-only venv: nothing to mark

        class Off:
            def cudaProfilerStart(self):
                pass

            def cudaProfilerStop(self):
                pass

        return Off()
    return ctypes.CDLL(found[0])


def measure(name, mode, batch, steps, min_seconds, calls=0):
    run, state = build(name, mode, batch, steps)
    acc, key = jnp.zeros(batch, jnp.float32), jax.random.PRNGKey(1)
    t0 = time.perf_counter()
    state, acc, key = jax.block_until_ready(run(state, acc, key))
    compile_s = time.perf_counter() - t0
    if calls:  # a fixed number of calls, for a profiler's per-step counts
        cudart = profiler_api()
        cudart.cudaProfilerStart()
        t0 = time.perf_counter()
        for _ in range(calls):
            state, acc, key = jax.block_until_ready(run(state, acc, key))
        dt = time.perf_counter() - t0
        cudart.cudaProfilerStop()
        return {"env": name, "mode": mode, "batch": batch, "steps": steps,
                "calls": calls + 1, "steps_per_s": calls * steps * batch / dt}  # fmt: skip
    best = 0.0
    for _ in range(3):
        calls, t0 = 0, time.perf_counter()
        while True:
            state, acc, key = run(state, acc, key)
            calls += 1
            jax.block_until_ready(acc)
            dt = time.perf_counter() - t0
            if dt >= min_seconds:
                break
        best = max(best, calls * steps * batch / dt)
    assert bool(jnp.all(jnp.isfinite(acc))), "non-finite rollout"
    return {
        "env": name,
        "mode": mode,
        "batch": batch,
        "steps": steps,
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "steps_per_s": best,
        "compile_s": compile_s,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument(
        "--mode",
        choices=("step", "step_env", "plant", "compact", "compact_cond"),
        default="step",
    )
    ap.add_argument("--batch", type=int, nargs="+", default=[100, 1000, 10000])
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--calls", type=int, default=0, help="fixed calls (profiling)")
    ap.add_argument("--unroll-inner", action="store_true")
    args = ap.parse_args()
    if args.mode in ("plant", "compact", "compact_cond"):
        skip_restart()
    if args.unroll_inner:
        unroll_inner()
    for batch in args.batch:
        try:
            row = measure(
                args.env, args.mode, batch, args.steps, args.min_seconds, args.calls
            )
            row["unroll_inner"] = args.unroll_inner
        except Exception as exc:  # noqa: BLE001 - report and go on
            row = {
                "env": args.env,
                "mode": args.mode,
                "batch": batch,
                "error": repr(exc)[:300],
            }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
