"""Throughput benchmark for the registered environments.

Reports steps per second for a vmapped, jitted, scanned rollout, the way an RL
loop drives these environments: gymnax's ``step`` with its auto-reset, a key of
its own for every environment and step, random actions inside the action space,
and everything ``step`` returns kept, so the compiler cannot drop the
observation or the reward and overstate the rate (``docs/performance.md``).

Usage
-----
    python -m target_gym.benchmark_speed                 # every environment
    python -m target_gym.benchmark_speed --envs hvac cstr
    python -m target_gym.benchmark_speed --batch 512 --steps 2000 --markdown
    python -m target_gym.benchmark_speed --profile --json profile.json

``--profile`` also times the compilation, and splits a step between the plant
and the auto-reset: the rate of ``step_env`` alone and of ``reset_env`` alone
(``MODES``), with each program's size in jaxpr equations.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import jax
import jax.numpy as jnp


def draws(env, params, key, steps: int, batch_size: int):
    """``(keys, actions)``: a key for every step and environment, ``(steps,
    batch_size, 2)``, and an action drawn uniformly inside the action space for
    each, ``(steps, batch_size, *action_shape)``."""
    space = env.action_space(params)
    shape = tuple(space.shape)
    k_steps, k_actions = jax.random.split(key)
    keys = jax.random.split(k_steps, steps * batch_size).reshape(steps, batch_size, -1)
    low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float32), shape)
    high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float32), shape)
    actions = jax.random.uniform(
        k_actions, (steps, batch_size) + shape, minval=low, maxval=high
    )
    return keys, actions


#: What a rollout times: gymnax's ``step`` with its auto-reset, the plant's
#: ``step_env`` alone, or ``reset_env`` alone (the state then passes through).
MODES = ("step", "step_env", "reset")


def _stepper(env, params, mode: str):
    """``(key, state, action) -> (obs, state, reward, terminated, truncated,
    info)`` for one environment, as ``mode`` steps it."""
    if mode == "step":
        return lambda k, s, a: env.step(k, s, a, params)
    if mode == "step_env":

        def plain(k, s, a):
            obs, s, reward, terminated, info = env.step_env(k, s, a, params)
            return obs, s, reward, terminated, jnp.zeros((), bool), info

        return plain
    if mode == "reset":

        def fresh(k, s, a):
            obs, new = env.reset_env(k, params)
            zero = jnp.zeros((), jnp.float32)
            return obs, s, zero, zero, zero, jax.tree.leaves(new)

        return fresh
    raise ValueError(f"mode {mode!r} is not one of {MODES}")


def rollout(env, params, state, keys, actions, mode: str = "step"):
    """``(state, totals)``: gymnax's ``step`` (or ``mode``, of ``MODES``) on
    every environment of ``state``, one step per row of ``keys`` and
    ``actions`` (``draws``), and the sums of everything it returned: the
    observations, rewards, terminations, truncations and every array of
    ``info`` (for ``"reset"``, of the fresh state)."""
    step = jax.vmap(_stepper(env, params, mode))

    def body(carry, xs):
        state, totals = carry
        k, a = xs
        obs, state, reward, terminated, truncated, info = step(k, state, a)
        seen = {
            "obs": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": jax.tree.leaves(info),
        }
        totals = {
            name: totals[name] + sum(jnp.sum(x) for x in jax.tree.leaves(v))
            for name, v in seen.items()
        }
        return (state, totals), None

    zero = jnp.zeros((), jnp.float32)
    totals = dict.fromkeys(("obs", "reward", "terminated", "truncated", "info"), zero)
    (state, totals), _ = jax.lax.scan(body, (state, totals), (keys, actions))
    return state, totals


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def _measure(env, params, steps: int, batch_size: int, mode: str) -> dict:
    """``lower_s`` and ``compile_s``, the seconds to trace and lower the
    rollout and to compile it, and ``steps_per_s``, the best of three timed
    runs after one untimed run."""
    key = jax.random.PRNGKey(0)
    k_reset, k_run = jax.random.split(key)
    reset_keys = jax.random.split(k_reset, batch_size)
    _, state = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, params)
    keys, actions = draws(env, params, k_run, steps, batch_size)

    fn = jax.jit(lambda s, k, a: rollout(env, params, s, k, a, mode))
    lowered, lower_s = _timed(lambda: fn.lower(state, keys, actions))
    compiled, compile_s = _timed(lowered.compile)
    jax.block_until_ready(compiled(state, keys, actions))  # warm up

    best = 0.0
    for _ in range(3):
        _, dt = _timed(lambda: jax.block_until_ready(compiled(state, keys, actions)))
        best = max(best, steps * batch_size / dt)
    return {"lower_s": lower_s, "compile_s": compile_s, "steps_per_s": best}


def benchmark_env(env, params, steps: int = 1000, batch_size: int = 256) -> float:
    """Steps per second for ``batch_size`` environments run ``steps`` deep, the
    best of three timed runs of :func:`rollout` after one that compiles it."""
    return _measure(env, params, steps, batch_size, "step")["steps_per_s"]


def jaxpr_size(fn, *args) -> int:
    """Equations in the jaxpr of ``fn`` on ``args``, counting those inside
    every loop, branch and nested call once per place they appear."""

    def count(jaxpr) -> int:
        n = 0
        for eqn in jaxpr.eqns:
            n += 1
            for value in eqn.params.values():
                for sub in value if isinstance(value, (list, tuple)) else (value,):
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        n += count(inner)
        return n

    return count(jax.make_jaxpr(fn)(*args).jaxpr)


def profile_env(env, params, steps: int = 1000, batch_size: int = 256) -> dict:
    """``{mode: _measure(...)}`` for each of ``MODES``, and ``jaxpr_eqns``, the
    sizes of one environment's ``step_env`` and ``reset_env``."""
    row = {mode: _measure(env, params, steps, batch_size, mode) for mode in MODES}
    key = jax.random.PRNGKey(0)
    _, state = jax.eval_shape(env.reset_env, key, params)
    action = jax.ShapeDtypeStruct(env.action_space(params).shape, jnp.float32)
    row["jaxpr_eqns"] = {
        "step_env": jaxpr_size(env.step_env, key, state, action, params),
        "reset_env": jaxpr_size(env.reset_env, key, params),
    }
    return row


def machine(steps: int, batch_size: int) -> dict:
    """What a rate depends on besides the code: versions, device, threads."""

    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        names = [ln for ln in open("/proc/cpuinfo") if ln.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    device = jax.devices()[0]
    return {
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__ if hasattr(jax.lib, "__version__") else None,
        "python": sys.version.split()[0],
        "device": f"{device.platform}: {device.device_kind}",
        "cpu": cpu,
        "commit": git("rev-parse", "HEAD"),
        "steps": steps,
        "batch": batch_size,
        "env": {
            k: os.environ.get(k)
            for k in (
                "XLA_FLAGS",
                "LAB_CPUS",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    from target_gym.registry import REGISTRY, all_specs

    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="*", default=[s.name for s in all_specs()])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--markdown", action="store_true", help="emit a README cell")
    ap.add_argument(
        "--profile",
        action="store_true",
        help="also time compilation, step_env and reset_env",
    )
    ap.add_argument("--json", help="write the rows and the machine to this file")
    args = ap.parse_args()

    results, rows = {}, {}
    meta = machine(args.steps, args.batch)
    for name in args.envs:
        spec = REGISTRY[name]
        env = spec.make_env()
        # The scored configuration, its episodes ending and resetting as they do
        # in training.
        params = spec.make_test_params()
        try:
            if args.profile:
                row = profile_env(env, params, steps=args.steps, batch_size=args.batch)
                rate = row["step"]["steps_per_s"]
            else:
                rate = benchmark_env(
                    env, params, steps=args.steps, batch_size=args.batch
                )
                row = {"step": {"steps_per_s": rate}}
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  {name:22s} FAILED: {exc}", flush=True)
            continue
        results[name], rows[name] = rate, row
        # Four decimals: the slowest plants step tens of thousands a second.
        line = f"  {name:22s} {rate / 1e6:9.4f} M steps/s"
        if args.profile:
            line += (
                f"  step_env {row['step_env']['steps_per_s'] / 1e6:8.4f}"
                f"  reset {row['reset']['steps_per_s'] / 1e6:8.4f}"
                f"  compile {row['step']['lower_s'] + row['step']['compile_s']:6.1f} s"
            )
        print(line, flush=True)
        if args.json:  # rewritten after each task, so a cut run keeps its rows
            with open(args.json, "w") as f:
                json.dump({"meta": meta, "envs": rows}, f, indent=1)

    if args.markdown:
        print("\nREADME cells:")
        for name, rate in results.items():
            print(f"  {name:22s} ~{rate / 1e6:.3g}M")


if __name__ == "__main__":
    main()
