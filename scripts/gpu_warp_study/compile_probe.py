"""Compile cost and domain randomisation (study code for
docs/proposals/gpu-warp-study.md).

The rollout is ``bench_step``'s (gymnax ``step``, keys and actions drawn in the
loop), with the params in one of three forms:

- ``const``: closed over, so XLA sees them as constants and can fold them;
- ``shared``: one traced argument for every world;
- ``world``: one set per world (domain randomisation), every float field
  drawn uniformly within 10 % of the scored value.

For each form it prints JAX's trace and lowering time, XLA's compile time, the
first call, steps per second, and, for the traced forms, whether calling again
with new values compiles again (``jit``'s cache size). Compile flags and the
persistent cache come from the environment (``XLA_FLAGS``,
``JAX_COMPILATION_CACHE_DIR``), so each setting runs in a fresh process.

    python compile_probe.py --env wind_turbine --forms const shared world --batch 10000
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp


def randomised(params, batch, key, spread=0.1):
    """``params`` with a leading world axis; float fields scaled by U(1 - spread,
    1 + spread) per world, the rest repeated."""
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(key, len(leaves))
    out = []
    for k, leaf in zip(keys, leaves):
        a = jnp.asarray(leaf)
        tiled = jnp.broadcast_to(a, (batch, *a.shape))
        if jnp.issubdtype(a.dtype, jnp.floating):
            u = jax.random.uniform(k, tiled.shape, minval=1 - spread, maxval=1 + spread)
            tiled = (tiled * u).astype(a.dtype)
        out.append(tiled)
    return jax.tree.unflatten(tree, out)


def build(env, params, form, batch, steps):
    space = env.action_space(params)
    shape = tuple(space.shape)
    low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float32), shape)
    high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float32), shape)
    axis = 0 if form == "world" else None
    vstep = jax.vmap(env.step, in_axes=(0, 0, 0, axis))

    def run(state, acc, key, p):
        def body(carry, _):
            state, acc, key = carry
            key, k_env, k_act = jax.random.split(key, 3)
            keys = jax.random.split(k_env, batch)
            a = jax.random.uniform(k_act, (batch, *shape), minval=low, maxval=high)
            out = vstep(keys, state, a, p)
            obs, state, reward, info = out[0], out[1], out[2], out[-1]
            acc = (
                acc
                + jnp.sum(obs.reshape(batch, -1), 1)
                + reward
                + info["measured_reward"]
            )
            return (state, acc, key), None

        return jax.lax.scan(body, (state, acc, key), None, steps)[0]

    if form == "const":
        return jax.jit(lambda s, a, k, _p: run(s, a, k, params))
    return jax.jit(run)


def measure(name, form, batch, steps, min_seconds=1.0):
    from target_gym.registry import REGISTRY

    spec = REGISTRY[name]
    env, params = spec.make_env(), spec.make_test_params()
    p = randomised(params, batch, jax.random.PRNGKey(5)) if form == "world" else params
    reset_axis = 0 if form == "world" else None
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    _, state = jax.jit(jax.vmap(env.reset, in_axes=(0, reset_axis)))(keys, p)
    acc, key = jnp.zeros(batch), jax.random.PRNGKey(1)
    run = build(env, params, form, batch, steps)
    t0 = time.perf_counter()
    lowered = run.lower(state, acc, key, p)
    t1 = time.perf_counter()
    lowered.compile()
    t2 = time.perf_counter()
    state, acc, key = jax.block_until_ready(run(state, acc, key, p))
    t3 = time.perf_counter()
    best = 0.0
    for _ in range(3):
        calls, t0b = 0, time.perf_counter()
        while time.perf_counter() - t0b < min_seconds:
            state, acc, key = jax.block_until_ready(run(state, acc, key, p))
            calls += 1
        best = max(best, calls * steps * batch / (time.perf_counter() - t0b))
    row = {"env": name, "form": form, "batch": batch, "steps": steps,
           "device": jax.devices()[0].device_kind, "trace_lower_s": t1 - t0,
           "xla_compile_s": t2 - t1, "first_call_s": t3 - t2, "steps_per_s": best}  # fmt: skip
    if form != "const":
        before = run._cache_size()
        q = randomised(params, batch, jax.random.PRNGKey(6)) if form == "world" else (
            jax.tree.map(lambda x: x * 1.05 if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x, params))  # fmt: skip
        t0 = time.perf_counter()
        jax.block_until_ready(run(state, acc, key, q))
        row["new_values_call_s"] = time.perf_counter() - t0
        row["recompiled"] = run._cache_size() > before
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--forms", nargs="+", default=["const", "shared", "world"])
    ap.add_argument("--batch", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args()
    for form in args.forms:
        try:
            row = measure(args.env, form, args.batch, args.steps)
        except Exception as exc:  # noqa: BLE001 - the error is the finding
            row = {
                "env": args.env,
                "form": form,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
