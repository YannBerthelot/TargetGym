"""A full wind RL step with the plant in the Warp kernel (study code for
docs/proposals/gpu-warp-study.md).

``step_env``'s pipeline at batch level: the actuator (``base.actuate``), the
plant (``warp_wind``'s kernel, its normal draws made in JAX), then
``base.finish_step`` (reward, measured reward, info) and the observation, all
vmapped JAX. The trip restart's fresh plant is not computed (``bench_step``'s
``plant`` mode), and with ``--compact`` the bench's batch-level compacted reset
follows. The Warp kernel cannot sit under ``vmap`` (it returns wrong numbers
there), so this step is written for the batch, not vmapped from a single world.

Prints steps per second at each batch size, as ``bench_step.py`` does.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import warp_wind as K
from bench_step import compacted, skip_restart

from target_gym.base import actuate, finish_step
from target_gym.registry import REGISTRY


def make_step(env, params):
    plant = K.make_step(params)

    def pre(key, state, action):
        action, state = actuate(env, state, jnp.reshape(action, (2,)), params)
        return action, state, K.draw_noise(key, state.time)

    def post(key, state, proposal):
        new, reward, terminated, info = finish_step(env, key, state, proposal, params)
        return env.get_obs(new, params), new, reward, terminated, info

    def step(keys, state, actions, _params):
        actions, state, noise = jax.vmap(pre)(keys, state, actions)
        xf, xi = plant(*K.pack(state), actions, noise.T)
        return jax.vmap(post)(keys, state, K.unpack(state, xf, xi))

    return step


def measure(batch, steps, compact, min_seconds=1.0):
    spec = REGISTRY["wind_turbine"]
    env, params = spec.make_env(), spec.make_test_params()
    step = make_step(env, params)
    if compact:
        step = compacted(env, step, batch, max(8, batch // 64), True)

    def body(carry, _):
        state, acc, key = carry
        key, k_env, k_act = jax.random.split(key, 3)
        keys = jax.random.split(k_env, batch)
        a = jax.random.uniform(k_act, (batch, 2), minval=-1.0, maxval=1.0)
        obs, state, reward, done, info = step(keys, state, a, params)
        acc = acc + jnp.sum(obs, 1) + reward + done + info["measured_reward"]
        return (state, acc, key), None

    run = jax.jit(lambda c: jax.lax.scan(body, c, None, steps)[0], donate_argnums=0)
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    _, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    c = (state, jnp.zeros(batch), jax.random.PRNGKey(1))
    t0 = time.perf_counter()
    c = jax.block_until_ready(run(c))
    compile_s = time.perf_counter() - t0
    best = 0.0
    for _ in range(3):
        calls, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < min_seconds:
            c = jax.block_until_ready(run(c))
            calls += 1
        best = max(best, calls * steps * batch / (time.perf_counter() - t0))
    return {"impl": "warp_hybrid" + ("_compact" if compact else ""), "batch": batch,
            "device": jax.devices()[0].device_kind, "steps_per_s": best, "compile_s": compile_s}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--batch", type=int, nargs="+", default=[1000, 10000, 100000, 1000000]
    )
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--compact", action="store_true")
    args = ap.parse_args()
    skip_restart()
    for b in args.batch:
        print(json.dumps(measure(b, args.steps, args.compact)), flush=True)


if __name__ == "__main__":
    main()
