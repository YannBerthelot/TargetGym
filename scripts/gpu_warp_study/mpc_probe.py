"""Where a GPU solve of wind's observing MPC spends its time (study code for
docs/proposals/gpu-warp-study.md).

Builds the record line's solver on the true state: ``make_wind_turbine_mpc``
with the online rainflow rows and the observing horizon (120 one-step stages),
as ``oracle.observation_only_mpc`` builds it, without the filter. Runs
``--steps`` steps of one episode so the plan is warm, then re-solves the last
state ``--repeat`` times from the same warm start, inside a cudaProfiler range
(for ``nsys --capture-range=cudaProfilerApi``). Prints the episode's solves and
the re-solves (seconds, IPM iterations) as JSON.

``--unroll-inner`` unrolls every ``lax.scan`` of at most 32 steps (wind's four
RK4 sub-steps, the one-step stage block). ``--cond-restore`` runs the IPM's
restoration rollout (a 120-stage ``lax.scan``) only on an iteration that
restores, under ``lax.cond``, instead of on every iteration as ``ipm.py`` does;
``ipm.py`` itself is not changed. ``HOLD_CACHE=<file>`` keeps
``hold_backoff``'s value (about 4 minutes to compute) between runs.
"""

import argparse
import json
import os
import pathlib
import time

import jax
import jax.numpy as jnp
from bench_step import profiler_api, unroll_inner


def cache_hold(O):
    path = os.environ.get("HOLD_CACHE")
    if not path:
        return
    real, f = O.hold_backoff, pathlib.Path(path)

    def cached(env, p):
        if f.exists():
            return json.loads(f.read_text())["hold"]
        value = real(env, p)
        f.write_text(json.dumps({"hold": value}))
        return value

    O.hold_backoff = cached


def cond_restore():
    """``ipm.interior_point`` re-made from its own source with the restoration
    under ``lax.cond``, and bound where ``shooting`` imported it."""
    import inspect

    from target_gym.oracles import ipm, shooting

    src = inspect.getsource(ipm.interior_point)
    old = "            z_r = restore(z)\n"
    new = "            z_r = jax.lax.cond(resto, restore, lambda q: q, z)\n"
    assert src.count(old) == 1, "ipm.interior_point changed; update the patch"
    exec(compile(src.replace(old, new), ipm.__file__, "exec"), ipm.__dict__)
    shooting.interior_point = ipm.interior_point


def build():
    """``(env, params, policy)``: the observing line's solver on the true state."""
    from target_gym import registry, scenarios
    from target_gym.energy.wind_turbine import oracle as O
    from target_gym.experts.mpc import plan_params
    from target_gym.oracles import controller

    cache_hold(O)
    spec = registry.get("wind_turbine")
    env = spec.make_env()
    first = scenarios.suite(spec)[0]
    params = scenarios.params_for(spec, first, sensor_noise_scale=1.0)
    plan = plan_params(spec, params)
    rows, load = controller.records, controller.records.load_row

    def shorter(kind, name):
        row = load(kind, name)
        return {**row, "P": O.OBSERVING_HORIZON} if kind == "oracle_horizons" else row

    rows.load_row = shorter
    try:
        oracle = O.make_wind_turbine_mpc(env, plan, disturbances=params)
    finally:
        rows.load_row = load
    return env, params, O.OnlineRainflow(oracle)


def episode(env, params, policy, steps, seed):
    """``steps`` closed-loop steps from a reset; the last state and reward."""
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset(key, params)
    step = jax.jit(env.step_env)
    total = 0.0
    for _ in range(steps):
        a = jnp.asarray(policy.step(obs, state), jnp.float32)
        key, k = jax.random.split(key)
        obs, state, r, _, _ = step(k, state, a, params)
        total += float(r)
    return state, total


def resolve_times(policy, state, repeat):
    """Warm re-solves of ``state`` from the policy's last plan: [(s, iters)]."""
    from target_gym.oracles.controller import enable_x64, float64
    from target_gym.oracles.horizon import horizon_at

    o = policy.o
    policy.rows = policy._count(state)
    out = []
    with enable_x64():
        st = float64(state)
        x0, task = o.model.state_x(st), o.model.data(st)
        k = min(int(state.time) // o.tc, o.n_ep - 1)
        active = horizon_at(o.P, o.n_ep, k)
        d = {"task": task, "end": active * o.tc, "widths": jnp.asarray(o.widths)}
        hold = o.model.hold(st)
        jax.block_until_ready(o.shooting.solve(d, x0, hold, o._plan, active=active).z)
        cudart = profiler_api()
        cudart.cudaProfilerStart()
        for _ in range(repeat):
            t0 = time.perf_counter()
            plan = o.shooting.solve(d, x0, hold, o._plan, active=active)
            jax.block_until_ready(plan.z)
            out.append((time.perf_counter() - t0, int(plan.certificate.iterations)))
        cudart.cudaProfilerStop()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--unroll-inner", action="store_true")
    ap.add_argument("--cond-restore", action="store_true")
    args = ap.parse_args()
    if args.unroll_inner:
        unroll_inner()
    if args.cond_restore:
        cond_restore()
    t0 = time.perf_counter()
    env, params, policy = build()
    built = time.perf_counter() - t0
    t0 = time.perf_counter()
    state, reward = episode(env, params, policy, args.steps, args.seed)
    ran = time.perf_counter() - t0
    solves = [(c["seconds"], c["iterations"]) for c in policy.certificates]
    again = resolve_times(policy, state, args.repeat)
    print(json.dumps({
        "device": jax.devices()[0].device_kind, "jax": jax.__version__,
        "unroll_inner": args.unroll_inner, "cond_restore": args.cond_restore, "build_s": built, "episode_s": ran,
        "steps": args.steps, "reward": reward, "solves": solves, "resolves": again,
    }), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
