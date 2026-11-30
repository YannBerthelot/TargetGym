"""Warp (and Pallas) wind step against the jitted JAX step, on one GPU.

Study code for docs/proposals/gpu-warp-study.md. Prints JSON lines:

- ``agree``: one step from varied states (gusts, curtailments, trips, a full
  rainflow stack), each packed field against ``compute_next_state``;
- ``trajectory``: a whole window (2400 steps) from the same states, keys and
  actions, the largest gap on rotor speed and power and the summed damage;
- ``determinism``: the kernel run twice on the same inputs;
- ``transforms``: jit, vmap, grad, jvp;
- ``rate``: physics steps per second at each batch size, keys and actions
  drawn inside the scan as in ``bench_step.py``.

    python compare_wind.py --impl warp pallas --batch 1000 100000 1000000
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.energy.wind_turbine import env as W
from target_gym.integration import integrate_dynamics
from target_gym.registry import REGISTRY

SPEC = REGISTRY["wind_turbine"]
ENV, PARAMS = SPEC.make_env(), SPEC.make_test_params()
REF = jax.vmap(
    lambda a, s, k: W.compute_next_state(a, s, PARAMS, k)[0], in_axes=(0, 0, 0)
)


def impl(name):
    """``warp``; ``pallas`` (one Triton kernel); ``xla_vec`` (the Pallas
    body's vector code as plain XLA)."""
    if name == "warp":
        import warp_wind as m

        return m, m.make_step(PARAMS)
    import pallas_wind as m

    return m, m.make_step(
        PARAMS, fused=name != "xla_vec", interpret=name == "pallas_interp"
    )


def varied_states(batch, seed=0, warm=200):
    """``batch`` states after ``warm`` steps of random actions, a third with a
    gust under way, a third curtailed to 70 %, every tenth tripped."""
    k = jax.random.PRNGKey(seed)
    _, s = jax.vmap(ENV.reset, in_axes=(0, None))(jax.random.split(k, batch), PARAMS)

    @jax.jit
    def warmup(s, k):
        def body(s, k):
            ka, ks = jax.random.split(k)
            a = jax.random.uniform(ka, (batch, 2), minval=-1.0, maxval=1.0)
            return REF(a, s, jax.random.split(ks, batch)), None

        return jax.lax.scan(body, s, jax.random.split(k, warm))[0]

    s = warmup(s, jax.random.fold_in(k, 1))
    i = jnp.arange(batch)
    now = (s.time + 1 - s.gust_c0) * PARAMS.delta_t
    lag = jax.random.uniform(jax.random.fold_in(k, 2), (batch,), maxval=10.0)
    return s.replace(
        gust_t0=jnp.where(i % 3 == 0, now - lag, s.gust_t0),
        derate_t0=jnp.where(i % 3 == 1, 0.0, s.derate_t0),
        derate_c0=jnp.where(i % 3 == 1, 0, s.derate_c0),
        derate_until=jnp.where(i % 3 == 1, 1e9, s.derate_until),
        derate_level=jnp.where(i % 3 == 1, 0.7, s.derate_level),
        feathered=jnp.where(i % 10 == 0, 1.0, s.feathered),
    )


def field_errors(m, got_f, got_i, want):
    """Per packed field: the largest gap over the batch, relative to the
    field's RMS over the batch (absolute where the RMS is 0)."""
    wf, wi = m.pack(want)
    gaps = jnp.abs(got_f - wf)
    rms = jnp.sqrt(jnp.mean(wf**2, axis=1))
    rel = jnp.max(gaps, axis=1) / jnp.where(rms > 0, rms, 1.0)
    names = list(m.F) + [f"stack[{j}]" for j in range(wf.shape[0] - len(m.F))]
    out = {n: float(r) for n, r in zip(names, rel)}
    out["int_mismatches"] = {
        n: int(jnp.sum(got_i[j] != wi[j])) for j, n in enumerate(m.I)
    }
    return out


def agree(name, batch, steps):
    m, step = impl(name)
    s = varied_states(batch)
    keys = jax.random.split(jax.random.PRNGKey(7), batch)
    a = jax.random.uniform(jax.random.PRNGKey(8), (batch, 2), minval=-1.0, maxval=1.0)
    want = jax.jit(REF)(a, s, keys)
    xf, xi = m.pack(s)
    noise = jax.vmap(m.draw_noise)(keys, s.time).T
    run = jax.jit(step)
    yf, yi = run(xf, xi, a, noise)
    errs = field_errors(m, yf, yi, want)
    worst = max((v, n) for n, v in errs.items() if n != "int_mismatches")
    print(json.dumps({"check": "agree", "impl": name, "batch": batch, "worst": worst,
                      "fields": errs}), flush=True)  # fmt: skip
    yf2, yi2 = run(xf, xi, a, noise)
    same = bool(jnp.all(yf2 == yf) & jnp.all(yi2 == yi))
    print(
        json.dumps({"check": "determinism", "impl": name, "bitwise": same}), flush=True
    )

    @jax.jit
    def both(s, xf, xi, k):
        def body(c, k):
            s, xf, xi, gap = c
            ka, ks = jax.random.split(k)
            a = jax.random.uniform(ka, (batch, 2), minval=-1.0, maxval=1.0)
            keys = jax.random.split(ks, batch)
            s = REF(a, s, keys)
            xf, xi = step(xf, xi, a, jax.vmap(m.draw_noise)(keys, xi[0]).T)
            rows = jnp.stack([xf[m.F.index("omega")], xf[m.F.index("power")]])
            ref = jnp.stack([s.omega, s.power])
            gap = jnp.maximum(gap, jnp.max(jnp.abs(rows - ref), axis=1))
            return (s, xf, xi, gap), None

        return jax.lax.scan(
            body, (s, xf, xi, jnp.zeros(2)), jax.random.split(k, steps)
        )[0]

    s2, xf2, xi2, gap = both(s, xf, xi, jax.random.PRNGKey(9))
    print(json.dumps({
        "check": "trajectory", "impl": name, "batch": batch, "steps": steps,
        "max_gap_omega_rad_s": float(gap[0]), "max_gap_power_W": float(gap[1]),
        "damage_sum_ref": float(jnp.sum(s2.damage)),
        "damage_sum_impl": float(jnp.sum(xf2[m.F.index("damage")])),
        "feathered_ref": int(jnp.sum(s2.feathered)),
        "feathered_impl": int(jnp.sum(xf2[m.F.index("feathered")])),
        "depth_mismatch": int(jnp.sum(s2.moment_depth != xi2[1])),
    }), flush=True)  # fmt: skip
    transforms(name, m, step, xf, xi, a, noise, s)


def attempt(fn):
    try:
        return {"ok": True, "note": fn()}
    except Exception as exc:  # noqa: BLE001 - the error is the finding
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def transforms(name, m, step, xf, xi, a, noise, s):
    res = {}

    def vmapped():
        vf, vi = jax.vmap(step)(jnp.stack([xf, xf]), jnp.stack([xi, xi]),
                                jnp.stack([a, -a]), jnp.stack([noise, noise]))  # fmt: skip
        gaps = [float(jnp.max(jnp.abs(vf[j] - step(xf, xi, (1 - 2 * j) * a, noise)[0])))
                for j in (0, 1)]  # fmt: skip
        return f"max gap of vmap lanes 0, 1 to direct calls: {gaps}"

    res["vmap"] = attempt(vmapped)
    res["grad_full_step"] = attempt(
        lambda: str(jax.grad(lambda x: step(x, xi, a, noise)[0].sum())(xf).shape)
    )
    res["jvp_full_step"] = attempt(
        lambda: str(
            jax.jvp(lambda x: step(x, xi, a, noise)[0], (xf,), (jnp.ones_like(xf),))[
                1
            ].shape
        )
    )
    if name == "warp":
        batch = xf.shape[1]
        rk4 = m.make_rk4(PARAMS, batch)
        s0 = jnp.stack(
            [s.omega, s.pitch, s.torque, s.x_tower, s.v_tower, s.w_induced], 1
        )
        rates = jnp.stack([a[:, 0] * 8.0, a[:, 1] * 15000.0], 1)
        v, sp = s.v_wind, jnp.full((batch,), PARAMS.P_rated)

        def ref_one(s0, r, v, sp):
            return integrate_dynamics(
                positions=s0, delta_t=PARAMS.delta_t, method="rk4_4",
                compute_velocity=functools.partial(
                    W.compute_velocity, action=r, v_wind=v, params=PARAMS, power_limit=sp),
            )[0]  # fmt: skip

        ref = jax.vmap(ref_one)

        def grads():
            gw = jax.jit(jax.grad(lambda x: rk4(x, rates, v, sp)[:, 0].sum()))(s0)
            gr = jax.jit(jax.grad(lambda x: ref(x, rates, v, sp)[:, 0].sum()))(s0)
            rel = jnp.max(jnp.abs(gw - gr), 0) / jnp.max(jnp.abs(gr), 0)
            # Central difference on omega0 (float32; eps 1e-2 rad/s on ~1.2).
            e = jnp.zeros_like(s0).at[:, 0].set(1e-2)
            fd = (
                ref(s0 + e, rates, v, sp)[:, 0] - ref(s0 - e, rates, v, sp)[:, 0]
            ) / 2e-2
            lane0 = [float(gw[0, 0]), float(gr[0, 0]), float(fd[0])]
            return (f"d omega'/d s0 vs JAX AD, max gap / max |grad| per input: "
                    f"{np.round(np.asarray(rel), 6).tolist()}; lane 0 d omega'/d omega0 "
                    f"warp, jax, central difference: {np.round(lane0, 5).tolist()}")  # fmt: skip

        res["grad_rk4_enable_backward"] = attempt(grads)
        res["jvp_rk4_enable_backward"] = attempt(
            lambda: str(
                jax.jvp(lambda x: rk4(x, rates, v, sp), (s0,), (jnp.ones_like(s0),))[
                    1
                ].shape
            )
        )
    print(json.dumps({"check": "transforms", "impl": name, **res}), flush=True)


def rate(name, batch, steps, min_seconds=1.0):
    if name == "pallas" and os.environ.get("PALLAS_RATE") != "1":
        print(json.dumps({"check": "rate", "impl": name, "batch": batch,
                          "skipped": "set PALLAS_RATE=1"}), flush=True)  # fmt: skip
        return
    if name == "jax":
        _, s = jax.vmap(ENV.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(0), batch), PARAMS
        )
        carry0 = s

        def advance(c, a, keys):
            return REF(a, c, keys), c.power

    else:
        m, step = impl(name)
        _, s = jax.vmap(ENV.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(0), batch), PARAMS
        )
        carry0 = m.pack(s)
        p_row = m.F.index("power")

        def advance(c, a, keys):
            xf, xi = c
            noise = jax.vmap(m.draw_noise)(keys, xi[0]).T
            xf, xi = step(xf, xi, a, noise)
            return (xf, xi), xf[p_row]

    def body(c, _):
        c, acc, k = c
        k, ks, ka = jax.random.split(k, 3)
        a = jax.random.uniform(ka, (batch, 2), minval=-1.0, maxval=1.0)
        c, power = advance(c, a, jax.random.split(ks, batch))
        return (c, acc + power, k), None

    run = jax.jit(lambda c: jax.lax.scan(body, c, None, steps)[0], donate_argnums=0)
    c = (carry0, jnp.zeros(batch), jax.random.PRNGKey(1))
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
    print(json.dumps({"check": "rate", "impl": name, "batch": batch, "steps": steps,
                      "device": jax.devices()[0].device_kind, "steps_per_s": best,
                      "compile_s": compile_s}), flush=True)  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", nargs="+", default=["warp"])
    ap.add_argument("--batch", type=int, nargs="+", default=[1000, 100000, 1000000])
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--agree-batch", type=int, default=3000)
    ap.add_argument("--window", type=int, default=2400)
    ap.add_argument("--skip-agree", action="store_true")
    ap.add_argument("--no-rate", action="store_true")
    args = ap.parse_args()
    for name in args.impl:
        if name != "jax" and not args.skip_agree:
            agree(name, args.agree_batch, args.window)
        for b in [] if args.no_rate else args.batch:
            rate(name, b, args.steps)


if __name__ == "__main__":
    main()
