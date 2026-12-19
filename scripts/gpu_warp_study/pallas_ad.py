"""Derivatives inside one Pallas kernel (study code for
docs/proposals/gpu-warp-study.md).

The shooting solver needs, per stage, the step F, its Jacobian J and the
Hessian of lam'F. Here a Pallas kernel computes them for wind's four RK4
sub-steps (the env's tables, ``compute_velocity`` with dynamic inflow and the
converter's limit) by running JAX's own forward mode inside the kernel body:
``jax.jvp`` along the 8 input directions for J, and along every pair for the
Hessian. Inputs x = (6 states, 2 rates); ``v_wind`` and the set point ride
along. ``--rolled`` writes the sub-steps as ``lax.fori_loop`` (smaller
program) instead of unrolled Python; ``--loop`` does the same for the Hessian's
eight rows.

Oracle: JAX's ``jacfwd`` and ``hessian`` of the same step written with the
env's own functions (``integrate_dynamics``, ``compute_velocity``), float32.

    python pallas_ad.py --order 2 --batch 1920 [--rolled] [--time]
"""

import argparse
import functools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
from pallas_wind import TABLE, lookup
from warp_wind import P as PNAMES
from warp_wind import param_array

from target_gym.energy.wind_turbine import env as W
from target_gym.energy.wind_turbine.cp_table import CP_TABLE_FEATHER, CT_TABLE_FEATHER
from target_gym.integration import integrate_dynamics
from target_gym.registry import REGISTRY

SPEC = REGISTRY["wind_turbine"]
ENV, PARAMS = SPEC.make_env(), SPEC.make_test_params()
Q = dict(zip(PNAMES, (float(v) for v in param_array(PARAMS))))


def step_vec(x, v_wind, set_point, cp, ct, rolled):
    """Four RK4 sub-steps of the rotor, actuators, tower and wake, as vector
    code: x is 8 rows (6 states, 2 rates) of worlds; returns 8 rows (6 states,
    two zero rows)."""
    q, r0, r1 = Q, x[6], x[7]
    half_rho_a = 0.5 * q["rho"] * q["area"]

    def rhs(s):
        w = jnp.maximum(s[0], 1e-3)
        v_rel = v_wind - s[4]
        v = jnp.maximum(v_rel, 1e-3)
        c = lookup(ct, w * q["R"] / v, s[1])
        a = jnp.where(
            c <= 0.96,
            0.5 * (1.0 - jnp.sqrt(1.0 - jnp.minimum(c, 0.96))),
            0.143 + jnp.sqrt(0.0203 - 0.6427 * (0.889 - jnp.maximum(c, 0.96))),
        )
        tau = q["oye_k1"] / (1.0 - q["oye_k2"] * jnp.minimum(a, 0.5)) * q["R"] / v
        w_qs = a * v
        ve = jnp.maximum(v_rel - q["dynamic_inflow"] * (s[5] - w_qs), 1e-3)
        power = half_rho_a * (ve * ve * ve) * lookup(cp, w * q["R"] / ve, s[1])
        thrust = half_rho_a * (ve * ve) * lookup(ct, w * q["R"] / ve, s[1])
        load = jnp.minimum(s[2], set_point / (q["eta_gen"] * q["N_gear"] * w))
        return (
            (power / w - q["N_gear"] * load) / q["J"], r0, r1, s[4],
            (thrust - q["c_tower"] * s[4] - q["k_tower"] * s[3]) / q["m_tower"],
            (w_qs - s[5]) / tau,
        )  # fmt: skip

    h = q["dt"] / 4.0

    def sub(_, s):
        def axpy(c, k):
            return tuple(si + c * ki for si, ki in zip(s, k))

        k1 = rhs(s)
        k2 = rhs(axpy(0.5 * h, k1))
        k3 = rhs(axpy(0.5 * h, k2))
        k4 = rhs(axpy(h, k3))
        return tuple(si + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                     for si, a, b, c, d in zip(s, k1, k2, k3, k4))  # fmt: skip

    # ``x`` is a tuple of rows: Triton cannot slice an array once loaded.
    s = tuple(x[i] for i in range(6))
    if rolled:
        return jax.lax.fori_loop(0, 4, sub, s)
    for i in range(4):
        s = sub(i, s)
    return s


def make_kernel(order, batch, block, rolled, num_warps=4, loop=False):
    flat = np.zeros((2, TABLE), np.float32)
    flat[0, : CP_TABLE_FEATHER.size] = CP_TABLE_FEATHER.ravel()
    flat[1, : CT_TABLE_FEATHER.size] = CT_TABLE_FEATHER.ravel()
    tables = jnp.asarray(flat)

    def kernel(x_ref, aux_ref, lam_ref, tab_ref, out_ref):
        x = tuple(x_ref[i, :] for i in range(8))
        v, sp = aux_ref[0, :], aux_ref[1, :]

        def f(x):
            def cp(k):
                return tab_ref[0, k]

            def ct(k):
                return tab_ref[1, k]

            return step_vec(x, v, sp, cp, ct, rolled)

        # The 8 unit directions, one (8, block) array per input row.
        row = jax.lax.broadcasted_iota(jnp.int32, (8, block), 0)
        basis = tuple((row == i).astype(jnp.float32) for i in range(8))
        zero = jnp.zeros((8, block), jnp.float32)
        if order == 0:
            for i, y in enumerate(f(x)):
                out_ref[i, :] = y
            for i in (6, 7):
                out_ref[i, :] = jnp.zeros((block,), jnp.float32)
        elif order == 1:  # out[j, i] = dF_i / dx_j
            cols = jax.vmap(lambda *t: jax.jvp(f, (x,), (t,))[1])(*basis)
            for i, c in enumerate(cols):
                out_ref[:, i, :] = c
            for i in (6, 7):
                out_ref[:, i, :] = zero
        else:  # out[i, j] = d2 (lam' F) / dx_i dx_j
            lam = tuple(lam_ref[i, :] for i in range(6))

            def g(x):
                return sum(li * fi for li, fi in zip(lam, f(x)))

            def second(ti, tj):
                return jax.jvp(lambda y: jax.jvp(g, (y,), (ti,))[1], (x,), (tj,))[1]

            def hess_row(i):
                # A vector compare, as ``basis``: Triton cannot select on a scalar.
                iv = jax.lax.broadcasted_iota(jnp.int32, (block,), 0) * 0 + i
                ti = tuple((iv == k).astype(jnp.float32) for k in range(8))
                out_ref[i, :, :] = jax.vmap(lambda *tj: second(ti, tj))(*basis)

            if loop:  # one traced copy of the row, not eight: a smaller program
                jax.lax.fori_loop(0, 8, lambda i, c: (hess_row(i), c)[1], 0)
            else:
                for i in range(8):
                    hess_row(i)

    def spec(rows):
        return pl.BlockSpec((rows, block), lambda i: (0, i))

    def spec3():
        return pl.BlockSpec((8, 8, block), lambda i: (0, 0, i))

    out_shape = (8, batch) if order == 0 else (8, 8, batch)
    call = pl.pallas_call(
        kernel, grid=(pl.cdiv(batch, block),),
        in_specs=[spec(8), spec(2), spec(8), pl.BlockSpec((2, TABLE), lambda i: (0, 0))],
        out_specs=spec(8) if order == 0 else spec3(),
        out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32),
        compiler_params=plgpu.CompilerParams(num_warps=num_warps),
    )  # fmt: skip
    return jax.jit(lambda x, aux, lam: call(x, aux, lam, tables))


def reference(order):
    def F(x, v, sp):
        new, _ = integrate_dynamics(
            positions=x[:6], delta_t=PARAMS.delta_t, method="rk4_4",
            compute_velocity=functools.partial(
                W.compute_velocity, action=(x[6], x[7]), v_wind=v, params=PARAMS, power_limit=sp),
        )  # fmt: skip
        return jnp.concatenate([new, jnp.zeros(2, new.dtype)])

    if order == 0:
        return jax.jit(jax.vmap(F))
    if order == 1:
        return jax.jit(jax.vmap(lambda x, v, sp: jax.jacfwd(F)(x, v, sp).T))
    return jax.jit(
        jax.vmap(lambda x, v, sp, lam: jax.hessian(lambda y: lam @ F(y, v, sp))(x))
    )


def inputs(batch):
    keys = jax.random.split(jax.random.PRNGKey(3), batch)
    _, s = jax.vmap(ENV.reset, in_axes=(0, None))(keys, PARAMS)
    a = jax.random.uniform(jax.random.PRNGKey(4), (batch, 2), minval=-1.0, maxval=1.0)
    x = jnp.stack([s.omega, s.pitch, s.torque, s.x_tower, s.v_tower, s.w_induced,
                   a[:, 0] * 2.0, a[:, 1] * 3000.0], 1)  # fmt: skip
    lam = jnp.concatenate(
        [jax.random.normal(jax.random.PRNGKey(5), (batch, 6)), jnp.zeros((batch, 2))], 1
    )
    return x, s.v_wind, jnp.full((batch,), PARAMS.P_rated, jnp.float32), lam


def best_time(fn, *args, n=20):
    jax.block_until_ready(fn(*args))
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        t.append(time.perf_counter() - t0)
    return min(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1920)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--rolled", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--loop", action="store_true", help="Hessian rows in a fori_loop")
    args = ap.parse_args()
    x, v, sp, lam = inputs(args.batch)
    ref = reference(args.order)
    want = ref(x, v, sp) if args.order < 2 else ref(x, v, sp, lam)
    kern = make_kernel(args.order, args.batch, args.block, args.rolled, loop=args.loop)
    t0 = time.perf_counter()
    got = jax.block_until_ready(kern(x.T, jnp.stack([v, sp]), lam.T))
    compile_s = time.perf_counter() - t0
    got = jnp.moveaxis(got, -1, 0)  # worlds first, as the reference
    scale = jnp.maximum(jnp.max(jnp.abs(want), axis=0), 1e-12)
    rel = float(jnp.max(jnp.abs(got - want) / scale))
    row = {"order": args.order, "batch": args.batch, "rolled": args.rolled, "loop": args.loop,
           "device": jax.devices()[0].device_kind, "compile_s": compile_s,
           "max_gap_over_entry_scale": rel}  # fmt: skip
    if args.time:
        row["kernel_s"] = best_time(kern, x.T, jnp.stack([v, sp]), lam.T)
        args_ref = (x, v, sp) if args.order < 2 else (x, v, sp, lam)
        row["jax_s"] = best_time(ref, *args_ref)
        # The solver runs in float64: the same reference there, for scale.
        from target_gym.oracles.controller import enable_x64

        with enable_x64():
            row["jax_f64_s"] = best_time(
                reference(args.order),
                *(jnp.asarray(a, jnp.float64) for a in args_ref),
            )
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
