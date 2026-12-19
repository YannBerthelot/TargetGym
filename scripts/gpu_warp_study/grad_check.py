"""Warp's ``enable_backward`` gradient of the RK4 sub-steps against JAX AD and
central differences, at worlds in established operation (fresh resets: rotor
at rated speed, nothing tripped). Study code for
docs/proposals/gpu-warp-study.md.

Oracle: a central difference in float64 on the JAX step (``jax_enable_x64``),
step 1e-4 of each input's scale, so truncation error is about 1e-8 relative and
rounding about 1e-12; JAX AD in float32 and Warp in float32 are both judged
against it. Prints, per input, the median relative error of each.
"""

import functools
import json

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from target_gym.energy.wind_turbine import env as W  # noqa: E402
from target_gym.integration import integrate_dynamics  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402

SPEC = REGISTRY["wind_turbine"]
ENV, PARAMS = SPEC.make_env(), SPEC.make_test_params()
B = 64


def ref_one(s0, r, v, sp):
    return integrate_dynamics(
        positions=s0, delta_t=PARAMS.delta_t, method="rk4_4",
        compute_velocity=functools.partial(
            W.compute_velocity, action=r, v_wind=v, params=PARAMS, power_limit=sp),
    )[0]  # fmt: skip


def main():
    import warp_wind

    keys = jax.random.split(jax.random.PRNGKey(3), B)
    _, s = jax.vmap(ENV.reset, in_axes=(0, None))(keys, PARAMS)
    f32 = jnp.float32
    s0 = jnp.stack(
        [s.omega, s.pitch, s.torque, s.x_tower, s.v_tower, s.w_induced], 1
    ).astype(f32)
    a = jax.random.uniform(jax.random.PRNGKey(4), (B, 2), minval=-1.0, maxval=1.0)
    rates = jnp.stack([a[:, 0] * 2.0, a[:, 1] * 3000.0], 1).astype(f32)
    v = s.v_wind.astype(f32)
    sp = jnp.full((B,), PARAMS.P_rated, f32)
    ref = jax.vmap(ref_one)
    rk4 = warp_wind.make_rk4(PARAMS, B)
    out = {}
    for out_i, out_name in ((0, "omega"), (4, "v_tower")):
        gw = jax.grad(lambda x: rk4(x, rates, v, sp)[:, out_i].sum())(s0)
        gr = jax.grad(lambda x: ref(x, rates, v, sp)[:, out_i].sum())(s0)
        x64 = s0.astype(jnp.float64)
        args64 = (
            rates.astype(jnp.float64),
            v.astype(jnp.float64),
            sp.astype(jnp.float64),
        )
        scale = jnp.maximum(jnp.abs(x64), 1e-3)
        fd = []
        for j in range(6):
            e = jnp.zeros_like(x64).at[:, j].set(1e-4 * scale[:, j])
            hi = ref(x64 + e, *args64)[:, out_i]
            lo = ref(x64 - e, *args64)[:, out_i]
            fd.append((hi - lo) / (2e-4 * scale[:, j]))
        fd = jnp.stack(fd, 1)
        denom = jnp.maximum(jnp.abs(fd), 1e-6 * jnp.max(jnp.abs(fd), 0))
        names = ("omega", "pitch", "torque", "x_tower", "v_tower", "w_induced")
        out[out_name] = {
            n: {
                "median |d|, central difference": float(np.median(np.abs(fd[:, j]))),
                "jax AD median rel err": float(
                    np.median(np.abs(gr[:, j] - fd[:, j]) / denom[:, j])
                ),
                "warp median rel err": float(
                    np.median(np.abs(gw[:, j] - fd[:, j]) / denom[:, j])
                ),
            }
            for j, n in enumerate(names)
        }
    print(json.dumps({"check": "grad", "batch": B, "d_out_d_in": out}), flush=True)


if __name__ == "__main__":
    main()
