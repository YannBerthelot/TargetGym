"""wind_turbine's plant step as vector code over a block of worlds, the
JAX-native alternative to ``warp_wind``: run as one Pallas kernel
(``fused=True``) or as plain jitted XLA (``fused=False``).

Study code for docs/proposals/gpu-warp-study.md. Same packed layout as
``warp_wind`` (rows ``F``, the rainflow stack, then zero rows up to a power of
two, which Triton's block shapes need). Branches are selects, as in any vector
code: every world runs the gust, the trip, both induction formulas and all 16
passes of the rainflow loop. Parameters are traced in as constants, so the
mean wind's stream branch is dropped when ``v_mean_tau`` is 0.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
from warp_wind import DEPTH, F, I, draw_noise, param_array  # noqa: F401
from warp_wind import P as PNAMES

from target_gym.energy.wind_turbine import env as W
from target_gym.energy.wind_turbine.cp_table import (
    CP_TABLE_FEATHER,
    CT_TABLE_FEATHER,
    PITCH_STEP,
    TSR_FIRST,
    TSR_STEP,
)

NF = 64  # rows: len(F) + DEPTH = 48, padded
NI = len(I)
NTSR, NPITCH = CP_TABLE_FEATHER.shape
TABLE = 4096  # 26 * 91 = 2366 entries, padded
row = {n: i for i, n in enumerate(F)}


def lookup(tab, lam, beta):
    """``map_coordinates(order=1, mode="nearest")`` on a flat table; ``tab``
    gathers by flat index."""
    ci, cj = (lam - TSR_FIRST) / TSR_STEP, beta / PITCH_STEP
    fi, fj = jnp.floor(ci), jnp.floor(cj)
    wi1, wj1 = ci - fi, cj - fj
    wi0, wj0 = 1.0 - wi1, 1.0 - wj1
    ii, jj = fi.astype(jnp.int32), fj.astype(jnp.int32)
    i0, i1 = jnp.clip(ii, 0, NTSR - 1), jnp.clip(ii + 1, 0, NTSR - 1)
    j0, j1 = jnp.clip(jj, 0, NPITCH - 1), jnp.clip(jj + 1, 0, NPITCH - 1)
    return (
        wi0 * wj0 * tab(i0 * NPITCH + j0) + wi0 * wj1 * tab(i0 * NPITCH + j1)
        + wi1 * wj0 * tab(i1 * NPITCH + j0) + wi1 * wj1 * tab(i1 * NPITCH + j1)
    )  # fmt: skip


def physics(x, xi, a0, a1, noise, cp, ct, q):
    """One step for a vector of worlds. ``x(name)`` and ``x(row index)`` read
    a float row, ``xi`` the int rows; returns the new float rows (list) and
    int rows (list)."""
    dt = q["dt"]
    time = xi[0]
    pmin, pmax, tmax = q["pitch_min"], q["pitch_max"], q["torque_max"]
    pitch_cmd = pmin + 0.5 * (jnp.clip(a0, -1.0, 1.0) + 1.0) * (pmax - pmin)
    torque_cmd = 0.5 * (jnp.clip(a1, -1.0, 1.0) + 1.0) * tmax
    tripped = x("feathered") > 0.5
    pitch_cmd = jnp.where(tripped, pmax, pitch_cmd)
    t_der = (time + 1 - xi[3]).astype(jnp.float32) * dt
    derated = (
        (x("derate_t0") >= 0.0)
        & (t_der >= x("derate_t0"))
        & (t_der < x("derate_until"))
    )
    set_point = jnp.where(derated, x("derate_level"), q["rating"]) * q["P_rated"]
    v_mean = x("v_mean")
    decay = jnp.exp(-dt / (q["kaimal"] * q["lambda1"] / v_mean))
    sigma = q["iref"] * (0.75 * v_mean + 5.6)
    spread = sigma * jnp.sqrt(1.0 - decay * decay)

    def lags(fast, slow, u):
        b = q["rotor_decay"] * q["R"] / v_mean
        root = np.sqrt(q["rotor_filter_a"])
        t_fast, t_slow = b * root / np.sqrt(2.0), b / root
        share = (t_fast - b / np.sqrt(2.0)) / (t_fast - t_slow)
        kf, ks = jnp.exp(-dt / t_fast), jnp.exp(-dt / t_slow)
        fast, slow = kf * fast + (1.0 - kf) * u, ks * slow + (1.0 - ks) * u
        seen = share * fast + (1.0 - share) * slow if q["rotor_averaging"] > 0.5 else u
        return fast, slow, seen

    v_turb = x("v_turb") * decay + spread * noise[0]
    rf, rs, rot = lags(x("v_lag_fast"), x("v_lag_slow"), v_turb)
    tau_g = (time + 1 - xi[2]).astype(jnp.float32) * dt - x("gust_t0")
    on = (x("gust_t0") >= 0.0) & (tau_g >= 0.0) & (tau_g <= W.EOG_SECONDS)
    size = jnp.minimum(1.35 * (0.8 * 1.4 * q["v_ref"] - v_mean),
                       3.3 * sigma / (1.0 + 0.1 * 2.0 * q["R"] / q["lambda1"]))  # fmt: skip
    size = jnp.where(x("gust_size") > 0.0, x("gust_size"), size)
    shape = jnp.sin(3.0 * np.pi * tau_g / W.EOG_SECONDS) * (
        1.0 - jnp.cos(2.0 * np.pi * tau_g / W.EOG_SECONDS))  # fmt: skip
    g = jnp.where(on, -0.37 * size * shape, 0.0)
    v_wind = jnp.maximum(v_mean + rot + g, 0.1)
    v_point = x("v_point") * decay + spread * noise[1]
    pf, ps, pseen = lags(x("v_point_fast"), x("v_point_slow"), v_point)
    v_hub = jnp.maximum(v_mean + rot + (v_point - pseen) + g, 0.1)
    pitch0, torque0 = x("pitch"), x("torque")
    prm, trm = q["pitch_rate_max"], q["torque_rate_max"]
    r0 = jnp.clip((pitch_cmd - pitch0) / dt, -prm, prm)
    r1 = jnp.clip((torque_cmd - torque0) / dt, -trm, trm)
    half_rho_a = 0.5 * q["rho"] * q["area"]

    def rhs(s, r0, r1, limit_power):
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
        load = jnp.minimum(s[2], limit_power / (q["eta_gen"] * q["N_gear"] * w))
        domega = (power / w - q["N_gear"] * load) / q["J"]
        accel = (thrust - q["c_tower"] * s[4] - q["k_tower"] * s[3]) / q["m_tower"]
        return (domega, r0, r1, s[4], accel, (w_qs - s[5]) / tau)

    def axpy(s, c, k):
        return tuple(si + c * ki for si, ki in zip(s, k))

    s = (x("omega"), pitch0, torque0, x("x_tower"), x("v_tower"), x("w_induced"))
    h = dt / 4.0
    for _ in range(4):
        k1 = rhs(s, r0, r1, set_point)
        k2 = rhs(axpy(s, 0.5 * h, k1), r0, r1, set_point)
        k3 = rhs(axpy(s, 0.5 * h, k2), r0, r1, set_point)
        k4 = rhs(axpy(s, h, k3), r0, r1, set_point)
        s = tuple(si + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                  for si, a, b, c, d in zip(s, k1, k2, k3, k4))  # fmt: skip
    omega = jnp.maximum(s[0], 1e-3)
    pitch = jnp.where(jnp.abs(pitch_cmd - pitch0) <= prm * dt, pitch_cmd, s[1])
    pitch = jnp.clip(pitch, pmin, pmax)
    torque = jnp.where(jnp.abs(torque_cmd - torque0) <= trm * dt, torque_cmd, s[2])
    torque = jnp.clip(torque, 0.0, tmax)
    torque = jnp.minimum(torque, set_point / (q["eta_gen"] * q["N_gear"] * omega))
    end = (omega, pitch, torque, s[3], s[4], s[5])
    accel = rhs(end, 0.0, 0.0, 1e30)[4]
    # Rainflow (env.rainflow_step), every pass run with selects.
    m, new = q["fatigue_exponent"], q["k_tower"] * s[3] * q["tower_height"]
    old, direction, depth = x("moment"), x("moment_dir"), xi[1]
    st = [x(len(F) + i) for i in range(DEPTH)]

    def at(st, idx):
        out = st[0]
        for j in range(1, DEPTH):
            out = jnp.where(idx == j, st[j], out)
        return out

    def ranges(st, depth, last):
        return [
            jnp.where(i < depth, jnp.abs(jnp.where(i + 1 < depth, st[(i + 1) % DEPTH], last) - st[i]) / 1e6, 0.0)
            for i in range(DEPTH)
        ]  # fmt: skip

    before = ranges(st, depth, old)
    way = jnp.sign(new - old)
    turned = (direction != 0.0) & (way != 0.0) & (way != direction)
    full = turned & (depth >= DEPTH)
    closed = jnp.where(full, (jnp.abs(st[-1] - st[-2]) / 1e6) ** m, 0.0)
    depth = jnp.where(full, depth - 2, depth)
    st = [jnp.where(turned & (depth == j), old, st[j]) for j in range(DEPTH)]
    depth = jnp.where(turned, depth + 1, depth)
    for _ in range(DEPTH):
        top = at(st, jnp.maximum(depth - 1, 0))
        y = jnp.abs(top - at(st, jnp.maximum(depth - 2, 0)))
        close = (depth >= 2) & (jnp.abs(new - top) >= y)
        first = close & (depth == 2)
        closed = closed + jnp.where(
            close, jnp.where(first, 0.5, 1.0) * (y / 1e6) ** m, 0.0
        )
        st[0] = jnp.where(first, st[1], st[0])
        depth = jnp.where(first, 1, jnp.where(close, depth - 2, depth))
    after = ranges(st, depth, new)
    change = sum(a_**m - b_**m for a_, b_ in zip(after, before))
    damage = jnp.maximum(closed + 0.5 * change, 0.0)
    direction = jnp.where(way == 0.0, direction, way)
    if q["v_mean_tau"] > 0.0:
        raise NotImplementedError("stream mean wind: the scored window holds it")
    out = {
        "omega": omega, "pitch": pitch, "torque": torque, "x_tower": s[3],
        "v_tower": s[4], "w_induced": s[5], "a_tower": accel, "v_wind": v_wind,
        "v_hub": v_hub, "v_point": v_point, "v_point_fast": pf, "v_point_slow": ps,
        "v_turb": v_turb, "v_lag_fast": rf, "v_lag_slow": rs, "torque_cmd": torque_cmd,
        "power": q["eta_gen"] * q["N_gear"] * torque * omega, "target_power": set_point,
        "feathered": jnp.where(tripped | (omega >= q["overspeed"] * q["omega_rated"]), 1.0, 0.0),
        "moment": new, "moment_dir": direction, "damage": damage,
        "pitch_travel": jnp.abs(pitch - pitch0),
    }  # fmt: skip
    rows = [out.get(n, None) for n in F] + st
    ints = [time + 1, depth, xi[2], xi[3]]
    return rows, ints


def make_step(params, fused=True, block=128, num_warps=4, interpret=False):
    """``step(xf (NF, B), xi (NI, B), actions (B, 2), noise (3, B))``."""
    q = dict(zip(PNAMES, (float(v) for v in param_array(params))))
    flat = np.zeros((2, TABLE), np.float32)
    flat[0, : NTSR * NPITCH] = CP_TABLE_FEATHER.ravel()
    flat[1, : NTSR * NPITCH] = CT_TABLE_FEATHER.ravel()
    tables = jnp.asarray(flat)

    def body(xf_rows, xi_rows, act, noise, cp, ct):
        def x(key):
            return xf_rows(row[key] if isinstance(key, str) else key)

        rows, ints = physics(x, xi_rows, act(0), act(1), noise, cp, ct, q)
        rows = [r if r is not None else xf_rows(i) for i, r in enumerate(rows)]
        return rows, ints

    if not fused:

        def step(xf, xi, actions, noise):
            rows, ints = body(
                lambda i: xf[i], xi, lambda j: actions[:, j], noise,
                lambda k: tables[0][k], lambda k: tables[1][k],
            )  # fmt: skip
            return jnp.concatenate([jnp.stack(rows), xf[len(rows) :]]), jnp.stack(ints)

        return step

    def kernel(xf_ref, xi_ref, act_ref, noise_ref, tab_ref, yf_ref, yi_ref):
        rows, ints = body(
            lambda i: xf_ref[i, :], [xi_ref[j, :] for j in range(NI)],
            lambda j: act_ref[j, :], [noise_ref[j, :] for j in range(3)],
            lambda k: tab_ref[0, k], lambda k: tab_ref[1, k],
        )  # fmt: skip
        for i, r in enumerate(rows):
            yf_ref[i, :] = r
        for i in range(len(rows), NF):
            yf_ref[i, :] = xf_ref[i, :]
        for j, v in enumerate(ints):
            yi_ref[j, :] = v

    def step(xf, xi, actions, noise):
        b = xf.shape[1]

        def spec(rows):
            return pl.BlockSpec((rows, block), lambda i: (0, i))

        return pl.pallas_call(
            kernel,
            grid=(pl.cdiv(b, block),),
            in_specs=[
                spec(NF),
                spec(NI),
                spec(2),
                spec(4),
                pl.BlockSpec((2, TABLE), lambda i: (0, 0)),
            ],  # fmt: skip
            out_specs=[spec(NF), spec(NI)],
            out_shape=[
                jax.ShapeDtypeStruct((NF, b), jnp.float32),
                jax.ShapeDtypeStruct((NI, b), jnp.int32),
            ],  # fmt: skip
            compiler_params=plgpu.CompilerParams(num_warps=num_warps),
            interpret=interpret,
        )(xf, xi, actions.T, jnp.pad(noise, ((0, 1), (0, 0))), tables)

    return step


def pack(state):
    """``WindTurbineState`` (batched) to ``(xf (NF, B), xi)``, zero rows padded."""
    from warp_wind import pack as pack48

    xf, xi = pack48(state)
    return jnp.pad(xf, ((0, NF - xf.shape[0]), (0, 0))), xi


def unpack(state, xf, xi):
    from warp_wind import unpack as unpack48

    return unpack48(state, xf[: len(F) + DEPTH], xi)
