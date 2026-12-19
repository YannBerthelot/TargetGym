"""wind_turbine's plant step as one NVIDIA Warp kernel, called from JAX.

Study code for docs/proposals/gpu-warp-study.md; nothing in ``target_gym``
imports it. It ports ``energy/wind_turbine/env.compute_next_state`` (actuator
ramps, turbulence and gust, four RK4 sub-steps over the Cp/Ct tables with
dynamic inflow, the rainflow count, the mean wind) to one thread per world.
The three normal draws the JAX step makes from its key come in as ``noise``,
drawn in JAX by ``draw_noise``, so the two can be compared number for number.

The state is packed, a world per column: ``xf`` (NF, B) float32 rows ``F``
then the rainflow stack, ``xi`` (NI, B) int32 rows ``I``. ``pack`` and
``unpack`` go to and from ``WindTurbineState``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

from target_gym.energy.wind_turbine import env as W
from target_gym.energy.wind_turbine.cp_table import (
    CP_TABLE_FEATHER,
    CT_TABLE_FEATHER,
    PITCH_STEP,
    TSR_FIRST,
    TSR_STEP,
)

F = (
    "omega", "pitch", "torque", "x_tower", "v_tower", "w_induced", "a_tower",
    "v_wind", "v_hub", "v_point", "v_point_fast", "v_point_slow", "v_turb",
    "v_lag_fast", "v_lag_slow", "v_mean", "v_mean_z", "v_mean_lo", "v_mean_hi",
    "torque_cmd", "power", "target_power", "feathered", "moment", "moment_dir",
    "damage", "pitch_travel", "gust_t0", "gust_size", "derate_t0",
    "derate_until", "derate_level",
)  # fmt: skip
I = ("time", "moment_depth", "gust_c0", "derate_c0")
DEPTH = W.RAINFLOW_DEPTH
NF, NI = len(F) + DEPTH, len(I)
f = {name: i for i, name in enumerate(F)}
STACK = len(F)
NTSR, NPITCH = CP_TABLE_FEATHER.shape

# Parameters, read from a float32 array by index (derived ones in float64 first).
P = (
    "R", "area", "rho", "dynamic_inflow", "oye_k1", "oye_k2", "rotor_averaging",
    "rotor_decay", "rotor_filter_a", "J", "N_gear", "eta_gen", "P_rated",
    "omega_rated", "k_tower", "c_tower", "m_tower", "pitch_min", "pitch_max",
    "pitch_rate_max", "torque_max", "torque_rate_max", "lo0", "hi0", "iref",
    "lambda1", "kaimal", "v_mean_tau", "v_ref", "overspeed", "rating", "dt",
    "tower_height", "fatigue_exponent",
)  # fmt: skip
p_ = {name: i for i, name in enumerate(P)}
vec6 = wp.types.vector(length=6, dtype=wp.float32)
stackv = wp.types.vector(length=DEPTH, dtype=wp.float32)


def param_array(p) -> np.ndarray:
    k = p.tower_modal_mass * (2.0 * np.pi * p.tower_frequency_hz) ** 2
    v = dict(
        R=p.R, area=np.pi * p.R**2, rho=p.rho, dynamic_inflow=p.dynamic_inflow,
        oye_k1=p.oye_k1, oye_k2=p.oye_k2, rotor_averaging=p.rotor_averaging,
        rotor_decay=p.rotor_decay, rotor_filter_a=p.rotor_filter_a,
        J=p.J_rotor + p.N_gear**2 * p.J_gen, N_gear=p.N_gear, eta_gen=p.eta_gen,
        P_rated=p.P_rated, omega_rated=p.omega_rated_rpm * 2.0 * np.pi / 60.0,
        k_tower=k, c_tower=2.0 * p.tower_damping_ratio * np.sqrt(k * p.tower_modal_mass),
        m_tower=p.tower_modal_mass, pitch_min=p.pitch_min, pitch_max=p.pitch_max,
        pitch_rate_max=p.pitch_rate_max, torque_max=p.torque_max,
        torque_rate_max=p.torque_rate_max, lo0=p.v_mean_range[0],
        hi0=p.v_mean_range[1], iref=p.turbulence_iref, lambda1=p.turbulence_lambda1,
        kaimal=p.kaimal_factor, v_mean_tau=p.v_mean_tau, v_ref=p.v_ref,
        overspeed=p.overspeed_factor, rating=p.rating, dt=p.delta_t,
        tower_height=p.tower_height, fatigue_exponent=p.fatigue_exponent,
    )  # fmt: skip
    return np.array([float(v[n]) for n in P], np.float32)


@wp.func
def table(t: wp.array2d(dtype=float), lam: float, beta: float):
    """``map_coordinates(order=1, mode="nearest")``, its corners summed in its order."""
    ci = (lam - wp.static(float(TSR_FIRST))) / wp.static(float(TSR_STEP))
    cj = beta / wp.static(float(PITCH_STEP))
    fi = wp.floor(ci)
    fj = wp.floor(cj)
    wi1 = ci - fi
    wj1 = cj - fj
    wi0 = 1.0 - wi1
    wj0 = 1.0 - wj1
    i0 = wp.clamp(int(fi), 0, wp.static(NTSR - 1))
    i1 = wp.clamp(int(fi) + 1, 0, wp.static(NTSR - 1))
    j0 = wp.clamp(int(fj), 0, wp.static(NPITCH - 1))
    j1 = wp.clamp(int(fj) + 1, 0, wp.static(NPITCH - 1))
    return (
        wi0 * wj0 * t[i0, j0] + wi0 * wj1 * t[i0, j1]
        + wi1 * wj0 * t[i1, j0] + wi1 * wj1 * t[i1, j1]
    )  # fmt: skip


@wp.func
def rhs(s: vec6, r0: float, r1: float, v_wind: float, set_point: float,
        cp: wp.array2d(dtype=float), ct: wp.array2d(dtype=float),
        q: wp.array(dtype=float)):  # fmt: skip
    """``compute_velocity`` with the induced velocity and a power limit."""
    R = q[wp.static(p_["R"])]
    v_rel = v_wind - s[4]
    w = wp.max(s[0], 1.0e-3)
    v = wp.max(v_rel, 1.0e-3)
    c = table(ct, w * R / v, s[1])
    a = float(0.0)
    if c <= 0.96:
        a = 0.5 * (1.0 - wp.sqrt(1.0 - wp.min(c, 0.96)))
    else:
        a = 0.143 + wp.sqrt(0.0203 - 0.6427 * (0.889 - wp.max(c, 0.96)))
    tau = (
        q[wp.static(p_["oye_k1"])]
        / (1.0 - q[wp.static(p_["oye_k2"])] * wp.min(a, 0.5))
        * R
        / v
    )
    w_qs = a * v
    v_eff = v_rel - q[wp.static(p_["dynamic_inflow"])] * (s[5] - w_qs)
    ve = wp.max(v_eff, 1.0e-3)
    half_rho_a = 0.5 * q[wp.static(p_["rho"])] * q[wp.static(p_["area"])]
    power = half_rho_a * (ve * ve * ve) * table(cp, w * R / ve, s[1])
    thrust = half_rho_a * (ve * ve) * table(ct, w * R / ve, s[1])
    limit = set_point / (q[wp.static(p_["eta_gen"])] * q[wp.static(p_["N_gear"])] * w)
    load = wp.min(s[2], limit)
    domega = (power / w - q[wp.static(p_["N_gear"])] * load) / q[wp.static(p_["J"])]
    accel = (
        thrust - q[wp.static(p_["c_tower"])] * s[4] - q[wp.static(p_["k_tower"])] * s[3]
    ) / q[wp.static(p_["m_tower"])]
    return vec6(domega, r0, r1, s[4], accel, (w_qs - s[5]) / tau)


@wp.func
def lags(fast: float, slow: float, u: float, v_mean: float, q: wp.array(dtype=float)):
    """``rotor_turbulence``: both lags stepped, and the blend the rotor sees."""
    b = q[wp.static(p_["rotor_decay"])] * q[wp.static(p_["R"])] / v_mean
    root = wp.sqrt(q[wp.static(p_["rotor_filter_a"])])
    t_fast = b * root / wp.sqrt(2.0)
    t_slow = b / root
    share = (t_fast - b / wp.sqrt(2.0)) / (t_fast - t_slow)
    kf = wp.exp(-q[wp.static(p_["dt"])] / t_fast)
    ks = wp.exp(-q[wp.static(p_["dt"])] / t_slow)
    fast2 = kf * fast + (1.0 - kf) * u
    slow2 = ks * slow + (1.0 - ks) * u
    seen = u
    if q[wp.static(p_["rotor_averaging"])] > 0.5:
        seen = share * fast2 + (1.0 - share) * slow2
    return wp.vec3(fast2, slow2, seen)


@wp.func
def range_pow(st: stackv, depth: int, last: float, i: int, m: float):
    """``_open_ranges(st, depth, last)[i] ** m``."""
    r = float(0.0)
    if i < depth:
        partner = last
        if i + 1 < depth:
            partner = st[(i + 1) % wp.static(DEPTH)]
        r = wp.pow(wp.abs(partner - st[i]) / 1.0e6, m)
    return r


@wp.kernel
def wind_step(xf: wp.array2d(dtype=float), xi: wp.array2d(dtype=int),
              act: wp.array2d(dtype=float), noise: wp.array2d(dtype=float),
              cp: wp.array2d(dtype=float), ct: wp.array2d(dtype=float),
              q: wp.array(dtype=float),
              yf: wp.array2d(dtype=float), yi: wp.array2d(dtype=int)):  # fmt: skip
    k = wp.tid()
    dt = q[wp.static(p_["dt"])]
    time = xi[0, k]
    for r in range(
        wp.static(NF)
    ):  # untouched rows (events, the stack's tail) carry over
        yf[r, k] = xf[r, k]
    pmin = q[wp.static(p_["pitch_min"])]
    pmax = q[wp.static(p_["pitch_max"])]
    tmax = q[wp.static(p_["torque_max"])]
    pitch_cmd = pmin + 0.5 * (wp.clamp(act[k, 0], -1.0, 1.0) + 1.0) * (pmax - pmin)
    torque_cmd = 0.5 * (wp.clamp(act[k, 1], -1.0, 1.0) + 1.0) * tmax
    tripped = xf[wp.static(f["feathered"]), k] > 0.5
    if tripped:
        pitch_cmd = pmax
    t_der = float(time + 1 - xi[3, k]) * dt
    rating = q[wp.static(p_["rating"])]
    t0 = xf[wp.static(f["derate_t0"]), k]
    if t0 >= 0.0 and t_der >= t0 and t_der < xf[wp.static(f["derate_until"]), k]:
        rating = xf[wp.static(f["derate_level"]), k]
    set_point = rating * q[wp.static(p_["P_rated"])]
    v_mean = xf[wp.static(f["v_mean"]), k]
    decay = wp.exp(
        -dt / (q[wp.static(p_["kaimal"])] * q[wp.static(p_["lambda1"])] / v_mean)
    )
    sigma = q[wp.static(p_["iref"])] * (0.75 * v_mean + 5.6)
    spread = sigma * wp.sqrt(1.0 - decay * decay)
    v_turb = xf[wp.static(f["v_turb"]), k] * decay + spread * noise[0, k]
    rot = lags(
        xf[wp.static(f["v_lag_fast"]), k],
        xf[wp.static(f["v_lag_slow"]), k],
        v_turb,
        v_mean,
        q,
    )
    tau_g = float(time + 1 - xi[2, k]) * dt - xf[wp.static(f["gust_t0"]), k]
    g = float(0.0)
    if (
        xf[wp.static(f["gust_t0"]), k] >= 0.0
        and tau_g >= 0.0
        and tau_g <= wp.static(float(W.EOG_SECONDS))
    ):
        size = xf[wp.static(f["gust_size"]), k]
        if size <= 0.0:
            d = 2.0 * q[wp.static(p_["R"])]
            size = wp.min(1.35 * (0.8 * 1.4 * q[wp.static(p_["v_ref"])] - v_mean),
                          3.3 * sigma / (1.0 + 0.1 * d / q[wp.static(p_["lambda1"])]))  # fmt: skip
        shape = wp.sin(3.0 * wp.pi * tau_g / wp.static(float(W.EOG_SECONDS))) * (
            1.0 - wp.cos(2.0 * wp.pi * tau_g / wp.static(float(W.EOG_SECONDS))))  # fmt: skip
        g = -0.37 * size * shape
    v_wind = wp.max(v_mean + rot[2] + g, 0.1)
    v_point = xf[wp.static(f["v_point"]), k] * decay + spread * noise[1, k]
    pt = lags(
        xf[wp.static(f["v_point_fast"]), k],
        xf[wp.static(f["v_point_slow"]), k],
        v_point,
        v_mean,
        q,
    )
    v_hub = wp.max(v_mean + rot[2] + (v_point - pt[2]) + g, 0.1)
    pitch0 = xf[wp.static(f["pitch"]), k]
    torque0 = xf[wp.static(f["torque"]), k]
    r0 = wp.clamp(
        (pitch_cmd - pitch0) / dt,
        -q[wp.static(p_["pitch_rate_max"])],
        q[wp.static(p_["pitch_rate_max"])],
    )
    r1 = wp.clamp(
        (torque_cmd - torque0) / dt,
        -q[wp.static(p_["torque_rate_max"])],
        q[wp.static(p_["torque_rate_max"])],
    )
    s = vec6(xf[wp.static(f["omega"]), k], pitch0, torque0, xf[wp.static(f["x_tower"]), k],
             xf[wp.static(f["v_tower"]), k], xf[wp.static(f["w_induced"]), k])  # fmt: skip
    h = dt / 4.0
    for _ in range(4):
        k1 = rhs(s, r0, r1, v_wind, set_point, cp, ct, q)
        k2 = rhs(s + (0.5 * h) * k1, r0, r1, v_wind, set_point, cp, ct, q)
        k3 = rhs(s + (0.5 * h) * k2, r0, r1, v_wind, set_point, cp, ct, q)
        k4 = rhs(s + h * k3, r0, r1, v_wind, set_point, cp, ct, q)
        s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    omega = wp.max(s[0], 1.0e-3)
    pitch = s[1]
    if wp.abs(pitch_cmd - pitch0) <= q[wp.static(p_["pitch_rate_max"])] * dt:
        pitch = pitch_cmd
    pitch = wp.clamp(pitch, pmin, pmax)
    torque = s[2]
    if wp.abs(torque_cmd - torque0) <= q[wp.static(p_["torque_rate_max"])] * dt:
        torque = torque_cmd
    torque = wp.clamp(torque, 0.0, tmax)
    torque = wp.min(
        torque,
        set_point / (q[wp.static(p_["eta_gen"])] * q[wp.static(p_["N_gear"])] * omega),
    )
    end = vec6(omega, pitch, torque, s[3], s[4], s[5])
    accel = rhs(end, 0.0, 0.0, v_wind, 1.0e30, cp, ct, q)[4]
    # Rainflow (env.rainflow_step), the loop leaving as soon as nothing closes.
    m = q[wp.static(p_["fatigue_exponent"])]
    new = q[wp.static(p_["k_tower"])] * s[3] * q[wp.static(p_["tower_height"])]
    old = xf[wp.static(f["moment"]), k]
    direction = xf[wp.static(f["moment_dir"]), k]
    depth = xi[1, k]
    st = stackv()
    for i in range(wp.static(DEPTH)):
        st[i] = xf[wp.static(STACK) + i, k]
    st0 = st
    depth0 = depth
    way = wp.sign(new - old)
    if new == old:
        way = 0.0
    closed = float(0.0)
    if direction != 0.0 and way != 0.0 and way != direction:
        if depth >= wp.static(DEPTH):
            closed = wp.pow(
                wp.abs(st[wp.static(DEPTH - 1)] - st[wp.static(DEPTH - 2)]) / 1.0e6, m
            )
            depth -= 2
        st[depth] = old
        depth += 1
    for _ in range(wp.static(DEPTH)):
        top = st[wp.max(depth - 1, 0)]
        y = wp.abs(top - st[wp.max(depth - 2, 0)])
        if depth < 2 or wp.abs(new - top) < y:
            break
        if depth == 2:
            closed += 0.5 * wp.pow(y / 1.0e6, m)
            st[0] = st[1]
            depth = 1
        else:
            closed += wp.pow(y / 1.0e6, m)
            depth -= 2
    change = float(0.0)  # summed slot by slot, as the JAX step does
    for i in range(wp.static(DEPTH)):
        change += range_pow(st, depth, new, i, m) - range_pow(st0, depth0, old, i, m)
    damage = wp.max(closed + 0.5 * change, 0.0)
    if way != 0.0:
        direction = way
    # Mean wind (env.mean_wind): moves only in a stream (v_mean_tau > 0).
    tau = wp.max(q[wp.static(p_["v_mean_tau"])], dt)
    a = wp.exp(-dt / tau)
    z = xf[wp.static(f["v_mean_z"]), k]
    lo = xf[wp.static(f["v_mean_lo"]), k]
    hi = xf[wp.static(f["v_mean_hi"]), k]
    if q[wp.static(p_["v_mean_tau"])] > 0.0:
        z = a * z + wp.sqrt(1.0 - wp.exp(-2.0 * dt / tau)) * noise[2, k]
        lo = q[wp.static(p_["lo0"])] + (lo - q[wp.static(p_["lo0"])]) * a
        hi = q[wp.static(p_["hi0"])] + (hi - q[wp.static(p_["hi0"])]) * a
        v_mean = lo + (hi - lo) * 0.5 * wp.erfc(-z / wp.sqrt(2.0))
    over = omega >= q[wp.static(p_["overspeed"])] * q[wp.static(p_["omega_rated"])]
    out = vec6(omega, pitch, torque, s[3], s[4], s[5])
    for i in range(6):
        yf[i, k] = out[i]
    yf[wp.static(f["a_tower"]), k] = accel
    yf[wp.static(f["v_wind"]), k] = v_wind
    yf[wp.static(f["v_hub"]), k] = v_hub
    yf[wp.static(f["v_point"]), k] = v_point
    yf[wp.static(f["v_point_fast"]), k] = pt[0]
    yf[wp.static(f["v_point_slow"]), k] = pt[1]
    yf[wp.static(f["v_turb"]), k] = v_turb
    yf[wp.static(f["v_lag_fast"]), k] = rot[0]
    yf[wp.static(f["v_lag_slow"]), k] = rot[1]
    yf[wp.static(f["v_mean"]), k] = v_mean
    yf[wp.static(f["v_mean_z"]), k] = z
    yf[wp.static(f["v_mean_lo"]), k] = lo
    yf[wp.static(f["v_mean_hi"]), k] = hi
    yf[wp.static(f["torque_cmd"]), k] = torque_cmd
    yf[wp.static(f["power"]), k] = (
        q[wp.static(p_["eta_gen"])] * q[wp.static(p_["N_gear"])] * torque * omega
    )
    yf[wp.static(f["target_power"]), k] = set_point
    feathered = float(0.0)
    if tripped or over:
        feathered = 1.0
    yf[wp.static(f["feathered"]), k] = feathered
    yf[wp.static(f["moment"]), k] = new
    yf[wp.static(f["moment_dir"]), k] = direction
    yf[wp.static(f["damage"]), k] = damage
    yf[wp.static(f["pitch_travel"]), k] = wp.abs(pitch - pitch0)
    for i in range(wp.static(DEPTH)):
        yf[wp.static(STACK) + i, k] = st[i]
    yi[0, k] = time + 1
    yi[1, k] = depth
    yi[2, k] = xi[2, k]
    yi[3, k] = xi[3, k]


def make_step(params):
    """``step(xf, xi, actions (B, 2), noise (3, B)) -> (xf, xi)``, jit-able."""
    call = wp.jax_kernel(wind_step, num_outputs=2)
    cp = jnp.asarray(CP_TABLE_FEATHER, jnp.float32)
    ct = jnp.asarray(CT_TABLE_FEATHER, jnp.float32)
    q = jnp.asarray(param_array(params))

    def step(xf, xi, actions, noise):
        b = xf.shape[1]
        return call(xf, xi, actions, noise, cp, ct, q, launch_dims=(b,),
                    output_dims={"yf": (NF, b), "yi": (NI, b)})  # fmt: skip

    return step


def draw_noise(keys, time):
    """The three normals ``compute_next_state`` draws for one world: the hub's
    turbulence, the anemometer's point turbulence and the mean wind's score."""
    rnd = jax.random
    return jnp.stack(
        [
            rnd.normal(rnd.fold_in(keys, time)),
            rnd.normal(rnd.fold_in(rnd.fold_in(keys, W._POINT), time)),
            rnd.normal(rnd.fold_in(rnd.fold_in(keys, time), W._MEAN_WIND)),
        ]
    )


def pack(state):
    """``WindTurbineState`` (batched) to ``(xf, xi)``."""
    rows = [jnp.asarray(getattr(state, n), jnp.float32) for n in F]
    xf = jnp.concatenate([jnp.stack(rows), state.moment_stack.T.astype(jnp.float32)])
    xi = jnp.stack([jnp.asarray(getattr(state, n), jnp.int32) for n in I])
    return xf, xi


def unpack(state, xf, xi):
    """``state`` with the packed fields replaced."""
    vals = {n: xf[i] for i, n in enumerate(F)}
    vals.update({n: xi[i] for i, n in enumerate(I)})
    vals["moment_stack"] = xf[len(F) :].T
    return state.replace(**vals)


@wp.kernel
def rk4_kernel(s0: wp.array(dtype=vec6), rates: wp.array(dtype=wp.vec2),
               v_wind: wp.array(dtype=float), set_point: wp.array(dtype=float),
               cp: wp.array2d(dtype=float), ct: wp.array2d(dtype=float),
               q: wp.array(dtype=float), out: wp.array(dtype=vec6)):  # fmt: skip
    """The step's four RK4 sub-steps alone, for the gradient check."""
    k = wp.tid()
    s = s0[k]
    r = rates[k]
    h = q[wp.static(p_["dt"])] / 4.0
    for _ in range(4):
        k1 = rhs(s, r[0], r[1], v_wind[k], set_point[k], cp, ct, q)
        k2 = rhs(s + (0.5 * h) * k1, r[0], r[1], v_wind[k], set_point[k], cp, ct, q)
        k3 = rhs(s + (0.5 * h) * k2, r[0], r[1], v_wind[k], set_point[k], cp, ct, q)
        k4 = rhs(s + h * k3, r[0], r[1], v_wind[k], set_point[k], cp, ct, q)
        s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    out[k] = s


def make_rk4(params, batch):
    """``rk4(s0 (B, 6), rates (B, 2), v_wind (B,), set_point (B,)) -> (B, 6)``
    with Warp's adjoint as its VJP (``enable_backward``)."""
    call = wp.jax_kernel(rk4_kernel, launch_dims=(batch,), enable_backward=True)
    tables = (
        jnp.asarray(CP_TABLE_FEATHER, jnp.float32),
        jnp.asarray(CT_TABLE_FEATHER, jnp.float32),
        jnp.asarray(param_array(params)),
    )
    return lambda s0, rates, v, sp: call(s0, rates, v, sp, *tables)[0]
