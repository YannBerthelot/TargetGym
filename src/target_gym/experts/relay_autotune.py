"""
Model-free relay autotuning (Åström–Hägglund method).

Treats the environment as a black-box plant: injects a relay signal,
measures the sustained oscillation, and extracts the ultimate gain (Ku)
and period (Tu). PID gains are then computed from standard tuning rules
(AMIGO, Tyreus-Luyben, or Ziegler-Nichols), as industrial autotuners do.
Each relay experiment takes about 5 oscillation cycles per operating point.

Usage
-----
    from target_gym.experts.relay_autotune import relay_sweep, TUNING_RULES

    result = relay_sweep(
        env, params,
        reset_fn=lambda key, p, t: env.reset_env(key, p)[1].replace(target_CA=t),
        state_index=0, setpoint_index=2,
        target_range=(0.84, 0.91),
        n_points=8,
        sign=-1,
        tuning_rule="amigo",
    )
    # result["operating_points"], result["Kp"], result["Ki"], result["Kd"]
"""

from __future__ import annotations

import warnings
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.identification import TrippedDuringTest

# Tuning rules


def ziegler_nichols(Ku: float, Tu: float) -> tuple[float, float, float]:
    """Classic Ziegler-Nichols PID tuning from ultimate gain and period."""
    Kp = 0.6 * Ku
    Ti = Tu / 2.0
    Td = Tu / 8.0
    Ki = Kp / Ti
    Kd = Kp * Td
    return Kp, Ki, Kd


def tyreus_luyben(Ku: float, Tu: float) -> tuple[float, float, float]:
    """Tyreus-Luyben: less aggressive than Z-N, better robustness margins."""
    Kp = Ku / 3.2
    Ti = 2.2 * Tu
    Td = Tu / 6.3
    Ki = Kp / Ti
    Kd = Kp * Td
    return Kp, Ki, Kd


def amigo(Ku: float, Tu: float) -> tuple[float, float, float]:
    """AMIGO (Approximate M-constrained Integral Gain Optimization).

    A trade-off between performance and robustness; the default rule.
    """
    Kp = 0.45 * Ku
    Ti = 0.85 * Tu
    Td = 0.27 * Tu
    Ki = Kp / Ti
    Kd = Kp * Td
    return Kp, Ki, Kd


TUNING_RULES = {
    "ziegler_nichols": ziegler_nichols,
    "tyreus_luyben": tyreus_luyben,
    "amigo": amigo,
}


# Relay experiment


def relay_experiment(
    env,
    params,
    reset_fn: Callable,
    state_index: int,
    setpoint_index: int,
    operating_point: float,
    relay_amplitude: float = 0.5,
    hysteresis: float = 0.0,
    n_settle_cycles: int = 2,
    n_measure_cycles: int = 3,
    max_steps: int = 10_000,
    seed: int = 0,
    action_dim: int = 1,
    action_index: int = 0,
    action_bias: float | None = None,
    plant_sign: int = 1,
    # Cascaded-loop extensions
    fixed_setpoint: float | None = None,
    build_action: Callable | None = None,
    measure_fn: Callable | None = None,
    error_fn: Callable | None = None,
) -> dict:
    """Run a relay feedback experiment and extract Ku, Tu.

    Parameters
    ----------
    env : gymnax-style environment
    params : environment parameter dataclass
    reset_fn : callable (key, params, target) -> initial state
        Resets the environment at the given operating point.
    state_index : int
        Index of the process variable in the observation vector.
    setpoint_index : int
        Index of the setpoint in the observation vector.
    operating_point : float
        Target setpoint value to tune at.
    relay_amplitude : float
        Half-amplitude of the relay signal (in action units, [-1, 1]).
    hysteresis : float
        Dead-band half-width for the relay switch (prevents chattering).
    n_settle_cycles : int
        Number of oscillation cycles to discard (transient settling).
    n_measure_cycles : int
        Number of oscillation cycles to average over for Ku/Tu extraction.
    max_steps : int
        Maximum simulation steps (safety limit).
    seed : int
        Random seed for environment reset.
    action_dim : int
        Total number of action dimensions (1 for SISO).
    action_index : int
        Which action dimension this relay controls (for MIMO, others = 0).
    action_bias : float or None
        Steady-state action at the operating point. If None, estimated via
        a short settling experiment; defaults to 0.0 when *build_action*
        is provided.
    plant_sign : int
        +1 for positive-gain plants (more action → higher PV), -1 for
        negative-gain plants (more action → lower PV, e.g. CSTR). This
        flips the relay direction so the feedback loop is always negative.
    fixed_setpoint : float or None
        If provided, use this constant setpoint instead of reading
        ``obs[setpoint_index]``.
    build_action : callable or None
        ``(relay_output, obs) -> action``. When provided, the relay output
        is passed through this callback to build the full action vector
        (e.g. for cascaded loops where the relay drives an intermediate
        signal). The relay output is not clipped; the callback clips.
    measure_fn : callable or None
        ``(obs) -> float``. Custom measurement extraction; defaults to
        ``obs[state_index]``.
    error_fn : callable or None
        ``(measured, setpoint) -> float``. Custom error computation (e.g.
        angle wrapping); defaults to ``setpoint - measured``.

    Returns
    -------
    dict with keys: Ku, Tu, amplitude, raw_periods, success.
    """
    key = jax.random.PRNGKey(seed)

    # Relay experiments need more steps than a typical episode.
    params = params.replace(
        max_steps_in_episode=max(max_steps * 2, int(params.max_steps_in_episode))
    )

    state = reset_fn(key, params, operating_point)
    obs = (
        env.get_obs(state, params)
        if _accepts_params(env.get_obs)
        else env.get_obs(state)
    )

    if action_bias is None:
        if build_action is not None:
            # No bias detection with a custom action builder.
            action_bias = 0.0
        else:
            action_bias = _find_action_bias(
                env,
                params,
                reset_fn,
                state_index,
                setpoint_index,
                operating_point,
                action_dim=action_dim,
                action_index=action_index,
                seed=seed,
            )

    # Error zero-crossings segment the cycles.
    error_history = []
    crossing_steps = []  # steps where error crosses zero
    prev_sign = 0.0

    relay_state = 1.0  # start with positive relay
    step_env = jax.jit(env.step_env)

    for step in range(max_steps):
        measured = (
            float(measure_fn(obs))
            if measure_fn is not None
            else float(obs[state_index])
        )
        sp = (
            fixed_setpoint if fixed_setpoint is not None else float(obs[setpoint_index])
        )
        error = float(error_fn(measured, sp)) if error_fn is not None else sp - measured
        error_history.append(error)

        if error > hysteresis:
            relay_state = 1.0
        elif error < -hysteresis:
            relay_state = -1.0

        # plant_sign flips the relay direction for negative-gain plants.
        u = action_bias + relay_amplitude * relay_state * plant_sign
        if build_action is not None:
            action = build_action(u, obs)
        else:
            u = float(np.clip(u, -1.0, 1.0))
            if action_dim == 1:
                action = u
            else:
                action_arr = np.zeros(action_dim)
                action_arr[action_index] = u
                action = jnp.array(action_arr)

        obs, state, _, done, info = step_env(key, state, action, params)
        if bool(info["tripped"]):
            # The crossings after a restart time the restart, not the
            # oscillation, so the experiment is refused.
            warnings.warn(
                f"Relay experiment at operating_point={operating_point:.4f}: "
                f"the plant tripped at step {step}; Ku/Tu not read."
            )
            return {
                "Ku": None,
                "Tu": None,
                "amplitude": None,
                "raw_periods": [],
                "success": False,
                "tripped": True,
            }
        if hasattr(obs, "shape") and obs.shape == ():
            obs = (
                env.get_obs(state, params)
                if _accepts_params(env.get_obs)
                else env.get_obs(state)
            )

        if bool(done):
            break

        sign = 1.0 if error > 0 else (-1.0 if error < 0 else 0.0)
        if prev_sign != 0 and sign != 0 and sign != prev_sign:
            crossing_steps.append(step)
        if sign != 0:
            prev_sign = sign

        total_cycles_needed = n_settle_cycles + n_measure_cycles
        if len(crossing_steps) >= 2 * total_cycles_needed + 1:
            break

    if len(crossing_steps) < 2 * (n_settle_cycles + n_measure_cycles):
        warnings.warn(
            f"Relay experiment at operating_point={operating_point:.4f}: "
            f"only {len(crossing_steps)} zero-crossings detected "
            f"(need {2 * (n_settle_cycles + n_measure_cycles)}). "
            f"Ku/Tu may be unreliable."
        )
        if len(crossing_steps) < 4:
            return {
                "Ku": None,
                "Tu": None,
                "amplitude": None,
                "raw_periods": [],
                "success": False,
            }

    # Discard the settling cycles (2 crossings each).
    measure_crossings = crossing_steps[2 * n_settle_cycles :]
    errors_arr = np.array(error_history)

    half_periods = np.diff(measure_crossings)
    full_periods = []
    for i in range(0, len(half_periods) - 1, 2):
        full_periods.append(half_periods[i] + half_periods[i + 1])
    if not full_periods:
        full_periods = [2.0 * hp for hp in half_periods]

    Tu_steps = float(np.mean(full_periods))
    Tu = Tu_steps * float(params.delta_t)  # convert to seconds

    # Oscillation amplitude: peak-to-peak / 2 over the measured cycles.
    measure_start = measure_crossings[0]
    measure_end = (
        measure_crossings[-1] if len(measure_crossings) > 1 else len(errors_arr)
    )
    measured_errors = errors_arr[measure_start:measure_end]
    amplitude = (float(np.max(measured_errors)) - float(np.min(measured_errors))) / 2.0

    if amplitude < 1e-12:
        warnings.warn(
            f"Relay experiment at {operating_point:.4f}: zero oscillation amplitude."
        )
        return {
            "Ku": None,
            "Tu": None,
            "amplitude": 0.0,
            "raw_periods": full_periods,
            "success": False,
        }

    # Describing function: Ku = 4d / (pi A)
    Ku = 4.0 * relay_amplitude / (np.pi * amplitude)

    return {
        "Ku": Ku,
        "Tu": Tu,
        "amplitude": amplitude,
        "raw_periods": [float(p) for p in full_periods],
        "success": True,
    }


# Steady-state action finder


def _find_action_bias(
    env,
    params,
    reset_fn,
    state_index,
    setpoint_index,
    operating_point,
    action_dim=1,
    action_index=0,
    seed=0,
    n_bisect=15,
    settle_steps=500,
) -> float:
    """Bisect for the steady-state action that holds *operating_point*.

    Each probe runs ``settle_steps`` steps with a constant action and reads
    the final process variable.
    """
    key = jax.random.PRNGKey(seed)
    long_params = params.replace(
        max_steps_in_episode=max(settle_steps * 2, int(params.max_steps_in_episode))
    )

    step_env = jax.jit(env.step_env)

    def settle(action_val: float) -> float:
        state = reset_fn(key, long_params, operating_point)
        for _ in range(settle_steps):
            if action_dim == 1:
                action = action_val
            else:
                a = np.zeros(action_dim)
                a[action_index] = action_val
                action = jnp.array(a)
            _, state, _, done, info = step_env(key, state, action, long_params)
            if bool(info["tripped"]):
                raise TrippedDuringTest(
                    f"the bias search tripped the plant at action {action_val}: "
                    "the settled reading would be the restart's"
                )
            if bool(done):
                break
        obs = (
            env.get_obs(state, long_params)
            if _accepts_params(env.get_obs)
            else env.get_obs(state)
        )
        return float(obs[state_index])

    lo, hi = -1.0, 1.0
    pv_lo = settle(lo)
    pv_hi = settle(hi)
    target = operating_point

    if abs(pv_hi - pv_lo) < 1e-10:
        # The plant does not respond to the action.
        return 0.0

    # Order lo and hi so that PV rises from lo to hi.
    if pv_lo > pv_hi:
        lo, hi = hi, lo
        pv_lo, pv_hi = pv_hi, pv_lo

    for _ in range(n_bisect):
        mid = (lo + hi) / 2.0
        pv_mid = settle(mid)
        if pv_mid < target:
            lo = mid
        else:
            hi = mid

    return (lo + hi) / 2.0


# Multi-operating-point sweep


def relay_sweep(
    env,
    params,
    reset_fn: Callable,
    state_index: int,
    setpoint_index: int,
    target_range: tuple[float, float],
    n_points: int = 8,
    sign: int = 1,
    tuning_rule: str = "amigo",
    relay_amplitude: float = 0.5,
    hysteresis: float = 0.0,
    n_settle_cycles: int = 2,
    n_measure_cycles: int = 3,
    max_steps: int = 10_000,
    action_dim: int = 1,
    action_index: int = 0,
    action_bias: float | None = None,
    fixed_setpoint: float | None = None,
    build_action: Callable | None = None,
    measure_fn: Callable | None = None,
    error_fn: Callable | None = None,
    verbose: bool = True,
) -> dict:
    """Run relay experiments at N operating points and return a gain schedule.

    Parameters
    ----------
    sign : int
        +1 if increasing action increases the PV (positive gain plant),
        -1 if increasing action decreases the PV (negative gain, e.g. CSTR).
        Applied to the final (Kp, Ki, Kd).
    tuning_rule : str
        One of "amigo", "tyreus_luyben", "ziegler_nichols".

    Returns
    -------
    dict with keys:
        operating_points: list[float]
        Kp, Ki, Kd: list[float], the gains at each operating point
        relay_data: list[dict], the raw relay experiment results
        tuning_rule: str
    """
    rule_fn = TUNING_RULES[tuning_rule]
    targets = np.linspace(target_range[0], target_range[1], n_points)
    results = []
    Kp_list, Ki_list, Kd_list = [], [], []

    for i, target in enumerate(targets):
        if verbose:
            print(f"  Operating point {i + 1}/{n_points}: target={target:.4f}")

        res = relay_experiment(
            env,
            params,
            reset_fn,
            state_index=state_index,
            setpoint_index=setpoint_index,
            operating_point=float(target),
            relay_amplitude=relay_amplitude,
            hysteresis=hysteresis,
            n_settle_cycles=n_settle_cycles,
            n_measure_cycles=n_measure_cycles,
            max_steps=max_steps,
            seed=i,
            action_dim=action_dim,
            action_index=action_index,
            action_bias=action_bias,
            plant_sign=sign,
            fixed_setpoint=fixed_setpoint,
            build_action=build_action,
            measure_fn=measure_fn,
            error_fn=error_fn,
        )
        results.append(res)

        if res["success"] and res["Ku"] is not None:
            Kp, Ki, Kd = rule_fn(res["Ku"], res["Tu"])
            Kp *= sign
            Ki *= sign
            Kd *= sign
            if verbose:
                print(
                    f"    Ku={res['Ku']:.4f}, Tu={res['Tu']:.4f}s → "
                    f"Kp={Kp:.4f}, Ki={Ki:.4f}, Kd={Kd:.4f}"
                )
        else:
            Kp, Ki, Kd = None, None, None
            if verbose:
                print("    Relay failed — will interpolate from neighbours")

        Kp_list.append(Kp)
        Ki_list.append(Ki)
        Kd_list.append(Kd)

    # Failed points are interpolated from successful neighbours.
    _interpolate_gaps(Kp_list, targets)
    _interpolate_gaps(Ki_list, targets)
    _interpolate_gaps(Kd_list, targets)

    return {
        "operating_points": [float(t) for t in targets],
        "Kp": [float(k) for k in Kp_list],
        "Ki": [float(k) for k in Ki_list],
        "Kd": [float(k) for k in Kd_list],
        "relay_data": results,
        "tuning_rule": tuning_rule,
    }


def _interpolate_gaps(values: list, xs: np.ndarray):
    """Fill None entries by linear interpolation from non-None neighbours.

    Modifies *values* in-place. Raises ``RuntimeError`` if all entries are
    None, rather than returning a no-op PID.
    """
    good = [(i, v) for i, v in enumerate(values) if v is not None]
    if not good:
        raise RuntimeError(
            "relay autotune: every operating point failed (no zero-crossings). "
            "Plant likely doesn't oscillate under bang-bang relay (e.g. pure "
            "integrators like FourTank). Use a different tuning method "
            "(gradient or random search over Kp/Ki/Kd) for this plant."
        )
    if len(good) == len(values):
        return
    good_idx = np.array([g[0] for g in good])
    good_val = np.array([g[1] for g in good])
    for i, v in enumerate(values):
        if v is None:
            values[i] = float(np.interp(i, good_idx, good_val))


# Helpers


def _accepts_params(fn) -> bool:
    """Check if a get_obs function accepts a params argument."""
    import inspect

    sig = inspect.signature(fn)
    return "params" in sig.parameters
