"""The planning horizon by Cooper's DMC recipe, as pure functions.

The sample time is Cooper's T_c, P = N + M, and every CV counts in the
maximum. T is the controller's sample time T_c, dt the task's step, Int(x) the
floor.

``scripts/measure_oracle_horizons.py`` applies it to the bump-test fits of
``target_gym.identification`` and writes ``data/oracle_horizons/``.
"""

from __future__ import annotations

import math

__all__ = ["cooper_horizons", "dead_time_samples", "effective_dead_time"]
__all__ += ["episode_samples", "horizon_at", "sample_steps", "sample_time"]
__all__ += ["ramp_samples", "task_horizon", "task_ramp"]


def _int(x: float) -> int:
    """Cooper's Int(x), the floor, with float round-off below 1e-9 forgiven
    (0.15 / 0.05 is 2.9999999999999996 in binary)."""
    return math.floor(x + 1e-9)


def sample_time(fit: dict) -> float:
    """T_c for one fit: max(0.1 tau, 0.5 theta). An integrating fit's
    tau is its lag tau2."""
    tau = fit["tau"] if fit["model"] == "fopdt" else fit["tau2"]
    return max(0.1 * tau, 0.5 * fit["theta"])


def sample_steps(sample_times, dt: float) -> int:
    """T_c for a task: the smallest T_c over its pairs and seeds, rounded down
    to whole task steps, at least one."""
    return max(1, _int(min(sample_times) / dt))


def dead_time_samples(theta: float, T: float) -> int:
    """k = Int(theta / T) + 1, theta the fitted delay."""
    return _int(theta / T) + 1


def effective_dead_time(theta: float, T: float, tau2: float) -> float:
    """theta_e = theta + T / 2 + tau2 / 2."""
    return theta + T / 2 + tau2 / 2


def cooper_horizons(fit: dict, T: float) -> tuple[int, int, int]:
    """``(N, M, P)`` for one fit at sample time ``T``: N = Int(5 tau_x / T) + k,
    M = Int(tau_x / T) + k, P = N + M, with tau_x the fit's tau when it is
    self-regulating and tau_CL = sqrt(10) theta_e when it integrates."""
    k = dead_time_samples(fit["theta"], T)
    if fit["model"] == "fopdt":
        tau_x = fit["tau"]
    else:
        tau_x = math.sqrt(10.0) * effective_dead_time(fit["theta"], T, fit["tau2"])
    N, M = _int(5 * tau_x / T) + k, _int(tau_x / T) + k
    return N, M, N + M


def task_horizon(fits: dict, dt: float, quiet: dict | None = None):
    """The horizon over a task's valid fits, ``{key: fit}`` with a key per pair
    and seed: ``(T_c in steps, {key: (N, M, P)}, the key with the largest P)``.
    ``quiet`` fits, which failed only the validity check at a fit of at least
    95 %, count toward P and set no T_c. With no valid fit there is no protocol
    horizon, ``(None, {}, None)``: the task keeps its current oracle."""
    if not fits:
        return None, {}, None
    tc = sample_steps([sample_time(f) for f in fits.values()], dt)
    both = {**(quiet or {}), **fits}
    rows = {key: cooper_horizons(f, tc * dt) for key, f in both.items()}
    return tc, rows, max(rows, key=lambda key: rows[key][2])


def ramp_samples(span: float, gain: float, rate: float, T: float) -> int:
    """The samples of ``T`` a move limited to ``rate`` takes to carry its CV
    across ``span``, span / (|gain| rate), rounded up."""
    return math.ceil(span / (abs(gain) * rate) / T - 1e-9)


def task_ramp(fits: dict, cv: str, span: float, rates: dict, T: float):
    """The longest ramp over a task's fits ``{(mv, cv, seed): fit}`` of tracked
    ``cv`` and the rate-limited MVs in ``rates``, and the key that sets it,
    ``(0, None)`` with none. A bump test is too small to reach a rate limit, so
    a large move's ramp is added to the horizon Cooper's recipe gives. An
    integrating fit has no settled gain, so it is skipped."""
    rows = {
        key: ramp_samples(span, fit["k"], rates[key[0]], T)
        for key, fit in fits.items()
        if key[1] == cv and key[0] in rates and fit.get("model") != "integrating_lag"
    }
    if not rows:
        return 0, None
    top = max(rows, key=rows.get)
    return rows[top], top


def episode_samples(n_steps: int, tc_steps: int) -> int:
    """N_ep in T_c samples: the solves an episode of ``n_steps`` holds, the
    last one cut short if ``tc_steps`` does not divide it."""
    return -(-n_steps // tc_steps)


def horizon_at(P: int, n_ep: int, k: int) -> int:
    """H_k = min(P, N_ep - k) at sample ``k`` of an ``n_ep``-sample
    episode, so the plan never runs past the episode's end."""
    if not 0 <= k < n_ep:
        raise ValueError(f"sample {k} is outside an episode of {n_ep} samples")
    return min(P, n_ep - k)
