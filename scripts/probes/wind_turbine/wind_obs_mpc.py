"""Probe only: wind_turbine's observation-only MPC, for the item-5 test.

- ``OnlineRainflow``: the registry's receding oracle (``make_wind_turbine_mpc``)
  with the tower's fatigue planned as the ceiling plans it, by rainflow rows
  (``oracle.rainflow_rows``), counted online (Loew and Bottasso, WES 7, 1605,
  2022): before each solve, on the last plan shifted one step and rerun from
  the state now, from the state's open turning points. The registry's receding
  slot plans no tower at all.
- ``observation_only_mpc(env, params, plan)``: that oracle fed the shared EKF's
  belief (``estimation.ObservationOnly``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from target_gym.energy.wind_turbine import oracle as O
from target_gym.energy.wind_turbine.env import tower_base_moment
from target_gym.oracles.controller import enable_x64, float64

#: What the filter estimates: the rotor, the actuators, the tower's mode,
#: Oye's lag, the hub's turbulence and the rotor filter's two lags of it, and
#: the window's mean wind (drawn at the reset from the scenario's range).
FIELDS = (
    "omega",
    "pitch",
    "torque",
    "x_tower",
    "v_tower",
    "w_induced",
    "v_turb",
    "v_lag_fast",
    "v_lag_slow",
    "v_mean",
)


class OnlineRainflow:
    """``oracle`` (an ``oracles.controller.Oracle`` on ``wind_model``) with the
    tower's rainflow rows counted before each solve on the plan it warm starts
    from. ``step(obs, state)`` as the oracle's."""

    def __init__(self, oracle, rows: bool = True):
        self.o, self.use_rows = oracle, rows
        self.P = int(oracle.P)
        base = oracle.model.data
        self._zero = (np.zeros((self.P, 2)), np.zeros((self.P, 2)), 0.0)
        self.rows = self._zero
        if rows:
            oracle.model = oracle.model._replace(data=lambda s: (*base(s), self.rows))
        step = oracle.model.step
        p = oracle.params
        self._p = p

        def moments(d, x0, us):
            def f(x, inp):
                u, t = inp
                x1 = step(d, x, u, t)[0]
                return x1, tower_base_moment(x1[3], p)

            return jax.lax.scan(f, x0, (us, jnp.arange(us.shape[0])))[1]

        self._moments = jax.jit(moments)
        self.row_seconds = []

    @property
    def certificates(self):
        return self.o.certificates

    def reset(self):
        self.o.reset()
        self.rows = self._zero

    def _count(self, state):
        """The rows on the plan the next solve warm starts from."""
        prev = self.o._plan
        if prev is None:
            us = np.zeros((self.P, 2))
        else:
            mv = np.asarray(self.o.shooting.moves(prev), float)
            us = np.concatenate([mv[1:], mv[-1:] * 0.0], axis=0)
        with enable_x64():
            st = float64(state)
            m = self.o.model
            task = (*m.data(st)[:8], self._zero)
            d = {"task": task, "widths": jnp.asarray(self.o.widths)}
            x0 = m.state_x(st)
            moments = np.asarray(self._moments(d, x0, jnp.asarray(us)))
        return O.rainflow_rows(
            np.asarray(state.moment_stack),
            int(state.moment_depth),
            float(state.moment),
            moments,
            float(self._p.fatigue_exponent),
        )

    def step(self, obs, state):
        if self.use_rows:
            self.rows = self._count(state)
        return self.o.step(obs, state)


def receding_mpc(env, plan, params, rows: bool = True, horizon=None):
    """The registry's receding oracle on ``plan`` (noise zeroed), backed off by
    ``params``' turbulence, with or without the tower's online rows, planning
    ``horizon`` steps ahead in place of the horizon file's P if given."""
    from target_gym import records

    load = records.load_row
    if horizon is not None:
        def short(kind, name, _load=load):
            row = _load(kind, name)
            return {**row, "P": int(horizon)} if kind == "oracle_horizons" else row

        records.load_row = short
    try:
        oracle = O.make_wind_turbine_mpc(env, plan, disturbances=params)
    finally:
        records.load_row = load
    return OnlineRainflow(oracle, rows)


def known_events(p_rated):
    """What the controller knows of the events: the rating it reads (obs[4],
    MW, exact), held from now on, and no gust ahead. The filter's own start
    would carry its template reset's draws of both."""

    def known(state, obs):
        rating = obs[4] * 1.0e6
        z = jnp.zeros_like(state.gust_c0)
        return state.replace(
            target_power=rating.astype(state.target_power.dtype),
            gust_t0=jnp.asarray(-1.0, state.gust_t0.dtype),
            derate_t0=jnp.asarray(0.0, state.derate_t0.dtype),
            derate_c0=z,
            derate_level=(rating / p_rated).astype(state.derate_level.dtype),
            derate_until=jnp.asarray(1.0e9, state.derate_until.dtype),
        )

    return known


def observation_only_mpc(env, params, plan, rows: bool = True, horizon=None, mpc_plan=None, **filter_kw):
    """``mpc_plan``: the planner's own params in place of ``plan`` (a tighter
    overspeed level, say); the filter keeps ``plan``, the plant's physics."""
    from target_gym.estimation import Estimator, ObservationOnly

    walk = filter_kw.pop("walk", None)
    rw = {"v_mean": float(walk)} if walk else None
    est = Estimator(
        env, params, FIELDS, model=plan, random_walk=rw,
        known=known_events(float(params.P_rated)), **filter_kw,
    )  # fmt: skip
    mpc = receding_mpc(env, plan if mpc_plan is None else mpc_plan, params, rows, horizon)
    return ObservationOnly(mpc, est)
