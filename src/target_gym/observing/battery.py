"""battery's observation-only MPC (the line ``scripts/record_v1.py``
records; owner, 2026-12-08): the registry's period planner on the shared
filter's belief. Kept here, not in the task's ``oracle`` module, which the
charter record's oracle part hashes (``target_gym.observing``)."""


def observation_only_mpc(env, params, plan):
    """The battery's planner (``BaselineOracle``: the open periods' baselines on
    the signal's mean path, searched again as each period opens) on the shared
    filter's belief. The filter estimates the true charge, the BMS's error and
    drift and the signal's state from the BMS report and the cell voltage
    (channels 0 and 1); the meter, the requirement, the contracted response,
    the locked baselines, the four known prices and the period's state are read
    exactly. A long deviation shows only through the signal."""
    import jax.numpy as jnp

    from target_gym.energy.battery.env import (
        N_PERIODS,
        contracted_power,
        period_of,
        response_volume,
    )
    from target_gym.energy.battery.oracle import BaselineOracle
    from target_gym.estimation import Estimator, ObservationOnly

    def known(state, obs):
        k = period_of(state.time, plan)
        locked = (k + jnp.arange(3)) % N_PERIODS
        priced = (k + jnp.arange(4)) % N_PERIODS
        volume = response_volume(plan)
        return state.replace(
            T_cell=obs[2], power=obs[3] * 1e6, target_power=obs[4] * 1e6,
            regulation=obs[5] * contracted_power(plan),
            baselines=state.baselines.at[locked].set(obs[6:9] * 1e6),
            deficit_export=volume - obs[9] * 3.6e9,
            deficit_import=volume - obs[10] * 3.6e9,
            unavailable=obs[12], prices=state.prices.at[priced].set(obs[13:17]),
        )  # fmt: skip

    fields = ("soc", "soc_error", "soc_drift", "signal_x")
    estimator = Estimator(env, params, fields, model=plan, channels=(0, 1), known=known)
    return ObservationOnly(BaselineOracle(env, plan), estimator)
