"""boiler_drum's observation-only MPC (the line ``scripts/record_v1.py``
records; owner, 2026-12-08): the registry's shared-solver planner on the
shared filter's belief. Kept here, not in the task's ``oracle`` module, which
the charter record's oracle part hashes (``target_gym.observing``)."""


def observation_only_mpc(env, params, plan):
    """The shared solver's planner (``boiler_model``) on the shared filter's
    belief. The filter estimates the hidden water volume, riser quality and
    steam under the surface with the pressure and level, from the level,
    pressure and steam-flow readings (channels 0 to 2). The load plan, the
    pressure setpoint and the actuators' positions are read exactly, the plan
    re-anchored at the load now each step; its rate, which the observation does
    not show, is the load's move over a step while it ramps. Neither the filter nor the plan models an
    upset (``event_kind`` 0): one shows only as the plan's runback load."""
    import jax.numpy as jnp

    from target_gym.boiler_drum.env import plan_seconds, steady_state
    from target_gym.boiler_drum.oracle import boiler_model
    from target_gym.estimation import Estimator, ObservationOnly
    from target_gym.oracles.controller import Oracle

    model = plan.replace(event_kind=0)

    def known(state, obs):
        # The plan is re-anchored at the load now each step: from obs 7 toward
        # obs 8, from now or from when the ramp starts (obs 9). Its rate shows
        # as the load's move over one step, while it ramps; a move faster than
        # the scenario's fastest ramp is the first step's anchor, not a rate.
        seconds = plan_seconds(state, model)
        fastest = model.ramp_rate_range[1] / 100.0 * model.q_steam_nominal / 60.0
        seen = jnp.abs(obs[7] - state.load_from) / model.delta_t
        moving = (obs[9] <= 0.0) & (jnp.abs(obs[8] - obs[7]) > 1e-3)
        moving = moving & (seen > 0.0) & (seen <= 1.2 * fastest)
        state = state.replace(
            q_demand=obs[7], load_from=obs[7], load_to=obs[8],
            ramp_start=seconds + obs[9],
            ramp_rate=jnp.where(moving, seen, state.ramp_rate),
            target_pressure=obs[6], Q_fuel=obs[3] * model.Q_max / 100.0,
            q_feed=obs[4] * model.q_feed_max / 100.0,
        )  # fmt: skip
        # The window starts lined out (``steady_state``) at the load and the
        # setpoint it reads: the belief starts there, not at the prior's mean.
        V_wt, alpha_r, V_sd, level_ref, _ = steady_state(model, obs[6], obs[7])
        first = state.time == 0
        state = state.replace(
            V_wt=jnp.where(first, V_wt, state.V_wt),
            alpha_r=jnp.where(first, alpha_r, state.alpha_r),
            V_sd=jnp.where(first, V_sd, state.V_sd),
            level_ref=jnp.where(first, level_ref, state.level_ref),
            pressure=jnp.where(first, obs[6], state.pressure),
            q_steam=jnp.where(first, obs[7], state.q_steam),
        )
        # The actuators start where the reset left them, as the plant's do.
        held = env.initial_action(state, model)
        return state.replace(actuator_held=jnp.where(first, held, state.actuator_held))

    fields = ("V_wt", "alpha_r", "V_sd", "pressure", "level")
    # Process noise a step (ours): the quiet model leaves out the upsets, so
    # without it the filter would trust its model past a cap and stop reading.
    walk = {"V_wt": 0.02, "V_sd": 0.02, "pressure": 0.02}
    estimator = Estimator(
        env, params.replace(event_kind=0), fields, model=model, channels=(0, 1, 2),
        known=known, random_walk=walk,
    )  # fmt: skip
    return ObservationOnly(Oracle(env, model, "boiler_drum", boiler_model), estimator)
