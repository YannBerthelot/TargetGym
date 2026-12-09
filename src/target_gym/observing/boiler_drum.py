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
    not show, is the load's move over a step while it ramps. Neither the filter
    nor the plan expects an upset (``event_kind`` 0) until it shows: an ID fan
    trip as the firing cap (obs 10), a feed pump trip as the feedwater cap (obs
    11). From the step it shows, the belief holds it, re-anchored each step as
    the plan is: the runback runs on from the load read now, at the rate the
    load's last move shows (the mean until it shows one), and the standby
    pump's delay counts down from the step the feed cap showed (its mean),
    ending once the cap lifts."""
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
        fall = (state.load_from - obs[7]) / model.delta_t  # the last step's
        seen = jnp.abs(fall)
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
        state = state.replace(actuator_held=jnp.where(first, held, state.actuator_held))
        # An upset shows as a cap below full (obs 10, 11): the belief holds it
        # from the step it is first read. Its strike is re-anchored at now each
        # step, as the plan is, so the runback runs on from the load read now
        # and the part already run is not counted again (load_plan). Its rate
        # is the load's fall over the last step, once the runback has run one.
        kind = jnp.where(obs[10] < 99.99, 1, jnp.where(obs[11] < 99.99, 2, 0))
        new = (kind > 0) & (state.event_kind == 0)
        held = jnp.where(new, kind, state.event_kind)
        since = jnp.where(new, 0.0, seconds - state.event_time)
        steepest = model.runback_rate_range[1] / 100.0 * model.q_steam_nominal / 60.0
        running = (held > 0) & ~new & (fall > 0.0) & (fall <= 1.2 * steepest)
        # The standby pump's delay counts down from the step the feed cap
        # showed, and ends once the cap lifts (obs 11 back at full).
        pump = jnp.where(
            obs[11] < 99.99,
            jnp.maximum(state.standby_delay - since, model.delta_t),
            0.0,
        )
        return state.replace(
            event_kind=held.astype(jnp.asarray(state.event_kind).dtype),
            event_time=jnp.where(held > 0, seconds, state.event_time),
            event_until=jnp.where(new, seconds + model.event_hold, state.event_until),
            event_rate=jnp.where(running, fall, state.event_rate),
            standby_delay=jnp.where(held == 2, pump, state.standby_delay),
        )

    fields = ("V_wt", "alpha_r", "V_sd", "pressure", "level")
    # Process noise a step (ours): the quiet model leaves out the upsets, so
    # without it the filter would trust its model past a cap and stop reading.
    walk = {"V_wt": 0.02, "V_sd": 0.02, "pressure": 0.02}
    estimator = Estimator(
        env, params.replace(event_kind=0), fields, model=model, channels=(0, 1, 2),
        known=known, random_walk=walk,
    )  # fmt: skip
    # The planner holds the level inside the trips, backed off by the widths
    # file's 0.5 mm (K11), which covers a plan on the true state. On the
    # belief, the level is known to the filter's error, so each trip is backed
    # off by two sigma of the level's reading more (the 2-sigma rule for
    # give-away zones, charter amendment 7): on a runback the plan rides the
    # low trip for minutes, and at 0.5 mm the plant spent 10 s past it.
    (sigma,) = [r.sigma for r in env.readings if r.field == "level"]
    margin = 2.0 * float(sigma)

    def backed_off(env, p):
        built = boiler_model(env, p)
        level, *others = built.limits
        level = level._replace(lo=level.lo + margin, hi=level.hi - margin)
        return built._replace(limits=(level, *others))

    return ObservationOnly(Oracle(env, model, "boiler_drum", backed_off), estimator)
