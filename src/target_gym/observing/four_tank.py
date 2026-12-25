"""four_tank's observation-only MPC (the line ``scripts/record_v1.py``
records; owner, 2026-12-08): the registry's shared-solver planner on the
shared filter's belief. Kept here, not in the task's ``oracle`` module, which
the charter record's oracle part hashes (``target_gym.observing``)."""


def observation_only_mpc(env, params, plan):
    """All four levels are read (0.5 mm, 1 mm steps); the setpoints are read
    exactly. The schedule (setpoint moves, the extra outlet, the cup) is hidden:
    the filter's model and the plan run without it, so an open outlet is a
    model error the filter's levels absorb and the plan does not know."""
    from target_gym.estimation import Estimator, ObservationOnly
    from target_gym.oracles.controller import Oracle
    from target_gym.pc_gym.four_tank.oracle import four_tank_model

    quiet = dict(setpoint_step=0.0, leak_fraction=0.0, cup_volume=0.0)
    model = plan.replace(**quiet)

    def known(state, obs):
        return state.replace(target_h1=obs[4], target_h2=obs[5])

    estimator = Estimator(
        env, params.replace(**quiet), ("h1", "h2", "h3", "h4"), model=model,
        channels=(0, 1, 2, 3), known=known,
    )  # fmt: skip
    return ObservationOnly(Oracle(env, model, "four_tank", four_tank_model), estimator)
