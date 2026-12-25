"""``patrol_range_bearing``'s observation-only MPC, the line ``scripts/record_v1.py``
records (the owner's "finished", 2026-12-08). The planner is the patrol tasks'
own (``_patrol``); the lead is placed from range, azimuth and elevation, and the lead's broadcast velocity.
"""

from target_gym.observing._patrol import PatrolObservationMPC


def observation_only_mpc(env, params, plan):
    """``patrol_range_bearing``'s observation-only MPC: the slot oracle's residual planner
    (``OBS_HORIZON`` steps, ``OBS_ITERATIONS`` Adam iterations at ``OBS_LR``,
    within ``OBS_RESIDUAL``) over the shipped expert's law, fed a belief rebuilt
    from the observation. ``params`` is the scenario's configuration, ``plan``
    the planner's (its noise zeroed, ``plan_params``). A host policy:
    ``policy.reset()``, then ``policy(obs)``."""
    return PatrolObservationMPC(env, params, plan, "patrol_range_bearing")
