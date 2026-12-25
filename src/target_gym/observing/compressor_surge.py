"""The compressor's observation-only MPC (v1 item 5), outside the task's
package so that no part hashes it (target_gym.observing).

The registry's planner (oracle.make_compressor_surge_mpc) fed the shared
estimator's belief (tests/compressor_surge/test_compressor_surge_observing_mpc.py).
"""

import math

from target_gym.compressor_surge.env import N_DEMAND_BLOCKS
from target_gym.compressor_surge.oracle import make_compressor_surge_mpc

#: A step beyond any episode: in the controller's model no schedule switches.
_NEVER = 10**6
#: What the observation-only MPC's estimator tracks: the machine's states, the
#: consumers' deviation and their live level, the positioner's queue and the
#: lagging transmitters' readings.
OBSERVED_FIELDS = (
    "m_c", "dp", "N", "N_ramp", "x", "demand_dev", "demand_levels[0]",
    "valve_cmds", "sensor_history",
)  # fmt: skip
#: Header pressure, suction and consumers' flows, speed, its setpoint and the
#: valve (``get_obs``). The header setpoint is constant [C3], so the filter's
#: model holds it from the reset; the surge counter is a count.
OBSERVED_CHANNELS = (0, 1, 2, 3, 4, 5)


def as_seen(params):
    """``params`` as the controller models the plant: neither schedule's
    blocks ever switch, so its plan and its filter hold the consumers' opening
    and the header setpoint in force now. When and to what they switch is what
    no controller knows."""
    return params.replace(demand_block_steps=_NEVER, setpoint_block_steps=_NEVER)


def demand_walk(params) -> float:
    """The live demand level's random walk a step: the schedule's
    ``N_DEMAND_BLOCKS - 1`` switches, each the difference of two levels uniform
    over ``demand_range`` (variance w^2 / 6), spread over the episode's steps."""
    lo, hi = params.demand_range
    switches = N_DEMAND_BLOCKS - 1
    return math.sqrt(
        switches * (hi - lo) ** 2 / 6.0 / float(params.max_steps_in_episode)
    )


def compressor_estimator(env, params, plan):
    """The shared filter on the plant as the controller models it
    (``as_seen``): ``params`` is the scenario's, noise included, whose noise it
    reads; ``plan`` the planner's (``experts.mpc.plan_params``)."""
    from target_gym.estimation import Estimator

    return Estimator(
        env, params, OBSERVED_FIELDS, channels=OBSERVED_CHANNELS,
        model=as_seen(plan), random_walk={"demand_levels[0]": demand_walk(params)},
    )  # fmt: skip


def observation_only_mpc(env, params, plan):
    """The MPC on the true model that reads the observation only (v1 item 5),
    the line ``scripts/record_v1.py`` records: the registry's planner on the
    plant as the controller models it (``as_seen``), fed the shared estimator's
    belief (``estimation.ObservationOnly``). A host policy: ``policy.reset()``,
    then ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly

    return ObservationOnly(
        make_compressor_surge_mpc(env, as_seen(plan)),
        compressor_estimator(env, params, plan),
    )
