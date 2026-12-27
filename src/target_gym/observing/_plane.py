"""The 2D aircraft family's observation-only MPC, the line ``scripts/record_v1.py``
records (v1 item 5): the expert's set points planned over its closed loop within
half the bands (``observing.aircraft_setpoint``), fed the shared estimator's
belief. It lives here, not in ``plane/oracle.py``: it runs the expert's loops,
and a task's registered oracle module reads no expert code
(``tests/oracles/test_process_oracles.py``; owner, 2026-12-14).
"""


def observation_only_mpc(env, params, plan):
    """``plan`` is ``plan_params``'s; the builder takes the same with no restart.
    A host policy: ``policy.reset()``, then ``policy(obs)``."""
    from target_gym.observing import aircraft_setpoint

    del plan  # aircraft_setpoint.plan_for builds the same from params
    return aircraft_setpoint.observation_only_mpc(env.registry_name, env, params)
