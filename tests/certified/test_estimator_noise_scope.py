"""The observation-only MPC's estimator (target_gym.estimation) learns its
process noise from one step's spread over the env's noise draws. Actuator
scatter (``action_noise``) is keyed by the state's sensor key, not by the step
key the estimator varies, so the learned process noise leaves it out (audit
item oracle-23). The fix edits estimation.py, which every oracle and MPC-line
fingerprint hashes, so it waits for the next oracle re-record.

Until then the gap is latent only while no frozen scenario has actuator
scatter. Contract checked here, from the frozen records themselves: every
scenario of every v1 record has ``action_noise`` 0. The test fails the day a
scenario gains scatter, before an MPC line is recorded on an estimator that
misses it.
"""

import json
from importlib import resources


def test_no_frozen_scenario_has_actuator_scatter_the_estimator_would_miss():
    folder = resources.files("target_gym") / "data" / "v1"
    scattered = []
    for path in folder.iterdir():
        if not path.name.endswith(".json"):
            continue
        record = json.loads(path.read_text())
        for name, scenario in record["scoring"][
            "scenarios"
        ].items():  # params stored as text
            if float(scenario["params"].get("action_noise", 0.0)) != 0.0:
                scattered.append(f"{path.name}:{name}")
    assert not scattered, (
        "these scenarios have actuator scatter, which estimation._step_noise "
        f"leaves out of the process noise (oracle-23): {scattered}"
    )
