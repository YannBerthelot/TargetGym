"""A host policy's episode on a seed is the protocol's episode on that seed
(round 6 follow-up, 2026-12-28).

Contract (``benchmark.seed_params``: "Every protocol run that resets a seed
goes through here, so a seed names the same episode in ``run_policy``, the
ceiling and the scripts"): ``scorecard.host_episode`` on seed ``s`` runs the
parameters ``params_for_seed`` makes for ``s``, as the compiled runner
(``scorecard.rollouts``) does. On compressor_surge that places the machine in
tenth ``s mod 10`` of its range, so a host policy's ``seed_set`` value and
``tg.score`` line match the compiled path and the records seed by seed.
"""

from __future__ import annotations

import numpy as np
import pytest

import target_gym as tg
from target_gym import scorecard
from target_gym.registry import get

#: fast_approach's seed in tenth 9 comes close to surge under the reference,
#: so its cost moves by about 20 % with the machine's tenth (measured
#: 2026-12-28, exploratory); elsewhere the tenth moves a cost by about 1e-6.
TASK, SCENARIO, SEED = "compressor_surge", "fast_approach", 10_000_009


@pytest.mark.medium
def test_a_host_episode_runs_the_seeds_protocol_parameters():
    spec, ref = get(TASK), tg.make_reference(TASK)
    params = ref.params(SCENARIO)
    host = scorecard.host_episode(spec, params, ref, SEED)["cost"]
    out = scorecard.rollouts(spec, params, ref, [SEED])
    compiled = float(scorecard.episode_costs(spec, out)[0])
    # Host steps and one compiled program agree to float32 rounding, about
    # 1e-6 relative over an episode; the tenth moves this cost by about 0.2.
    np.testing.assert_allclose(host, compiled, rtol=1e-4)
