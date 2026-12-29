"""The oracles' drawn episodes sample the compressor's machine from its whole
range (re-audit round 6, item 1, 2026-12-28).

Contract (pilot's round 6 call; docs "What a value draws"):

- compressor_surge's protocol places seed ``s``'s machine in tenth ``s mod
  10`` of the line-shift range (``params_for_seed``). A count of drawn
  episodes that is not a multiple of ten then over-weights the first tenths,
  a bias the error cannot show. So where the oracles draw their own seeds
  (``method="mc"`` or ``"rqmc"`` without ``seeds=``), episode ``i`` runs
  seed ``i`` with the machine drawn over the whole range: the episode the
  task's own runner gives on that seed without the seed hook;
- where the caller names the seeds (``seeds=``, ``method="seed_set"``) the
  episodes are the protocol's, each seed's machine in its tenth, as
  ``tg.score`` and the records run them.
"""

from __future__ import annotations

import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, scorecard
from target_gym.registry import get

#: Under the reference, a machine's tenth moves most episodes' costs by about
#: 1e-6 (the controller keeps clear of every surge line); fast_approach's
#: tenth seed (stratum 9) comes close enough to surge for its cost to move
#: by about 20 % (measured 2026-12-28, exploratory), so ten seeds tell the
#: two machines apart.
TASK, SCENARIO = "compressor_surge", "fast_approach"
N = 10


class _NoSeedHook:
    """The task's environment without ``params_for_seed``: the machine is
    then drawn over the whole range on every seed."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        if name == "params_for_seed":
            raise AttributeError(name)
        return getattr(self._env, name)


def _runner_costs(seeds, hook: bool):
    spec, ref = get(TASK), tg.make_reference(TASK)
    env = spec.make_env()
    out = scorecard.rollouts(spec, ref.params(SCENARIO), ref, seeds,
                             env=env if hook else _NoSeedHook(env))  # fmt: skip
    return np.asarray(scorecard.episode_costs(spec, out), float)


@pytest.mark.medium
def test_drawn_episodes_draw_the_machine_over_its_whole_range():
    seeds = [certified.FIRST_SEED + i for i in range(N)]
    e = certified.sample(TASK, tg.make_reference(TASK), SCENARIO, method="mc",
                         episodes=N)  # fmt: skip
    # float32 costs summed over the episode in two compiled programs agree to
    # about 1e-5 (measured: at most 8e-6 between the two runners here).
    np.testing.assert_allclose(e.costs, _runner_costs(seeds, hook=False), rtol=1e-5)


@pytest.mark.medium
def test_named_seeds_keep_the_protocols_machine():
    seeds = [certified.FIRST_SEED + i for i in range(N)]
    v = certified.value(TASK, tg.make_reference(TASK), SCENARIO, method="mc",
                        seeds=seeds)  # fmt: skip
    np.testing.assert_allclose(
        v.mean, _runner_costs(seeds, hook=True).mean(), rtol=1e-5
    )
