"""Host policies in ``certified.value`` and ``certified.gap``.

Contract (pilot, 2026-12-06: an MPC run on the host, SciPy or host-stepped,
needs its sim-to-real gap without a script of its own):

- a policy that runs on the host (``tg.score``'s host form: a callable keeping
  its own memory, or a ``FullState``) is run one episode at a time, as
  ``tg.score`` runs it, on the design model or on the plant (the plant's own
  environment and params);
- its methods are those that need no scripted draws: ``"mc"`` and
  ``"seed_set"``; ``"auto"`` picks ``"seed_set"`` where the task's does, else
  ``"mc"``; RQMC and the compiled evaluator's methods are refused (ValueError);
- its gap pairs the plant and the design seed for seed (common random
  numbers), so a plant equal to the design has a gap of exactly 0;
- the same law gives the same value and gap on the host as compiled, on the
  same seeds, up to float32 order.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, transfer
from target_gym.registry import REGISTRY


class _Host:
    """The reference as a host policy: ``policy(obs)`` keeping its memory."""

    def __init__(self, task, scenario):
        from target_gym.certified import _of

        self.law = _of(tg.make_reference(task), scenario)
        self._step = jax.jit(self.law.step)

    def reset(self):
        self.memory = self.law.reset()

    def __call__(self, obs):
        action, self.memory = self._step(self.memory, obs)
        return np.asarray(action)


def test_rqmc_refuses_a_host_policy():
    with pytest.raises(ValueError):
        certified.value("cstr", _Host("cstr", "normal"), "normal", method="rqmc")


@pytest.mark.medium
def test_a_host_policys_gap_on_a_plant_equal_to_the_design_is_zero():
    same = certified.Plant(REGISTRY["cstr"].make_env(), lambda p: p)
    g = certified.gap(
        "cstr", _Host("cstr", "normal"), "normal", plant=same, method="mc", episodes=2
    )
    assert g.mean == 0.0 and g.se == 0.0


# The same law on the host and compiled, on the plant: one jitted step a call
# against a scanned rollout, float32 both, so the costs agree to float32 order
# over up to 20,160 summed steps (bob, 2026-12-06: 6e-6 of the reactor's cost);
# the bound is the record check's 5e-5. A plant whose environment was not
# threaded through would give the design's cost, off by the whole gap (cstr's
# and the reactor's dev plants: 4 to 30 % of the cost).
@pytest.mark.medium
@pytest.mark.parametrize(
    "task, scenario", [("cstr", "normal"), ("reactor", "baseload")]
)
def test_on_a_plant_the_host_policy_scores_as_its_compiled_law(task, scenario):
    plant = transfer.plant(transfer.list_plants(task, "dev", 1)[0])
    kw = dict(plant=plant, method="mc", episodes=1, seed=3)
    host = certified.value(task, _Host(task, scenario), scenario, **kw)
    compiled = certified.value(task, tg.make_reference(task), scenario, **kw)
    assert host.method == "mc"
    assert host.mean == pytest.approx(compiled.mean, rel=5e-5)
