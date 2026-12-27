"""Gaps on a plant that differs from the design model (audit 2026-12-25,
tests-1: every other gap test uses a plant equal to the design, so a gap that
ignored the plant would pass them all).

Contract (docs/certified-evaluation.md, docs/transfer-track.md): ``gap(task,
policy, plant)`` is the policy's value on the plant's own environment and
params less its value on the design model, seed for seed; the compiled
``Evaluator`` estimates the same gap.

Oracle: the episodes run by hand, one at a time, through
``scorecard.host_episode`` on ``transfer.make_plant``'s environment and params
and on the design model's (no certified code on that path).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, scorecard, transfer
from target_gym.registry import REGISTRY

TASK, SCENARIO, SEEDS = "cstr", "normal", (200, 201)


class _Host:
    """The reference's law as a host policy, ``policy(obs)`` keeping memory."""

    def __init__(self):
        self.law = tg.make_reference(TASK)
        self._step = jax.jit(self.law.step)

    def reset(self):
        self.memory = self.law.reset()

    def __call__(self, obs):
        action, self.memory = self._step(self.memory, obs)
        return np.asarray(action)


def _by_hand(pid):
    spec, design = REGISTRY[TASK], tg.make_reference(TASK).params(SCENARIO)
    env, _ = transfer.make_plant(*pid)
    params = transfer.make_plant(*pid, params=design)[1]
    on_plant = [
        scorecard.host_episode(spec, params, _Host(), s, env=env)["cost"] for s in SEEDS
    ]
    on_design = [
        scorecard.host_episode(spec, design, _Host(), s)["cost"] for s in SEEDS
    ]
    return np.mean(on_plant) - np.mean(on_design), np.mean(on_design)


@pytest.mark.medium
def test_a_gap_on_a_changed_plant_is_its_episodes_less_the_designs():
    pid = transfer.list_plants(TASK, "dev", 1)[0]  # a PlantId is taken as a plant
    want, design = _by_hand(pid)
    got = certified.gap(TASK, tg.make_reference(TASK), SCENARIO, plant=pid, seeds=SEEDS)
    # Host steps against a compiled scan, float32 both: each value within
    # 5e-5 of itself (test_host_policies.py), so the gap within about 1e-4 of
    # the design's value. cstr's dev plants move the cost by 4 to 30 %.
    tol = 1e-4 * design
    assert got.mean == pytest.approx(want, abs=tol)
    assert abs(want) > 100 * tol


@pytest.mark.medium
def test_the_evaluators_gap_on_a_changed_plant_is_the_gap():
    pid = transfer.list_plants(TASK, "dev", 1)[0]
    ref = tg.make_reference(TASK)
    kw = dict(method="mc", episodes=32)
    ev = certified.Evaluator(TASK, ref, None, scenarios=[SCENARIO], plants=[pid], **kw)
    got = ev(None, seed=1)["plants"][0]["gap"]
    want = certified.gap(TASK, ref, SCENARIO, plant=pid, seed=2, **kw)
    # Independent episodes on each side: they agree within their errors, and
    # the plant moves the cost by far more than either error.
    assert abs(got.mean - want.mean) < 4 * np.hypot(got.se, want.se)
    assert abs(got.mean) > 10 * got.se and abs(want.mean) > 10 * want.se
