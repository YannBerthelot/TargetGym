"""A hidden plant pairs with the design model under RQMC whenever the two make
the same reset draws (found by the transfer stream on 2026-12-26).

Contract (docstrings of ``reset_draws`` and ``gap``, docs "Comparing two
runs"):

- ``reset_draws`` marks a draw inert when it only feeds the reset's reading,
  whichever wrapper (a transfer ``PlantEnv``) calls the inner environment's
  ``get_obs``: a plant that adds no memory of the reset reading makes the
  design's draws, inert alike (hvac's dev plants, which carry no delay or
  response entry);
- ``gap`` under RQMC pairs a plant with the design model when their draws
  have the same kinds and sizes, holding a draw fixed only where it is inert
  on both; the gap then agrees with plain MC's gap on the same plant;
- a plant whose draws differ in kind or size is still refused (ValueError;
  test_value_api.py and test_evaluator.py hold that).

Oracle: the design's own draw log for the first point; plain MC's gap, an
estimator that does not depend on the draws' layout, for the second.
"""

from __future__ import annotations

import math

import pytest

import target_gym as tg
from target_gym import certified, transfer
from target_gym.registry import get


def _inert(log):
    return [bool(d["inert"]) for d in log]


def test_a_plant_without_reset_memory_makes_the_designs_draws_inert_alike():
    params = tg.make_reference("hvac").params("normal")
    design = certified.reset_draws(get("hvac").make_env(), params)
    p = transfer.plant(transfer.list_plants("hvac", "dev", 1)[0])
    plant = certified.reset_draws(p.env, p.apply(params))
    assert any(_inert(design))
    assert _inert(plant) == _inert(design)


@pytest.mark.medium
def test_rqmc_pairs_a_plant_that_remembers_its_reset_reading_and_agrees_with_mc():
    ref = tg.make_reference("cstr")
    pid = transfer.list_plants("cstr", "dev", 1)[0]
    kw = dict(episodes=256, replicates=8, seed=3)
    q = certified.gap("cstr", ref, "normal", plant=pid, method="rqmc", **kw)
    m = certified.gap("cstr", ref, "normal", plant=pid, method="mc", **kw)
    # Two independent unbiased estimates of one gap: within 4 joint SEs.
    assert abs(q.mean - m.mean) < 4 * math.hypot(q.se, m.se)
