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

Re-audit 2 (2026-12-26), item 3: ``sample(draws=log)`` holds a draw at its
midpoint where ``log`` marks it inert. A draw this run uses but ``log`` holds
fixed would bias the value without a sign, so it is refused (ValueError), as
``Evaluator`` refuses plants whose draws it was built to hold fixed.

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


def test_joint_draws_hold_a_draw_fixed_only_where_every_run_ignores_it():
    # Oracle: the two logs reset_draws gives on their own, combined by the
    # rule "inert only where inert on the design and on every plant".
    params = tg.make_reference("cstr").params("normal")
    design = certified.reset_draws(get("cstr").make_env(), params)
    pid = transfer.list_plants("cstr", "dev", 1)[0]
    p = transfer.plant(pid)
    plant = certified.reset_draws(p.env, p.apply(params))
    joint = certified.joint_draws("cstr", tg.make_reference("cstr"), "normal", [pid])
    assert _inert(joint) == [a and b for a, b in zip(_inert(design), _inert(plant))]


@pytest.mark.medium
def test_samples_laid_on_the_joint_draws_pair_a_plant_that_remembers_its_reading():
    ref = tg.make_reference("cstr")
    pid = transfer.list_plants("cstr", "dev", 1)[0]
    log = certified.joint_draws("cstr", ref, "normal", [pid])
    kw = dict(method="rqmc", episodes=64, replicates=4, seed=3, draws=log)
    d = certified.sample("cstr", ref, "normal", **kw)
    e = certified.sample("cstr", ref, "normal", plant=pid, **kw)
    g = certified.paired(e, d)
    # The same quantity as gap's own RQMC pairing on the same points.
    q = certified.gap("cstr", ref, "normal", plant=pid, method="rqmc",
                      episodes=64, replicates=4, seed=3)  # fmt: skip
    assert g.mean == pytest.approx(q.mean, rel=1e-6)
    assert g.se == pytest.approx(q.se, rel=1e-6)


def test_sample_refuses_a_log_that_holds_fixed_a_draw_the_run_uses():
    ref = tg.make_reference("cstr")
    log = certified.joint_draws("cstr", ref, "normal")
    live = [i for i, d in enumerate(log) if not d["inert"]]
    assert live  # the reset has a draw that changes the episode
    log[live[0]] = dict(log[live[0]], inert=True)
    with pytest.raises(ValueError, match="draw"):
        certified.sample("cstr", ref, "normal", method="rqmc", episodes=8,
                         replicates=4, draws=log)  # fmt: skip
