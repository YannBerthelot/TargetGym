"""``certified.gap`` takes its arguments as ``certified.value`` does (audit item
oracle-19): task, policy and scenario by position, the plant by name.

Contract: ``gap(task, policy, scenario, plant=plant)`` is the gap; the form
before 0.10.0, ``gap(task, policy, plant, scenario)`` with the scenario by
position or by name, still runs and gives the same gap, with a
DeprecationWarning; a call without a plant is refused.

Oracle: the two forms run the same episodes (``seeds=``, plain MC on the same
seeds), so they give the same value to the bit.
"""

from __future__ import annotations

import pytest

import target_gym as tg
from target_gym import certified, transfer

TASK, SCENARIO = "cstr", "normal"


def test_a_gap_without_a_plant_is_refused():
    with pytest.raises(TypeError, match="plant"):
        certified.gap(TASK, tg.make_reference(TASK), SCENARIO)


@pytest.mark.medium
@pytest.mark.parametrize("by_name", [False, True])
def test_the_old_positional_plant_still_runs_with_a_warning(by_name):
    ref, pid = tg.make_reference(TASK), transfer.list_plants(TASK, "dev", 1)[0]
    new = certified.gap(TASK, ref, SCENARIO, plant=pid, seeds=[200, 201])
    with pytest.warns(DeprecationWarning, match="plant="):
        if by_name:  # transfer.evaluate's own call before 0.10.0
            old = certified.gap(TASK, ref, pid, scenario=SCENARIO, seeds=[200, 201])
        else:
            old = certified.gap(TASK, ref, pid, SCENARIO, seeds=[200, 201])
    assert (old.mean, old.se) == (new.mean, new.se)
