"""What a catalogue page states about its catalogue, generated from it.

Contract (audit items s2r-12, s2r-13 and s2r-20, 2026-12-25; ``Entry``'s
docstring for ``basis``):

- an entry's ``basis`` agrees with its source text: a source that calls
  itself unsourced or ours is graded ``ours``, one that calls itself weak is
  graded ``weak`` (or ``ours``);
- ``report.catalogue_facts`` says, per split, which classes the plants carry
  (instrument, actuator, dynamics), how many entries rest on each basis, and
  each delay's bound at levels 1 to 3 in whole control steps, the delay a
  plant runs (``round(v / dt)``).
"""

import re

import pytest

import target_gym as tg
from target_gym.transfer import catalogue, report


@pytest.mark.parametrize("task", report.tasks())
def test_each_entrys_basis_agrees_with_its_source(task):
    for e in catalogue(task):
        text = e.source
        if re.search(r"\b(UNSOURCED|unsourced)\b", text) or text.startswith("ours:"):
            assert e.basis == "ours", e.name
        elif re.search(r"\bweak:", text):
            assert e.basis in ("weak", "ours"), e.name


def test_the_facts_count_the_kiln_entries_by_basis():
    # 11 entries, 7 graded ours in the catalogue (audit s2r-20).
    facts = report.catalogue_facts("cement_kiln")
    assert facts["basis"] == {"sourced": 4, "ours": 7}


def test_the_facts_name_the_classes_each_split_carries():
    # reactor: dev has instrument errors and dynamics (spreads, the
    # boronmeter); test adds the makeup valves, an actuator class.
    facts = report.catalogue_facts("reactor")
    assert facts["classes"] == {
        "dev": ["instrument", "dynamics"],
        "test": ["instrument", "actuator", "dynamics"],
    }


def test_the_facts_give_each_delay_in_whole_steps():
    # cement_kiln's lab delay: 600, 1200, 1800 s on 30 s steps: 20, 40, 60.
    # The crane's sway loop: 0.2 s / 3 per level on 50 ms steps: 1.33, 2.67
    # and 4 steps round to 1, 3 and 4.
    assert report.catalogue_facts("cement_kiln")["delays"] == {
        "free_lime_lab_delay": [20, 40, 60]
    }
    assert report.catalogue_facts("overhead_crane")["delays"] == {
        "sway_loop_delay": [1, 3, 4]
    }


def test_a_delay_bound_is_what_the_plant_runs():
    # The bound at level 3 is round(magnitude / dt), the delay a plant with
    # u = 1 would run (perturbations.sensor).
    env, params = tg.make("glass_furnace")
    dt = getattr(env, "control_period", 1) * params.delta_t
    facts = report.catalogue_facts("glass_furnace")["delays"]
    for e in catalogue("glass_furnace"):
        if e.op == "delay":
            assert facts[e.name] == [round(m / dt) for m in e.magnitude[1:]]
