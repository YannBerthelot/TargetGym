"""glass_furnace's hidden plants read the gas chromatograph with its instrument errors.

Contract (the pilot, 2026-12-13: the catalogue covers the heating value channel
glass_furnace-v7 added; sources read 2026-12-13, written before the entries):

- observation 15, the net heating value the plant's chromatograph reads (50 MJ/kg on
  the design model's gas), takes a bias of either sign graded by the calorific value
  devices' accuracy classes: about 0.35 % (Ofgem's limit for approved devices before
  2017, 0.14 MJ/m3 against its own 0.2 MJ/m3 "approx. 0.5%"), 0.5 % (OIML R 140
  class A, Table 2) and 1.0 % (classes B and C);
- and a delay from the sample line, 10 min at level 3 (Swagelok, "Understanding and
  Measuring Time Delay": 100 ft of tubing at 285 psig), against the one minute the
  industry aims for;
- a level 3 plant's reading departs from the design model's by no more than its
  bias bound.
"""

import jax
import numpy as np
import pytest

from target_gym import transfer
from target_gym.registry import REGISTRY

TASK, GAS = "glass_furnace", 15
DESIGN_MJ_KG = 50.0


def _on_the_gas_reading():
    return {e.op: e for e in transfer.catalogue(TASK) if e.target == GAS}


def test_the_chromatograph_takes_a_graded_bias_and_a_sample_line_delay():
    entries = _on_the_gas_reading()
    assert set(entries) == {"bias", "delay"}
    bias = np.asarray(entries["bias"].magnitude) / DESIGN_MJ_KG
    np.testing.assert_allclose(bias, [0.0, 0.0035, 0.005, 0.010], rtol=1e-6)
    assert entries["bias"].signed in (None, True)  # either sign
    assert entries["delay"].magnitude[3] == pytest.approx(600.0)  # s


def test_a_level_3_plant_reads_the_heating_value_within_its_bias():
    spec = REGISTRY[TASK]
    params = spec.make_test_params(sensor_noise_scale=0.0)
    key = jax.random.PRNGKey(0)
    design, _ = spec.make_env().reset_env(key, params)
    gaps = []
    for index in range(4):
        env, p = transfer.make_plant(TASK, "dev", index, 3)
        obs, _ = env.reset_env(key, p.replace(sensor_noise_scale=0.0))
        gaps.append(float(obs[GAS]) - float(design[GAS]))
    gaps = np.abs(gaps)
    assert np.all(gaps <= 0.010 * DESIGN_MJ_KG + 1e-4)
    assert np.any(gaps > 0.0)  # the plants read off the design model's gas
