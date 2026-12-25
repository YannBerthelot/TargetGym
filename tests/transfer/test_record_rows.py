"""A certified value as a transfer record stores it, and back
(``transfer.report.row`` and ``transfer.report.value``).

Contract (transfer v2, audit items s2r-9 and s2r-22, 2026-12-25):

- a row keeps the value's mean, se, degrees of freedom, trip rate, episodes,
  method and ``sample_se``, and each scenario's row beside it;
- with ``blocks=True`` each scenario's row keeps the blocks behind its error,
  at most ``RECORD_BLOCKS`` of them: RQMC's replicates and a seed set's
  seeds as they are, MC's episodes grouped by stride (batch ``j`` the mean of
  episodes ``i = j mod 16``), the rule ``certified`` aligns MC values by, so
  a value read back pairs batch for batch with a fresh run on the same seed
  (``certified.ratio``);
- read back, a row is the ``certified.Value`` it was, its blocks so grouped.
"""

import numpy as np

from target_gym import certified
from target_gym.transfer import report


def _suite(v):
    return certified.Value(v.mean, v.se, v.episodes, v.method,
                           scenarios={"normal": v}, trip_rate=v.trip_rate)  # fmt: skip


def test_mc_episodes_are_kept_as_sixteen_batches_by_stride():
    costs = np.arange(256.0)
    v = certified.Value(float(costs.mean()), float(costs.std(ddof=1) / 16), 256,
                        "mc", trip_rate=0.25, df=255, blocks=tuple(costs))  # fmt: skip
    back = report.value(report.row(_suite(v), blocks=True)).scenarios["normal"]
    assert (back.mean, back.se, back.df, back.trip_rate) == (v.mean, v.se, 255, 0.25)
    assert (back.episodes, back.method) == (256, "mc")
    # batch j holds episodes j, j + 16, ..., j + 240: mean j + 120
    np.testing.assert_allclose(back.blocks, np.arange(16) + 120.0)


def test_rqmc_replicates_and_a_seed_sets_seeds_are_kept_as_they_are():
    replicates = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    rqmc = certified.Value(4.5, 0.866, 512, "rqmc", df=7, blocks=replicates)
    back = report.value(report.row(_suite(rqmc), blocks=True)).scenarios["normal"]
    assert back.blocks == replicates
    seeds = tuple(float(x) for x in range(10))
    exact = certified.Value(4.5, 0.0, 10, "seed_set", sample_se=0.957, df=9,
                            blocks=seeds)  # fmt: skip
    back = report.value(report.row(_suite(exact), blocks=True)).scenarios["normal"]
    assert (back.se, back.sample_se, back.blocks) == (0.0, 0.957, seeds)


def test_a_row_written_without_blocks_reads_back_with_none():
    v = certified.Value(1.0, 0.1, 8, "rqmc", df=7, blocks=tuple(range(8)))
    assert report.value(report.row(_suite(v))).scenarios["normal"].blocks is None
