"""Episodes of a host MPC stepped in lockstep with their solves batched
(``target_gym.lockstep``), against the same episodes run one at a time.

Contract, from the brief of 2026-11-29 (batched solves for the v1 records):

- ``Lockstep.run(jobs)`` runs every job to its end and returns the results in
  job order, or raises a job's error. A job's call of a function wrapped by
  ``Lockstep.lane_fn`` returns what the function returns on that job's own
  arguments; the calls of one function on arguments of one shape that wait at
  the same time run as one vmapped call.
- ``Batch(policies).episodes(spec, params, seeds)`` gives each seed the episode
  ``scorecard.host_episode`` gives it with one of the policies alone, within
  ``SOLVER_MATCH`` (below), and a seed's episode does not depend on the seeds
  batched beside it.

The episode tests run first_order's oracle on the shared solver behind the
shared estimator, eight steps, the same pieces every v1 observation-only MPC on
the solver is made of.
"""

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import lockstep, scorecard
from target_gym.estimation import Estimator, ObservationOnly
from target_gym.experts.mpc import plan_params
from target_gym.pc_gym.first_order.oracle import make_first_order_mpc
from target_gym.registry import REGISTRY

#: How close a batched episode's cost and terms must be to the serial one's,
#: relative. Each solve stops at the solver's KKT tolerance, 1e-8 in its scaled
#: units (``oracles.shooting.TOL``). A vmapped kernel may round differently from
#: the unbatched one, and the solve then stops at another point of that ball:
#: the applied moves move by about 1e-8 of their range, and so does a step's
#: cost. Eight steps of first_order (tau 0.5 s, 0.05 s a step) carry at most
#: eight such errors: 1e-7 covers them with no room for a real difference, which
#: is a different move, of order 1e-3 or more.
SOLVER_MATCH = 1e-7
SEEDS = (200, 201, 202)


# -- the scheduler ---------------------------------------------------------------


def _triple(x, k):
    return x * 3 + k  # integers: the batched answer is exact


def test_waiting_calls_run_as_one_batch_and_each_job_gets_its_own_answer():
    lock = lockstep.Lockstep(3)

    def job(i):
        f = lock.lane_fn(i, "triple", _triple)
        # Job i calls i + 1 times: three wait in the first round, two in the
        # second, one in the third.
        return [np.asarray(f(jnp.arange(2) + i, k=i)) for _ in range(i + 1)]

    out = lock.run([functools.partial(job, i) for i in range(3)])
    for i, answers in enumerate(out):
        assert len(answers) == i + 1
        for a in answers:
            np.testing.assert_array_equal(a, (np.arange(2) + i) * 3 + i)
    assert [c["lanes"] for c in lock.calls] == [3, 2, 1]


def test_calls_of_other_functions_or_shapes_are_not_batched_together():
    lock = lockstep.Lockstep(3)
    args = [jnp.arange(2), jnp.arange(3), jnp.arange(2)]
    fns = [_triple, _triple, lambda x, k: x - k]

    def job(i):
        return np.asarray(lock.lane_fn(i, ("fn", i == 2), fns[i])(args[i], k=1))

    out = lock.run([functools.partial(job, i) for i in range(3)])
    np.testing.assert_array_equal(out[0], np.arange(2) * 3 + 1)
    np.testing.assert_array_equal(out[1], np.arange(3) * 3 + 1)
    np.testing.assert_array_equal(out[2], np.arange(2) - 1)
    assert sorted(c["lanes"] for c in lock.calls) == [1, 1, 1]


def test_a_jobs_error_is_raised_by_the_run():
    lock = lockstep.Lockstep(2)

    def bad():
        raise KeyError("lane 1")

    with pytest.raises(KeyError, match="lane 1"):
        lock.run([lambda: 1, bad])


# -- episodes on the shared solver -------------------------------------------------


@pytest.fixture(scope="module")
def first_order():
    spec = REGISTRY["first_order"]
    params = spec.make_test_params(max_steps_in_episode=8)
    plan = plan_params(spec, params)
    env = spec.make_env()

    def build():
        estimator = Estimator(env, params, ("x",), model=plan)
        return ObservationOnly(make_first_order_mpc(env, plan), estimator)

    return spec, params, build


@pytest.fixture(scope="module")
def serial(first_order):
    spec, params, build = first_order
    policy = build()  # one policy, reset before each episode, as tg.score runs it
    return [scorecard.host_episode(spec, params, policy, s) for s in SEEDS]


@pytest.fixture(scope="module")
def batch(first_order):
    spec, params, build = first_order
    return lockstep.Batch([build() for _ in SEEDS])


def _close(a, b):
    assert a["trip"] == b["trip"]
    assert a["cost"] == pytest.approx(b["cost"], rel=SOLVER_MATCH)
    assert a["terms"].keys() == b["terms"].keys()
    for k in a["terms"]:
        assert a["terms"][k] == pytest.approx(b["terms"][k], rel=SOLVER_MATCH), k
    # The actuator's travel sums |moves|: a plan within the tolerance moves it
    # the same, to the same 1e-7.
    assert a["travel"] == pytest.approx(b["travel"], rel=SOLVER_MATCH)


@pytest.mark.medium
def test_each_batched_episode_is_its_serial_episode(first_order, serial, batch):
    spec, params, _ = first_order
    got = batch.episodes(spec, params, SEEDS)
    for a, b in zip(got, serial):
        _close(a, b)
    # Every solve and replay ran batched: one call per round, three lanes each.
    assert batch.lock.calls and all(c["lanes"] == 3 for c in batch.lock.calls)


@pytest.mark.medium
def test_a_seeds_episode_does_not_depend_on_the_seeds_beside_it(first_order, batch):
    spec, params, _ = first_order
    one = batch.episodes(spec, params, (200, 201, 202))[0]
    other = batch.episodes(spec, params, (200, 203, 204))[0]
    assert one == other  # vmap mixes no lanes, and the batch keeps its shape


@pytest.mark.medium
def test_fewer_seeds_than_policies_run_on_the_first_ones(first_order, serial, batch):
    spec, params, _ = first_order
    (got,) = batch.episodes(spec, params, SEEDS[:1])
    _close(got, serial[0])
