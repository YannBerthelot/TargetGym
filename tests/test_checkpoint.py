"""Checkpoint and resume of a host episode (owner, 2026-12-09: "Can we make it
default to have checkpoints to prevent data loss on long runs?").

Contract, from the pilot's brief of 2026-12-09, written before the code:

- the host loop (``runners.one_episode``, the loop ``scorecard.host_episode``
  and so ``scripts/record_v1.py`` run) saves, about every 15 to 30 minutes of
  wall time, everything the rest of its episode depends on: the plant's state,
  the observation, the policy's memory (a filter's belief, a warm start, the
  plan in force, a PID's integrators), every key, the step and what it has
  recorded so far;
- run again on the same checkpoint with a fresh policy built the same way, it
  resumes from the last save, and the episode is the one never interrupted:
  every recorded number and the plant's last state are bit-identical. This holds
  for a host MPC (cstr's observation-only MPC) and for the expert run on the
  host;
- a save is atomic: a save that fails part-way leaves the previous one whole;
- a save of another run (another stamp) is not resumed.

The episodes are cstr's, cut to 10 steps, killed right after a save at step 4.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import checkpoint
from target_gym.api import as_policy
from target_gym.registry import REGISTRY
from target_gym.runners.runners import one_episode

T, K, SEED = 10, 4, 201
NEVER = float("inf")

#: Each policy call of the latest run: kept outside every policy's memory, so a
#: resume does not restore it.
CALLS: list[int] = []


class Killed(Exception):
    """The job killed right after a save."""


class KilledAfterSave(checkpoint.EpisodeCheckpoint):
    def save(self, loop):
        super().save(loop)
        raise Killed


class Counted:
    """``policy`` with its calls counted in ``CALLS``."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        CALLS.append(1)
        return self.policy(obs)


def _params():
    _, params = tg.make("cstr", scenario="normal", sensor_noise_scale=1.0)
    return params.replace(max_steps_in_episode=T)


def _mpc(params):
    from target_gym.experts.mpc import plan_params
    from target_gym.pc_gym.cstr.oracle import observation_only_mpc

    spec = REGISTRY["cstr"]
    plan = plan_params(spec, params)
    return observation_only_mpc(spec.make_env(), params, plan, maxiter=20)


def _expert(params):
    return as_policy(tg.make_expert("cstr"))


def _run(build, params, ckpt=None):
    policy = Counted(build(params))
    policy.reset()
    CALLS.clear()
    return one_episode(REGISTRY["cstr"], params, policy, SEED, checkpoint=ckpt)


def _bits(value):
    leaves, tree = jax.tree.flatten(value)
    return tree, [(np.asarray(x).dtype, np.asarray(x).tobytes()) for x in leaves]


@pytest.mark.medium
@pytest.mark.parametrize("build", [_mpc, _expert], ids=["mpc", "expert"])
def test_an_episode_killed_after_a_save_resumes_as_the_one_never_interrupted(
    build, tmp_path
):
    params = _params()
    whole = _run(build, params)
    path = tmp_path / "episode.ckpt"
    with pytest.raises(Killed):
        _run(build, params, KilledAfterSave(path, every_s=NEVER, every_steps=K))

    resumed = _run(build, params, checkpoint.EpisodeCheckpoint(path, every_s=NEVER))

    assert len(CALLS) == T - K  # it went on from step K, not from the start
    assert _bits(resumed["state"]) == _bits(whole["state"])
    assert set(resumed) == set(whole)
    for name in set(whole) - {"carry", "wall_s"}:  # the policy object, the clock
        assert _bits(resumed[name]) == _bits(whole[name]), name


#: The tasks whose reference controllers are closures (``reference.frozen.bound``,
#: ``experts.ladder.ladder_controller``), held in a flax struct as a static field
#: (s2r-stream's finding, 2026-12-27): their saves must keep the closures' cells as
#: memory, like any other function of ours, and resume bit-identical.
CLOSURE_REFERENCES = (
    "cstr", "hvac", "battery", "boiler_drum", "ph_neutralization", "glass_furnace",
)  # fmt: skip


def _reference_run(task, ckpt=None):
    _, params = tg.make(task)
    params = params.replace(max_steps_in_episode=T)
    policy = Counted(as_policy(tg.make_reference(task)))
    policy.reset()
    CALLS.clear()
    return one_episode(REGISTRY[task], params, policy, SEED, checkpoint=ckpt)


@pytest.mark.medium
@pytest.mark.parametrize("task", CLOSURE_REFERENCES)
def test_a_reference_episode_killed_after_a_save_resumes_as_the_one_never_interrupted(
    task, tmp_path
):
    whole = _reference_run(task)
    path = tmp_path / "episode.ckpt"
    with pytest.raises(Killed):
        _reference_run(task, KilledAfterSave(path, every_s=NEVER, every_steps=K))

    resumed = _reference_run(task, checkpoint.EpisodeCheckpoint(path, every_s=NEVER))

    assert len(CALLS) == T - K
    assert set(resumed) == set(whole)
    for name in set(whole) - {"carry", "wall_s"}:
        assert _bits(resumed[name]) == _bits(whole[name]), name


def test_a_save_that_does_not_pickle_names_what_does_not(tmp_path):
    def local():
        return 0

    path = tmp_path / "episode.ckpt"
    with pytest.raises(checkpoint.CannotSave, match=r"loop\['rec'\]\[1\]"):
        checkpoint.EpisodeCheckpoint(path).save({"t": 1, "rec": [np.zeros(2), local]})
    assert not path.exists()


def test_a_save_that_fails_part_way_leaves_the_last_one_whole(tmp_path):
    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("killed mid-save")

    path = tmp_path / "episode.ckpt"
    checkpoint.EpisodeCheckpoint(path).save({"t": 3, "x": np.arange(4.0)})
    with pytest.raises(RuntimeError, match="mid-save"):
        checkpoint.EpisodeCheckpoint(path).save(
            {"t": 5, "x": np.arange(1e6), "y": Unpicklable()}
        )

    loaded = checkpoint.EpisodeCheckpoint(path).load()
    assert loaded["t"] == 3
    np.testing.assert_array_equal(loaded["x"], np.arange(4.0))
    assert list(tmp_path.iterdir()) == [path]  # no partial file left beside it


def test_a_save_of_another_run_is_not_resumed(tmp_path):
    path = tmp_path / "episode.ckpt"
    checkpoint.EpisodeCheckpoint(path, stamp={"code": "a"}).save({"t": 3})
    assert checkpoint.EpisodeCheckpoint(path, stamp={"code": "b"}).load() is None
    assert checkpoint.EpisodeCheckpoint(path, stamp={"code": "a"}).load()["t"] == 3


def test_no_checkpoint_is_no_resume(tmp_path):
    assert checkpoint.EpisodeCheckpoint(tmp_path / "none.ckpt").load() is None


def test_it_saves_on_its_wall_clock_cadence(tmp_path):
    now = [0.0]
    ckpt = checkpoint.EpisodeCheckpoint(
        tmp_path / "episode.ckpt", every_s=1200.0, clock=lambda: now[0]
    )
    now[0] = 1199.0
    assert not ckpt.due(1)
    now[0] = 1200.0
    assert ckpt.due(2)
    ckpt.save({"t": 2})
    now[0] = 1300.0
    assert not ckpt.due(3)  # the clock restarts at each save


def test_the_default_cadence_is_15_to_30_minutes():
    assert 15 * 60 <= checkpoint.EVERY_S <= 30 * 60
