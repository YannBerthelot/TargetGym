"""The learned baselines' runner (task protocol, item 4).

Contract, from docs/rl-protocol.md section 2 and the brief of 2026-11-28: a
learner trains on the measured reward, the one a plant computes from its
sensors, while the score reads the true one; PPO and SAC train 30 runs at once
at one budget, and each run's policy is scored by ``tg.score`` as one of a list,
whose interval then covers the runs.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import learned


def test_a_learner_trains_on_the_measured_reward():
    env, params = tg.make("ph_neutralization")
    wrapped = learned.MeasuredReward(env)
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = env.initial_action(state, params)
    *_, info = env.step_env(key, state, action, params)
    _, _, reward, _, _ = wrapped.step_env(key, state, action, params)
    assert float(reward) == float(info["measured_reward"])
    assert wrapped.action_space(params).shape == env.action_space(params).shape


# Contract (pilot, 2026-12-07; labd's README, "What a job sees"): a training run
# says the CPUs labd allotted its job, which labd hands the job as
# OMP_NUM_THREADS, beside the CPUs the process may run on. labd's CPUs are a
# budget, not a pin: a job given 8 on bob may run on all 192 (``lab run --cpus
# 8`` saw LAB_CPUS 0-191 and an affinity of 192 on 2026-12-07), so neither of
# those says 8. Outside labd nothing is allotted.
@pytest.mark.parametrize(
    "environ, allotted",
    [
        ({"LAB_JOB": "tg-x", "LAB_CPUS": "0-191", "OMP_NUM_THREADS": "8"}, 8),
        ({"OMP_NUM_THREADS": "8"}, None),
        ({}, None),
    ],
)
def test_a_run_says_the_cpus_labd_allotted_its_job(environ, allotted):
    cpus = learned.cpus(environ)
    assert cpus["allotted"] == allotted
    assert isinstance(cpus["cores"], int) and cpus["cores"] >= 1


@pytest.mark.learning
def test_trained_runs_are_scored_as_a_list(monkeypatch, tmp_path):
    """Two PPO runs of two iterations each, scored against cstr's shipped expert
    frozen on today's plant: one saving per run, and the training's wall-clock."""
    pytest.importorskip("ajax")
    from target_gym import provenance, reference
    from target_gym.registry import REGISTRY

    spec = REGISTRY["cstr"]
    stand_in = {"task": "cstr", "kind": "expert", "rung": "expert"}
    stand_in |= {"params": {}, "format": 1}
    stand_in["stamp"] = provenance.environment_fingerprint(spec)
    stand_in["expert"] = provenance.expert_fingerprint(spec)
    reference.write("cstr", stand_in, tmp_path)
    build, load = reference.build, reference.load
    monkeypatch.setattr(reference, "build", lambda t, root=tmp_path: build(t, root))
    monkeypatch.setattr(reference, "load", lambda t, root=tmp_path: load(t, root))

    policies, run = learned.train("cstr", "PPO", runs=2, steps=2048)
    result = tg.score("cstr", policies, seeds=(200, 201))
    assert len(result["run_savings"]) == 2 and np.isfinite(result["saving"])
    assert run["runs"] == 2 and run["training_seconds"] > 0
    assert run["machine"] | learned.cpus() == run["machine"]


# A training run killed and run again (owner, 2026-12-09: "Can we make it
# default to have checkpoints to prevent data loss on long runs?"). Contract,
# from the pilot's brief: given a checkpoint, a run trains in chunks and saves
# its training state after each; run again on the same checkpoint it resumes
# from the last save, and its policies are those of the same run never
# interrupted, bit for bit. The run says where it resumed from. (A run in chunks
# is not the run in one call bit for bit: with Ajax 0.5.0 the seam moves the
# weights at float32 rounding, 1.5e-8 at most after two PPO iterations on cstr,
# 2026-12-09, while the save and restore themselves are exact.)


class Killed(Exception):
    """The job killed right after a save."""


@pytest.mark.learning
def test_a_training_run_killed_after_a_save_resumes_as_the_run_never_interrupted(
    tmp_path,
):
    pytest.importorskip("ajax")

    saved = []

    class KilledAfterSave(learned.TrainingCheckpoint):
        def save(self, state, steps, seconds):
            super().save(state, steps, seconds)
            saved.append(steps)
            raise Killed

    # Ajax 0.5.0's PPO trains one rollout (16 x 64 steps) more than a call asks
    # for, so a chunk of 1,024 steps trains 2,048 and the run needs 4,096 for its
    # first save to fall inside it (owner, 2026-12-19).

    whole, _ = learned.train(
        "cstr", "PPO", runs=2, steps=4096,
        checkpoint=learned.TrainingCheckpoint(tmp_path / "whole", every_steps=1024),
    )  # fmt: skip
    with pytest.raises(Killed):
        learned.train(
            "cstr", "PPO", runs=2, steps=4096,
            checkpoint=KilledAfterSave(tmp_path / "run", every_steps=1024),
        )  # fmt: skip
    resumed, run = learned.train(
        "cstr", "PPO", runs=2, steps=4096,
        checkpoint=learned.TrainingCheckpoint(tmp_path / "run", every_steps=1024),
    )  # fmt: skip

    assert [run["resumed_from"]] == saved and 0 < saved[0] < 4096
    env, params = tg.make("cstr")
    obs = [env.reset_env(jax.random.PRNGKey(s), params)[0] for s in (200, 201, 202)]
    for a, b in zip(whole, resumed, strict=True):
        for o in obs:
            x = np.asarray(a.step(a.reset(), o)[0])
            y = np.asarray(b.step(b.reset(), o)[0])
            assert x.tobytes() == y.tobytes()
