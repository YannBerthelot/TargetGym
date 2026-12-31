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


# The recipe a learned line trains with (audit of 2026-12-25, rl-api-1 and
# rl-api-3; owner, 2026-12-25: "Approve all"). Contract, from docs/rl-protocol.md:
# section 6 sets gamma = 1 - 1 / (10 T), T = max(t_s, the longest preview), in
# control steps, from its table, and a result states the gamma it used where
# the table has no T; section 7 normalises observations always and scales
# rewards by a running estimate of the return's spread, the same for every
# agent; section 9 trains on agent seeds 10 to 39. The lab's rules keep a
# replay agent's replay in host memory on bob.


# T per task from section 6's table, measured by rule R1 on 2026-12-25
# (src/target_gym/data/slow_modes.json, t_s rounded to a step) and the longest
# preview: hvac max(65, 96, re-measured 2026-12-27), the reactor max(576, 1250), wind_turbine 22,
# overhead_crane 53, cement_kiln 6.
@pytest.mark.parametrize(
    "task, horizon",
    [
        ("hvac", 96),
        ("reactor", 1250),
        ("wind_turbine", 22),
        ("overhead_crane", 53),
        ("cement_kiln", 6),
    ],
)
def test_gamma_follows_the_protocols_rule_where_t_is_known(task, horizon):
    assert learned.gamma(task) == (pytest.approx(1 - 1 / (10 * horizon)), "rule")


def test_a_preview_bounds_t_from_below_where_the_slow_mode_gives_none():
    # glass_furnace's start cost never forgets; its pull notice previews 240 steps.
    assert learned.gamma("glass_furnace") == (pytest.approx(1 - 1 / 2400), "preview")


@pytest.mark.parametrize(
    "task", ["cstr", "distillation", "plane", "plane3d_racetrack", "unstable_cstr"]
)
def test_without_a_t_gamma_falls_back_and_says_so(task):
    # No t_s (never forgot, or no net bias) and no preview in the observation.
    assert learned.gamma(task) == (0.99, "fallback")


def test_the_slow_modes_cover_every_scored_task():
    import json
    from importlib import resources

    from target_gym import charter

    text = resources.files("target_gym").joinpath("data/slow_modes.json").read_text()
    assert set(json.loads(text)) - {"_meta"} == set(charter.FLAGSHIP)


@pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
def test_both_learners_normalise_at_the_tasks_gamma(algorithm):
    settings = learned.settings("hvac", algorithm)
    assert settings["normalize_observations"] and settings["normalize_rewards"]
    assert settings["gamma"] == learned.gamma("hvac")[0]


def test_sac_keeps_its_replay_in_host_memory():
    assert learned.settings("cstr", "SAC")["replay_on_host"] is True


def test_runs_train_on_the_protocols_agent_seeds():
    assert learned.agent_seeds(30) == list(range(10, 40))
    assert learned.agent_seeds(2) == [10, 11]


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
    assert run["diverged_runs"] == []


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


@pytest.mark.learning
def test_sac_trains_on_the_training_environment_with_the_recipe():
    """Two SAC runs on cstr through the recipe: the run says its seeds, its gamma
    and what it trained on, and each policy scores."""
    pytest.importorskip("ajax")

    policies, run = learned.train("cstr", "SAC", runs=2, steps=512)
    assert run["agent_seeds"] == [10, 11]
    assert run["settings"]["gamma"] == learned.gamma("cstr")[0]
    assert run["gamma_basis"] == "fallback"
    assert run["environment"] == learned.ENVIRONMENT
    result = tg.score("cstr", policies, seeds=(200,))
    assert len(result["run_savings"]) == 2


# Contract (owner via the pilot, 2026-12-28): a training run has diverged when
# any of the run's trained floating-point values is not finite; such a run emits
# NaN actions (cstr-v2's PPO runs 4 and 24). ``diverged_runs(state, runs)``
# names those runs by index, reading each leaf whose leading axis holds the
# runs, and ignores integer leaves and leaves the runs share.


def test_a_run_with_a_non_finite_weight_is_named_as_diverged():
    state = {
        "weights": np.array([[0.1, 0.2], [0.3, 0.4], [np.nan, 0.5]]),
        "scale": np.array([1.0, np.inf, 1.0]),
        "steps": np.array([7, 7, 7]),
        "shared": np.float32(np.nan),
    }
    assert learned.diverged_runs(state, 3) == [1, 2]


def test_finite_runs_are_not_diverged():
    state = {"weights": np.ones((4, 3)), "steps": np.array([1, 2, 3, 4])}
    assert learned.diverged_runs(state, 4) == []
