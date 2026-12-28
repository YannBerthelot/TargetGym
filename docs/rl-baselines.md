# Learned-policy results

Each scored task's card records PPO and SAC, 30 runs each of 204,800 steps,
trained with [Ajax](https://github.com/YannBerthelot/Ajax) 0.5.0 on the measured
reward. Each card gives the numbers per scenario. What those runs did, plainly:

- the runs trained on `tg.make(task)`'s single default configuration, while
  the score reads every scenario at the scenario's weight, so most scenarios
  were never trained on;
- each training episode was a whole `tg.make` episode, with no scored window
  and no edge charge in the reward;
- PPO normalised observations and rewards; SAC ran Ajax's defaults, without
  either;
- both ran at Ajax's default gamma of 0.99, not the
  [protocol's rule](rl-protocol.md#6-discount-factor-and-the-window-t), on
  agent seeds 0 to 29, with one untuned set of hyperparameters per algorithm.

So those lines are a first measurement, not the best a learned policy can do, and not
a run of the [measurement protocol](rl-protocol.md)
([Known limits](known-limits.md)).

Those lines lose to the reference on every scored task but `cement_kiln`, where
PPO saves 10.1 % [4.8, 16.0] with no trip; SAC loses there too. A retrain of
that PPO line at the record's commit, on 2026-12-26, gave the same saving to the
last digit. The retrained policy changed direction half as often as the
reference and moved the kiln's actuators 3.8 times as far (exploratory: one
retrain, read from `travel_ratio` and `reversal_ratio`).

From the next record on, `target_gym.learned.train` follows the protocol
wherever the protocol fixes a setting, with no flag to remember:

- `train` uses `make_training(task)`: the score's scenario mix, the measured
  reward, and the scored window with the window's edge charge (section 2);
- gamma comes from [section 6's rule](rl-protocol.md#6-discount-factor-and-the-window-t),
  `1 - 1 / (10 T)`, with each `T` measured on 2026-12-25. On a task whose
  slow mode gives no `T`, a preview bounds `T` from below (glass_furnace);
  with neither, the run uses Ajax's 0.99. The record states the gamma and the gamma's basis (`rule`,
  `preview` or `fallback`), and `training["diverged_runs"]` names the
  diverged runs: runs whose trained values went non-finite and so emit NaN
  actions;
- PPO and SAC both normalise observations and scale rewards by a running
  estimate of the return's spread (sections 6 and 7);
- 30 runs train at once on agent seeds 10 to 39 (section 9), with Ajax
  pinned at 0.9.0.

What stays outside the protocol: no hyperparameter search (section 7), one
budget of 204,800 steps with no learning curve (section 8), and no APO
(section 5). A record says which recipe the record's lines used:
`training["environment"]` is present from this recipe on.

This page is about training and recording other learned results beside the
shipped baselines.

## The v2 lines beside the v1 lines (exploratory)

hvac, cstr and unstable_cstr have a second version, TargetGym/hvac-v2,
TargetGym/cstr-v2 and TargetGym/unstable_cstr-v2, whose PPO and SAC lines were
recorded on 2026-12-28 with the recipe above. Each saving below is the saving
over the reference, 1 - J / J_reference, as a percentage:

| task | line | v1 | v2 | v2 on trip-free pairs | v2 diverged runs |
| --- | --- | --- | --- | --- | --- |
| hvac | PPO | -33,914 % | -11,833 % | -11,833 % | not recorded |
| hvac | SAC | -1,090 % | -16,105 % | -16,105 % | not recorded |
| cstr | PPO | -142 % | -19,210 % | -124.9 % | runs 4 and 24 |
| cstr | SAC | -100 % | -9,651 % | -106.2 % | run 5 |
| unstable_cstr | PPO | -26,700 % | -12,262 % | -12,262 % | not recorded |
| unstable_cstr | SAC | -33,000 % | -35,998 % | -11,893 % | not recorded |

Both the plant and the training recipe changed between v1 and v2: the plants
were rebuilt, and the v2 lines train on the score's scenario mix, at the
protocol's gamma, over the scored window, with Ajax 0.9.0. A difference in this
table therefore cannot be put on the plant or on the recipe; each version has
one record. What the records do show:

- cstr's v2 savings come from three training runs that diverged and emitted NaN
  actions on every seed; the plant trips on those actions. On the seed pairs
  where neither side tripped, cstr's v2 savings are close to v1's. The v2
  records predate the `diverged_runs` field; tasks-stream traced those runs from
  the episodes.
- hvac's v2 SAC line costs most on the `shoulder_season` scenario, where the
  line's saving is -82,245 %. Neither trips nor divergence explain that cost:
  the cost is a result about the learner, reported, and not a flaw in the task.

## Train, then score

The whole loop in one page: make the task, wrap the task for training,
train, score with `tg.score`, then estimate the policy's expected cost with
the estimate's standard error.

- `make_training(task)` (from `target_gym.wrapper`) gives what the protocol
  says a learner trains on
  ([section 2](rl-protocol.md#2-what-every-comparison-holds-fixed)): each
  episode draws a scenario by the score's weights, the reward is the
  measured one (`info["raw_reward"]` keeps the true one), and an episode's
  return is the scored objective. Unscored steps give nothing, and the store
  lost across the window is charged at the window's end. On cstr, the task
  below, the measured reward still reads the reactant concentration and the
  feed strength, two quantities the plant does not measure; the protocol
  lists the exceptions.
- `ScaledEnv` brings observations and rewards to unit scale.
- The training here is 800 steps of random search on a linear policy, a
  smoke test of the path, not a learner. `target_gym.learned.train` runs PPO
  or SAC on the same environment.
- `tg.score` compares the policy with the task's reference on the scoring
  seeds, paired per seed.
- `certified.value` estimates the policy's expected cost per step, the
  quantity `tg.score` samples, with the estimate's standard error.

```python
# doc: records -- builds a frozen reference
import jax
import jax.numpy as jnp

import target_gym as tg
from target_gym import certified
from target_gym.scaled import ScaledEnv, raw_policy
from target_gym.wrapper import make_training

task = "cstr"
train_env, params = make_training(task)  # scenario mix, measured reward, window
env = ScaledEnv(train_env, task)  # unit-scale observations and rewards
n_obs = env.observation_space(params).shape[0]
n_act = env.action_space(params).shape[0]


def act(theta, z):  # linear on scaled observations; cstr's moves are in [-1, 1]
    return jnp.tanh(theta[:, :-1] @ z + theta[:, -1])


def episode_return(theta, key, steps=50):
    z, state = env.reset(key, params)

    def body(carry, k):
        z, state, total = carry
        z, state, reward, *_ = env.step(k, state, act(theta, z), params)
        return (z, state, total + reward), None

    keys = jax.random.split(key, steps)
    (_, _, total), _ = jax.lax.scan(body, (z, state, 0.0), keys)
    return total


# Random search: four directions a round, each run up and down for one
# 50-step episode, so 400 steps a round, two rounds, 800 steps in all.
theta, key = jnp.zeros((n_act, n_obs + 1)), jax.random.PRNGKey(0)
for _ in range(2):
    key, k_dir, k_ep = jax.random.split(key, 3)
    delta = 0.1 * jax.random.normal(k_dir, (4, *theta.shape))
    keys = jax.random.split(k_ep, 4)
    up = jax.vmap(episode_return)(theta + delta, keys)
    down = jax.vmap(episode_return)(theta - delta, keys)
    theta = theta + jnp.mean((up - down)[:, None, None] * delta, axis=0)

policy = raw_policy(task, lambda z: act(theta, z))  # on the plant's observations

# The score: the saving over the reference, paired per seed (all ten scoring
# seeds for a result; one here to keep the example short).
result = tg.score(task, policy, seeds=(200,))
print(f"saving {result['saving']:+.1%} over the reference")

# The expected cost per step in normal operation, with the standard error,
# from 64 Monte Carlo episodes.
v = certified.value(task, policy, "normal", method="mc", episodes=64)
print(f"expected cost per step {v.mean:.4g}, standard error {v.se:.2g}")
```

A real run trains far longer, picks its checkpoint on
`charter.VALIDATION_SEEDS`, and scores once on the scoring seeds
([the protocol](rl-protocol.md)). The same environment works behind the
Gymnasium API, for libraries such as stable-baselines3:
`GymnasiumEnv(*make_training(task))`.

## Why the numbers live in a file

Training costs GPU-hours, and the answer only moves when the environment or the
agent moves, so learned results are recorded once and checked, like the
baselines.

Results go in `src/target_gym/data/rl_results.json`, written through
`target_gym.rl_results.record_result`, and the suite checks three things about
each entry: that it is well formed, that it is scored over the environment's own
episode so it sits in the same column as the PID and MPC numbers, and that it
still describes the environment it claims to. The published PPO and SAC lines
are not in that file: they are in each task's v1 record
(`src/target_gym/data/v1_records/`), written by `scripts/record_v1.py`.

Nothing asserts that RL beats a PID. Whether it does is the question this library
exists to ask, and a test that presumed the answer would be worthless.

## What invalidates a result, and what does not

The guard is `environment_fingerprint`, which is deliberately *narrower* than the
one the shipped baselines use. An agent never calls a PID, so re-tuning a
controller must not throw away a training run that cost GPU-hours. A change to
the dynamics, the reward, the parameters, the integrator or the shared reward
helper must.

The agent's own configuration (learning rate, network width, timesteps) is
stored verbatim and is deliberately *not* fingerprinted: two runs of the same
agent at different hyperparameters are different results, not stale ones, and
both are worth keeping. `tag` separates them.

The experimental design (which agents, which hyperparameters, how many seeds,
what the expert-based arm actually is) is fixed in advance in
[the measurement protocol](rl-protocol.md). It is written to be one a reader who
wanted the opposite conclusion would accept.

## Running the training

Training happens outside this package. The dependency runs one way, from the RL
library to here, so installing TargetGym never drags in an RL framework, and
there is no cycle to untangle.

[Ajax](https://github.com/YannBerthelot/Ajax) is the intended runner. It is
JAX-native, already depends on this package, and already handles the two things
that would otherwise bias every number on these tasks: termination against
truncation, and preserving the terminal observation at a time-limit truncation
so the value bootstrap is correct. These episodes truncate at `max_steps`
constantly, so getting that wrong would quietly distort every result.

The published lines train through `target_gym.learned.train(task, "PPO")`
(or `"SAC"`). `train` returns the 30 policies and a record of the run.
`scripts/record_v1.py <task> --lines ppo,sac` scores and records those
policies in the task's v1 record. Training needs the `learning` group
(Python 3.14): `uv sync --group learning`.

On a scored task, record `tg.score`'s result, which compares the policies
with the frozen reference on the scoring seeds:

```python
# doc: skip -- the call shape; it needs trained policies and writes the results file
import target_gym as tg
from target_gym.rl_results import record_result

result = tg.score("plane", policies)  # one policy per training run
record_result(
    env="plane",
    algorithm="SAC",
    library="ajax",
    library_version=ajax.__version__,
    total_timesteps=1_000_000,
    config={"n_envs": 64, "lr": 3e-4, "gamma": 0.99, "agent_seeds": [10, 11]},
    score=result,
)
```

It is stamped with the task's v1 parts (plant, scoring and reference), and
goes stale when any of them moves. The older tracking column takes
`returns`, undiscounted episode returns measured the way the shipped baselines
are, over the environment's own episode: `episode_steps` is
`int(tg.make(task)[1].max_steps_in_episode)`, 1800 on plane. A normalised score
or a training curve is not on the same axis as the numbers it would sit beside,
and the suite rejects an episode longer than the environment's own.

## Reading the result, when there is one

Before trusting a win or a loss, run the checks in
[How to read the result](rl-protocol.md#12-how-to-read-the-result): cross-check
a loss against a standard implementation, and check that a win was not against
a defective baseline or a simulator exploit.
