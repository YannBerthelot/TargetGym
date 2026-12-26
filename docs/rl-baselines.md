# Learned-policy results

Each scored task's card records PPO and SAC, 30 runs each of 204,800 steps,
trained with [Ajax](https://github.com/YannBerthelot/Ajax) 0.5.0 on the measured
reward. Each card gives the numbers per scenario. What those runs did, plainly:

- they trained on `tg.make(task)`'s single default configuration, while the
  score reads every scenario at its weight, so most scenarios were never
  trained on;
- each training episode was a whole `tg.make` episode, with no scored window
  and no edge charge in the reward;
- PPO normalised observations and rewards; SAC ran Ajax's defaults, without
  either;
- both ran at Ajax's default gamma of 0.99, not the
  [protocol's rule](rl-protocol.md#6-discount-factor-and-the-window-t), on
  agent seeds 0 to 29, with one untuned set of hyperparameters per algorithm.

So they are a first measurement, not the best a learned policy can do, and not
a run of the [measurement protocol](rl-protocol.md)
([Known limits](known-limits.md)).

This page is about training and recording other learned results beside the
shipped baselines.

## Train, then score

`target_gym.wrapper` gives a learner what the score reads: `make_mix` draws
each episode's scenario by the score's weights, `MeasuredReward` hands over
the reward a plant can compute from its sensors, and `ScoredReward` makes the
return the scored objective (unscored steps give nothing; the store lost
across the window is charged at its end). On cstr, the task below, the
measured reward is an exception: it still reads the reactant concentration
and the feed strength, which the plant does not measure
([the protocol](rl-protocol.md#2-what-every-comparison-holds-fixed) lists the
exceptions). `ScaledEnv` brings observations and rewards to unit scale. 800
steps of random search on a linear policy, then `tg.score`, show the path end
to end; it is a smoke test, not a learner:

```python
# doc: records -- builds a frozen reference
import jax
import jax.numpy as jnp

import target_gym as tg
from target_gym.scaled import ScaledEnv, raw_policy
from target_gym.wrapper import MeasuredReward, ScoredReward, make_mix

task = "cstr"
mix, params = make_mix(task)  # a scenario drawn at every reset
env = ScaledEnv(ScoredReward(MeasuredReward(mix), task), task)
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
result = tg.score(task, policy, seeds=(200,))  # all ten seeds for a result
print(f"saving {result['saving']:+.1%} over the reference")
```

A real run trains far longer, picks its checkpoint on
`charter.VALIDATION_SEEDS`, and scores once on the scoring seeds
([the protocol](rl-protocol.md)). The same wrappers work behind the Gymnasium
API: `MeasuredReward(tg.make_gymnasium(task))`, or
`GymnasiumEnv(*make_mix(task))` for the scenario draw.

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
