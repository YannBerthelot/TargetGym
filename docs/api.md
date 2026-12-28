# Public API

What this page promises: names listed as **stable** will not change
incompatibly without a major version bump and a deprecation period. Names
listed as **provisional** are usable, documented and tested, but may still
change shape before they settle.

## Stable

### The front door

Every task by its registry name, from the package root:

| Function | Returns |
|---|---|
| `make(name, scenario=None, **overrides)` | `(env, params)`: the environment and its scored configuration, or one of its scenarios, with `overrides` replacing single fields |
| `list_scenarios(name)` | Each scenario's share of operating time, the weight the score gives it |
| `make_expert(name)` | The shipped expert: `memory = expert.reset()`, then `action, memory = expert.step(memory, obs)`, in a Python loop or under `jit` and `vmap`; `expert.params` holds its gains |
| `make_reference(name)` | A scored task's reference, the controller `score` compares with, stepped as the expert is; `ref.params(scenario)` is the configuration its line runs on |
| `FullState(policy)` | A `policy(obs, state)` given the simulator's true state; every other policy is called with the observation alone |
| `make_oracle(name, params=None)` | The full-state MPC, reset and planning on the mean disturbance |
| `make_gymnasium(name, render_mode=None, stream=False, **overrides)` | A Gymnasium environment on the scored configuration; `stream=True` gives the continuing plant |
| `make_stream(name, length=None)` | The task as a [continuing plant](continuing-tasks.md): it never ends, and the reset key fixes its world |
| `list_envs(group=None)` | Registry names, of every task or of one group |
| `score(name, policy, seeds=None, jit=True)` | The comparison on a scored task: the saving over the reference with its interval, one row per scenario, the record's lines and room, each episode's costs and trips (`episodes`), and how much of the comparison is trips and how much is holding (`trip_split`) |
| `cite(name)` | What a result on the task cites, with the package version beside it: its frozen Gymnasium ID, or its development stamp `<task>-dev<N>` ([Citing a result](#citing-a-result)) |
| `score_policy(name, policy, seeds=10, params=None)` | On a scored task, `score`'s comparison; elsewhere, or with `params`, `policy(obs) -> action` against the expert and the ceiling (`target_gym.scoring`) |

```python
import target_gym as tg

env, params = tg.make("cstr")
assert len(tg.list_envs()) == 26
```

### Environment and parameter classes

Every environment class and its matching `Params` class is in
`target_gym.__all__` and stable, for custom configurations and type checks.

### The environment interface

Every environment implements the [gymnax](https://github.com/RobertTLange/gymnax)
`Environment` interface. These are the members to rely on:

| Member | Meaning |
|---|---|
| `reset_env(key, params) -> (obs, state)` | Fresh episode; the target is sampled here |
| `step_env(key, state, action, params)` | One step, reporting **natural termination only** |
| `step(key, state, action, params)` | gymnax's six-value step, which also applies the time limit |
| `observation_space(params)`, `action_space(params)` | gymnax spaces |
| `get_obs(state, params)` | The observation for a state |
| `default_params` | The scored configuration, the parameters the baselines are recorded on |
| `render(...)`, `save_video(...)` | The control-room dashboard; needs `target-gym[render]` |

Two conventions make generic code possible across environments, and are
themselves stable:

| Attribute | Meaning |
|---|---|
| `obs_value_index` | Observation slot(s) holding the tracked variable, an `int` or a tuple for multi-loop plants |
| `obs_target_index` | Slot(s) holding its setpoint, in the same order |
| `tracked_names` | Human-readable name and unit per tracked slot |

`step_env` reporting natural termination alone is deliberate: the time limit is
gymnax's business, and conflating the two is what makes an agent learn that
running out of clock is a failure state.

### The registry

`target_gym.registry.REGISTRY` maps a name to an `EnvSpec`, the layer the front
door resolves through. The spec's fields
(`make_env`, `params_cls`, `make_pid`, `make_mpc`,
`disturbance_fields`, `baselines_note`, ...) are documented on the class and
are stable.

```python
from target_gym.registry import REGISTRY, GROUPS

for name, spec in REGISTRY.items():
    assert spec.name == name
print(len(REGISTRY), "environments in", len(GROUPS), "groups")
```

## Provisional

| Module | Why it is not yet stable |
|---|---|
| `target_gym.experts.pid`, `.mpc` | The per-environment factories are many and their signatures still vary. Reach them through `make_expert` and `make_oracle`, which are stable. |
| `target_gym.runners` | Figure and video generation. A tool, not a library surface. |
| `target_gym.render_kit` | The dashboard toolkit. Stable enough to build on, but its primitives are still moving. |
| `target_gym.utils` | Small numeric helpers. Video writing lives in `target_gym.video`. |
| `target_gym.benchmark` | One policy interface and a paired runner over every task (`Policy`, `TaskInfo`, `run_policy`, `run_policy_on_benchmark`, `shipped_policy`). `run_policy` is the one rollout loop, and `episode_keys` its key convention: a fresh key every step. New; its `TaskInfo.extras` conventions are still settling with its first downstream user. |
| `target_gym.certified` | New in 0.8.0 ([Certified values](certified-evaluation.md)). `value(task, policy, scenario=None)`, a policy's expected cost per step with its standard error, as a `Value`; `gap(task, policy, scenario, plant=...)`, the sim-to-real gap on a hidden plant; `value_at` and `values_at`, the value of one simulator state or a batch of them; `Evaluator` and `StateEvaluator`, the same quantities compiled once for probes during training, on a `Policy` with weights; `sample`, `joint_draws`, `estimate`, `paired` and `suite`, the steps `value` and `gap` are built from; `combine`, `ratio` and `across`, errors of sums, ratios (a saving) and family means of values, and `across_parts`, a family mean's error split into the spread between plants and the noise they share; `window` and `differential`, to compare a state's value with a critic's; `episode_key`, a key per episode for a policy that draws noise. Its estimators may still change. |
| `target_gym.v1` | The frozen tasks ([Citing a result](#citing-a-result)). `gym_id(task)`, the ID a result cites; `frozen()`, every frozen task's manifest; `manifest(task)`, the task's parts in the current tree; `record(task)`, the task's recorded lines; `make(task, scenario)`, the frozen task as a Gymnasium environment, the same environment `gymnasium.make("TargetGym/<task>-v1")` gives; `superseded()`, the manifests of retired versions; `TaskRetired`, the error `gymnasium.make` raises on a retired ID, naming the version that replaced it ([Known limits](known-limits.md#stability)). |
| `target_gym.wrapper` | Training wrappers ([RL protocol](rl-protocol.md)). `make_training(name)`, the environment a learner trains on: the scenario mix, the measured reward and the scored window, in one call; `GymnasiumEnv(env, params)`, any of them behind the Gymnasium API; `MeasuredReward(env)`, the reward `info["measured_reward"]` gives; `ScoredReward(env, name)`, a reward whose return is the scored objective; `make_mix(name)`, a task whose every episode draws a scenario by the score's weights. Every wrapper keeps the step's true reward as `info["raw_reward"]`. |
| `target_gym.scaled` | Observations mapped to [-1, 1] by each entry's documented range, and rewards divided to order one, for training ([Scaled observations](getting-started.md#scaled-observations-and-rewards)). `ScaledEnv(name)` wraps a task; `raw_policy(name, policy)` turns a policy trained on scaled observations back into one that `score` and `score_policy` take; `scale_obs(name, obs)` and `unscale_obs(name, z)` convert one observation each way. The ranges may still move as the learned lines are recorded again. |
| `target_gym.charter` | Only the module's seed sets are public: `ANCHOR_SEEDS` (200 to 209), the scoring seeds `score` runs on, and `VALIDATION_SEEDS` (300 to 349), where checkpoints and hyperparameters are chosen, never on the scoring seeds. `FLAGSHIP` is also `tg.FLAGSHIP`. The rest of the module is the machinery the records were taken with. |
| `target_gym.transfer` | New in 0.8.0 ([Transfer track](transfer-track.md)). `list_plants(task, split, level)` and `make_plant(task, split, index, level)`, the hidden plants, each named by a `PlantId`; `plant(plant_id)`, one plant as `certified.value` and `certified.gap` take it; `evaluate(task, policy, split, level)`, a policy scored over a split's plants; `catalogue(task)`, the perturbations (`Entry`) a task's plants draw from; `apply` and `register`, to layer a plant onto other params and to install a catalogue; `randomized(task, level=1)`, a plant environment with a `sample(key)` that draws a fresh plant from the dev split's entries inside `jax.jit` and `jax.vmap`, for training on randomised plants while the test plants stay held out. `target_gym.transfer.protocol.saving(policy, reference)` returns a tuple `(saving, low, high)`. The track's records are being rebuilt as transfer v2, so these outputs may change. |

## Deprecated

These keep working with a `DeprecationWarning` and go in a later minor
release.

| Name | Use instead |
|---|---|
| `env.make_pid()`, `env.expert_policy` | `make_expert(name)` |
| `make_expert(name).host()`, `.batched()`, `.act()`, `.init_state` | `expert.reset()` and `expert.step(memory, obs)` |
| `score_policy(name, make_policy)` with a factory | `score_policy(name, policy)` |
| `env.make_mpc(params)` | `make_oracle(name, params)` |
| `GymnasiumPlane`, `gym_wrapper_factory` | `make_gymnasium(name)` |

## Not public

Anything beginning with an underscore, and the environment modules' internal
`env.py` helpers (`compute_next_state`, `compute_reward`, ...). These are
imported directly by the test suite because tests are allowed to know more
than users; that is not a promise about them.

## Versioning

Two things are versioned here, and they move independently.

### The package

Semantic versioning. The version is derived from the git tag by `hatch-vcs`, so
`target_gym.__version__` reflects the release you installed. The classifier in
`pyproject.toml` says what maturity to expect and is kept honest rather than
aspirational.

### The environments

Two names identify a task's version, and they mean different things.

- **The frozen ID.** A scored task is frozen as `TargetGym/<task>-v1`, its
  Gymnasium ID. Its plant, its score and its reference never change. A
  change gives the task a new frozen ID, `TargetGym/<task>-v2`, and the
  release that ships v2 retires v1: making `TargetGym/<task>-v1` then raises
  an error naming v2 and the last release that runs v1
  ([Known limits](known-limits.md#stability)).
- **The development stamp.** Every environment carries a stamp that moves when
  the environment does: its dynamics, its reward, the parameters it is measured
  at, or its observation layout. Re-tuning a controller is not such a change,
  and does not bump anything. Stamps started at the 0.6 release. A frozen ID
  was frozen at one stamp: `TargetGym/plane-v1` is the plane of development
  stamp 8, not the plane of the package's first versions.

`spec.versioned_name` gives the development stamp. In 0.9.0 it prints
`<task>-v<N>`, the form of the frozen IDs, so read its number as a stamp and
never as a frozen ID; printing it as `<task>-dev<N>` is planned.

Registry keys stay unversioned, since they are an internal handle used for
gains, recorded baselines and file paths. `REGISTRY["plane"]` is how you load
it; `TargetGym/plane-v1` with the package version is what you cite.

The stamps are checked rather than trusted. `src/target_gym/data/env_versions/` records
the fingerprint each version was stamped at, and `tests/test_env_versions.py`
fails when the tree no longer matches. So an environment cannot change under a
name that has already been published against without CI saying so.

### Citing a result

One rule, the same in the README and in `CITATION.cff`. `tg.cite(task)`
prints the line for any task:

- **A scored task**: its frozen ID, `TargetGym/<task>-v1`, and the package
  version the result was measured with, as in "`TargetGym/hvac-v1`, target-gym
  0.9.0". The ID fixes the task, and the package version fixes the code that
  ran the policy and the reference.
- **A task outside the scored suite**: the task's development stamp, written
  `<task>-dev<N>`, and the package version, as in "`plane3d_heading-dev10`,
  target-gym 0.9.0". The `dev` form keeps a stamp from being read as a frozen
  ID, since `TargetGym/plane-v1` and `plane-dev1` are different plants. The
  number is the one in `spec.versioned_name`; `spec.versioned_name` writes the
  stamp as `<task>-v<N>`.
- **The package itself**: `CITATION.cff`, the file GitHub's "Cite this
  repository" button reads, or the BibTeX in the README. Both carry the
  package version.

## Docstrings

The code's own docstrings for the front door, the registry's `EnvSpec`,
`target_gym.certified`, `target_gym.transfer`, `target_gym.v1` and
`target_gym.scaled`. The tables above say which of these names are stable.

### The front door

::: target_gym.api
    options:
      show_root_heading: false
      members:
        - make
        - list_scenarios
        - make_expert
        - make_reference
        - FullState
        - make_oracle
        - make_gymnasium
        - make_stream
        - list_envs
        - score
        - cite

::: target_gym.scoring.score_policy

### The registry

::: target_gym.registry.EnvSpec
    options:
      docstring_style: numpy
      members: false

### Certified values

::: target_gym.certified
    options:
      show_root_heading: false
      members:
        - value
        - gap
        - value_at
        - values_at
        - Evaluator
        - StateEvaluator
        - StateValues
        - Policy
        - Value
        - Plant
        - sample
        - joint_draws
        - episode_key
        - estimate
        - paired
        - suite
        - combine
        - ratio
        - across
        - across_parts
        - window
        - differential
        - Episodes

### The transfer track

::: target_gym.transfer
    options:
      show_root_heading: false
      members:
        - list_plants
        - make_plant
        - plant
        - evaluate
        - catalogue
        - Entry
        - PlantId
        - apply
        - register
        - randomized

::: target_gym.transfer.protocol.saving

### Frozen tasks

::: target_gym.v1
    options:
      show_root_heading: false
      members:
        - gym_id
        - frozen
        - manifest
        - record
        - make
        - register
        - superseded
        - TaskRetired

### Training wrappers

::: target_gym.wrapper
    options:
      show_root_heading: false
      members:
        - make_training
        - GymnasiumEnv
        - MeasuredReward
        - ScoredReward
        - make_mix

### Scaled observations

::: target_gym.scaled
    options:
      show_root_heading: false
      members:
        - ScaledEnv
        - raw_policy
        - scale_obs
        - unscale_obs
        - Scale
