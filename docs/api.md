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
| `make_reference(name)` | A scored task's reference, the controller the charter's headline compares with, stepped as the expert is; `ref.params(scenario)` is the configuration its line runs on |
| `FullState(policy)` | A `policy(obs, state)` given the simulator's true state; every other policy is called with the observation alone |
| `make_oracle(name, params=None)` | The full-state MPC, reset and planning on the mean disturbance |
| `make_gymnasium(name, render_mode=None, stream=False, **overrides)` | A Gymnasium environment on the scored configuration; `stream=True` gives the continuing plant |
| `make_stream(name, length=None)` | The task as a [continuing plant](continuing-tasks.md): it never ends, and the reset key fixes its world |
| `list_envs(group=None)` | Registry names, of every task or of one group |
| `score(name, policy, seeds=None, jit=True)` | The charter's comparison on a scored task: the saving over the reference with its interval, one row per scenario, and the record's lines and room |
| `score_policy(name, policy, seeds=10, params=None)` | On a scored task, `score`'s comparison; elsewhere, or with `params`, `policy(obs) -> action` against the expert and the ceiling (`target_gym.scoring`) |

```python
import target_gym as tg

env, params = tg.make("cstr")
assert len(tg.list_envs()) == 25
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
| `target_gym.certified` | New in 0.8.0: `value(task, policy, scenario=None)`, a policy's expected score with its standard error, and `gap(task, policy, plant)`, the sim-to-real gap on a hidden plant ([Certified values](certified-evaluation.md)). Its estimators may still change. |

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

Every environment carries a version, and `spec.versioned_name` gives the name a
published result should cite, such as `plane-v3` or `reactor-v4`. Versioning
starts at the 0.6 release, where everything shipped as `v1`.

Registry keys stay unversioned, since they are an internal handle used for
gains, recorded baselines and file paths. `REGISTRY["plane"]` is how you load
it; `plane-v3` is what you cite.

The version changes when the environment does: its dynamics, its reward, the
parameters it is measured at, or its observation layout. Re-tuning a controller
is not such a change, and does not bump anything.

That promise is enforced rather than asserted. `src/target_gym/data/env_versions/` records
the fingerprint each version was stamped at, and `tests/test_env_versions.py`
fails when the tree no longer matches. So an environment cannot change under a
name that has already been published against without CI saying so.
