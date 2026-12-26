<h1 align="center">TargetGym</h1>

<h3 align="center">
  26 JAX environments for setpoint tracking,<br/>
  with tuned PID and MPC baselines.
</h3>

<p align="center"><i>Reach the target. Then hold it.</i></p>

<p align="center">
  <a href="https://yannberthelot.github.io/TargetGym/"><img alt="Documentation" src="https://img.shields.io/badge/docs-yannberthelot.github.io%2FTargetGym-blue"></a>
  <a href="https://pypi.org/project/target-gym/"><img alt="PyPI" src="https://img.shields.io/pypi/v/target-gym?color=blue"></a>
  <a href="https://pypi.org/project/target-gym/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/target-gym"></a>
  <a href="https://github.com/YannBerthelot/TargetGym/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/YannBerthelot/TargetGym/python-app.yml?branch=main&label=tests"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/pypi/l/target-gym"></a>
  <img alt="JAX" src="https://img.shields.io/badge/JAX-jit%20%7C%20vmap%20%7C%20scan-orange">
  <a href="https://colab.research.google.com/github/YannBerthelot/TargetGym/blob/main/notebooks/quickstart.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

<p align="center">
  <img src="videos/mosaic_flagship.webp" width="100%"/><br/>
  <sub>One example task from each family, under PID control.</sub>
</p>

TargetGym provides reinforcement learning environments for **target MDPs**:
tasks where the objective is to reach a setpoint and hold it against
disturbances, rather than to reach a goal state once. The environments model
real plants, including an A320-like aircraft, a glass furnace, a nuclear
reactor, a cement kiln, a grid battery and a wind turbine.

**0.9.0 is a beta.** Each task of the scored suite is scored against a
reference controller frozen in the package. To compare an agent with it, start
with [Comparing an agent with the reference](docs/comparing.md), and read
[Known limits](docs/known-limits.md) before quoting a number.

- **Eleven scored tasks.** `reactor`, `hvac`, `cstr`, `wind_turbine`,
  `distillation`, `glass_furnace`, `overhead_crane`, `plane3d_racetrack`,
  `plane`, `cement_kiln` and `unstable_cstr` are scored. Each ships a frozen
  reference controller to beat, the room an MPC reading only the observation
  found over it, a [certified evaluator](docs/certified-evaluation.md) that
  gives a policy's expected cost with its standard error, and a [transfer
  record](docs/transfer-track.md) of the reference on hidden plants. The other
  fifteen run the same way with no published result: each is under review,
  kept as Extra with its reason, or a test fixture, and its page says which.
  See [Environments](#environments).
- **Baselines included.** Every environment ships a tuned PID, and all but six
  an MPC with full state access, a line for context rather than a bound. Each
  scored task's card also records doing nothing, an MPC that reads only the
  observation, and PPO and SAC.
- **Validated physics.** Each environment carries a `PHYSICS.md` with a sourced
  parameter table, published validation targets asserted by tests, and its
  documented approximations.
- **JAX throughout.** `jit`, `vmap` and `scan` compatible, end-to-end GPU,
  7 thousand to 1.5 million steps/s on two CPU cores depending on the plant
  ([Throughput](docs/performance.md)).
- **gymnax API**, with a Gymnasium wrapper for non-JAX libraries and a JaxMARL
  interface for the multi-agent formation task.

PPO and SAC, 30 runs each, are recorded on all eleven scored tasks. They lose
to the reference on every task but `cement_kiln`, where PPO saves 10.1 %
[4.8 %, 16.0 %] with no trip. [RL protocol](docs/rl-protocol.md) says how to
measure a learned policy.

---

## Installation

```bash
pip install target-gym
```

TargetGym is in active development: PyPI releases are the stable line, and
`main` can change quickly between them. The
[documentation](https://yannberthelot.github.io/TargetGym/) opens on the
latest release, and its version menu also has `dev`, which follows `main`. To
install `main`:

```bash
pip install "git+https://github.com/YannBerthelot/TargetGym"
```

Videos and the aircraft dashboards need `pip install 'target-gym[render]'`.
matplotlib, seaborn and pandas come with every install, as dependencies of
gymnax, which the environments are built on.

## Quickstart

Also available as a [Colab notebook](https://colab.research.google.com/github/YannBerthelot/TargetGym/blob/main/notebooks/quickstart.ipynb).

```python
import jax
import target_gym as tg

env, params = tg.make("hvac")           # the scored configuration
expert = tg.make_expert("hvac")         # the shipped expert

key, reset_key = jax.random.split(jax.random.PRNGKey(0))
obs, state = env.reset(reset_key, params)
memory = expert.reset()                 # carried like the env's state

total = 0.0
for _ in range(params.max_steps_in_episode):
    key, step_key = jax.random.split(key)   # a fresh key every step
    action, memory = expert.step(memory, obs)
    obs, state, reward, terminated, truncated, _ = env.step(step_key, state, action, params)
    total += float(reward)
    if terminated or truncated:
        break

print("Expert return:", total)
```

`tg.make(name)` returns the environment and the configuration the published
baselines are scored on, as `gymnax.make` does, and `reset` and `step` follow
the [gymnax](https://github.com/RobertTLange/gymnax) API. Keyword arguments
change single fields, as in `tg.make("hvac", max_steps_in_episode=500)`, and
`tg.make("hvac", scenario="cold_snap")` gives one of the task's scenarios.
`tg.list_envs()` gives the 26 names, and `tg.FLAGSHIP` the scored ones.

The expert's memory is its PID's integral and last error. You carry it as
you carry `state`, so the same `expert.step` also runs under `jit`, `vmap`
and `lax.scan`. [Using the PIDs](docs/using-the-pids.md) shows batches,
evaluation and training on the experts.

<details>
<summary>Non-JAX libraries, e.g. stable-baselines3</summary>

End-to-end GPU requires a JAX-based library.

```python
# doc: agent -- needs stable-baselines3: pip install stable-baselines3
import target_gym as tg
from stable_baselines3 import SAC

env = tg.make_gymnasium("plane")
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10_000, log_interval=4)

obs, info = env.reset()
while True:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

</details>

### Comparing an agent with the reference

`tg.score` runs your policy and the task's reference on the same seeds of
every scenario, and gives the saving over the reference, with its interval and
one row per scenario:

```python
# doc: records -- builds a frozen reference
import jax.numpy as jnp
import target_gym as tg


def policy(obs):  # your policy(obs) -> action; here both moves at mid-range
    return jnp.zeros(2)


m = tg.score("cstr", policy, seeds=(200,))  # all 10 seeds for a result
print(f"saving {m['saving']:+.1%} over the reference, interval {m['saving_ci']}")
```

`tg.make_reference(name)` is that reference, stepped as the expert is. On
`reactor`, `overhead_crane`, `plane3d_racetrack`, `plane` and `cement_kiln` it
is the shipped expert, `tg.make_expert(name)`. On `wind_turbine` the kept rung
of the task's reference ladder is the published NREL baseline controller,
which is also the shipped expert. On `hvac`, `cstr`, `distillation`,
`glass_furnace` and `unstable_cstr` the reference is a recipe rung of the
task's reference ladder, frozen as data, which differs from the shipped
expert; each card says which rung. A result is a saving over the reference,
not over the expert. Outside the scored suite, `tg.score_policy` runs a task
against its expert.
[Comparing an agent with the reference](docs/comparing.md) says how to train
on the scenarios, where to choose checkpoints and how to read the result.

The expert and the reference read `obs` only, as a plant controller does. The
oracle (`tg.make_oracle`) reads the full state, including quantities the
observation withholds, so it shows what a model-based controller could do
rather than competing with a policy. Its numbers on the scored tasks were
recorded on earlier versions of those tasks, so this release does not show
them.

Vectorised rollouts, the registry, the patrol interface and the wind model
are covered in [docs/getting-started.md](docs/getting-started.md).

---

## Environments

26 tasks are registered, and every one of them runs through `tg.make`. Those
in the scored suite have published results. Each of the others is under
review, kept as Extra or a test fixture, and its page says which.

### The scored suite

A scored task is frozen as `TargetGym/<task>-v1`: its plant, its score and its
reference controller are fixed in the package, and a change to any of them
becomes `<task>-v2` beside it. Its card says what the job is, what each
trade-off costs and how each baseline did. Results are published for these
only.

| Task | Plant | Gymnasium ID | Card | Room |
|---|---|---|---|---|
| [`reactor`](docs/environments/reactor.md) | A pressurised water reactor following a day's load plan | `TargetGym/reactor-v1` | [card](docs/cards/reactor.md) | +68.6 % |
| [`hvac`](docs/environments/hvac.md) | An office heated through a concrete slab | `TargetGym/hvac-v1` | [card](docs/cards/hvac.md) | +20.5 % |
| [`cstr`](docs/environments/cstr.md) | A jacketed exothermic reactor run for what it makes | `TargetGym/cstr-v1` | [card](docs/cards/cstr.md) | +14.1 % |
| [`wind_turbine`](docs/environments/wind_turbine.md) | A 5 MW turbine above rated wind, sparing its tower and pitch system | `TargetGym/wind_turbine-v1` | [card](docs/cards/wind_turbine.md) | +64.9 % |
| [`distillation`](docs/environments/distillation.md) | A 40-tray binary column held on spec with the least boilup | `TargetGym/distillation-v1` | [card](docs/cards/distillation.md) | +6.6 % |
| [`glass_furnace`](docs/environments/glass_furnace.md) | A 500 t/day float furnace keeping its glass fined on the least gas | `TargetGym/glass_furnace-v1` | [card](docs/cards/glass_furnace.md) | +2.4 % |
| [`overhead_crane`](docs/environments/overhead_crane.md) | A 30-ton bridge crane landing its load steady on the spot | `TargetGym/overhead_crane-v1` | [card](docs/cards/overhead_crane.md) | +17.3 % |
| [`plane3d_racetrack`](docs/environments/plane3d_racetrack.md) | An A320 holding over a fix on the least fuel | `TargetGym/plane3d_racetrack-v1` | [card](docs/cards/plane3d_racetrack.md) | +3.0 % |
| [`plane`](docs/environments/plane.md) | An A320 holding its cruise level and speed for the least fuel and time | `TargetGym/plane-v1` | [card](docs/cards/plane.md) | +0.3 % |
| [`cement_kiln`](docs/environments/cement_kiln.md) | A 3000 t/day rotary kiln held under the day's free-lime limit with the least coal | `TargetGym/cement_kiln-v1` | [card](docs/cards/cement_kiln.md) | +12.3 % |
| [`unstable_cstr`](docs/environments/unstable_cstr.md) | An LDPE autoclave held at its unstable operating point, its polymer kept on grade | `TargetGym/unstable_cstr-v1` | [card](docs/cards/unstable_cstr.md) | +83.0 % |

The room is how much an MPC that reads only the observation saves over the
reference, on the scoring seeds 200 to 209. Five rooms were measured on seeds
200 to 203 of each scenario alone, against the reference on the same windows:
`wind_turbine`'s, since a window takes its MPC 5 to 11 h on one CPU, and
`overhead_crane`'s, `plane3d_racetrack`'s, `plane`'s and `unstable_cstr`'s,
four seeds being the default for a new record since 2026-12-05. Each card gives
the interval and every other baseline. The room is an upper bound on what a
deployed controller would gain, not a ceiling on the score: the MPC plans on
the task's own model, and a policy may beat it. PPO and SAC, 30 runs each of
about 200,000 steps, lose to the reference on every frozen task but
`cement_kiln`, where PPO saves 10.1 % [4.8 %, 16.0 %] with no trip and SAC
loses.

```python
import gymnasium
import target_gym  # registers the frozen tasks

env = gymnasium.make("TargetGym/hvac-v1")  # the scored episode, heaviest scenario
```

### Registered, not scored

These tasks have the same interface and ship the same controllers, but no
result is published for them. Some are under review and can join the scored
suite in a later release. Others are kept as Extra, never scored, with the
reason on their page, and `first_order` is a test fixture. The environment
reference gives each one's status.

| Family | Tasks |
|---|---|
| **Aircraft** | `plane_energy`, `plane_sine`, `plane3d_heading`, `plane3d_circle`, `plane3d_figure8`, `patrol`, `patrol_range_bearing`, `wake_surf`, `formation` |
| **Process Control** | `first_order`, `four_tank`, `ph_neutralization` |
| **Industrial / Energy** | `boiler_drum`, `compressor_surge` |
| **Renewable Energy** | `battery` |

**[Full environment reference →](docs/environments.md)** with each task's
status, observation and action shapes, tracked variables and physics contract.

The CSTR, first-order and four-tank models are adapted from
[PC-gym](https://github.com/MaximilianB2/pc-gym) and checked against its source
term by term, as each `PHYSICS.md` provenance line records.

In the two patrol environments a follower holds a slot on a scripted lead, so
the reference is another aircraft. In `formation` the lead is a learner too: a
lead and two wingmen share one team cost, with a JaxMARL-style interface that
gives each aircraft its own observation and action. See
[Multi-agent formation](docs/multi-agent.md).

To pick a task by what you want your method to face (an unstable plant,
coupled inputs, a transport delay, hidden state, a moving or hidden reference,
several agents), see
**[Choosing an environment](docs/complexity.md)**.

Each environment renders a control-room dashboard: plant schematic, gauges with
limit and setpoint markers, strip charts, and explicit marking of quantities the
controller cannot measure. The one exception for now is `overhead_crane`,
whose clip comes with the task's next version. See the
**[rendering guide](docs/rendering.md)**.

---

## Why setpoint tracking

Holding a setpoint indefinitely exposes failure modes that episodic goal-reaching
does not:

| Property | In the suite | Why it is hard to learn |
|---|---|---|
| **Irrecoverable states** | A drum that carries water into the turbine, a reactor past runaway, a kiln gone cold | Reaching one trips the plant, and that one step is charged the restart's whole downtime |
| **Deep partial observability** | The furnace hides 6 of 9 states, the reactor 7 of 11, the kiln 64 behind 8 measurements | The policy has to infer what it cannot measure |
| **Wrong-way-first response** | Opening the steam valve makes drum level *rise* before it falls, as steam bubbles expand | A controller following the immediate trend pushes the loop the wrong way |
| **Transport delay** | Half the kiln's response to a fuel change arrives a 25-minute residence time later | Credit assignment spans hundreds of steps |
| **Multi-timescale dynamics** | Millisecond neutronics against hour-long xenon; sub-second flame gas against 30-hour glass residence | One control interval cannot serve both ends |

Also modelled: actuator lag, competing objectives, and scheduled setpoints that
reward anticipation (the building's night setback and the furnace's crown
schedule). Aircraft fly in steady wind and altitude shear, unobservable by
default. The scored aircraft meet turbulence as a Dryden gust inside a
turbulence zone, with calm air outside it, and `plane` also meets mountain
waves; the aircraft tasks outside the suite that were not amended keep an
Ornstein-Uhlenbeck gust.

---

## Baselines

Each scored task's card gives every baseline's numbers: doing nothing, the
reference, the MPC on the observation, and PPO and SAC, each with its interval
and trips (see the [suite table](#the-scored-suite)).

<details>
<summary>The results chart of the earlier protocol, which draws no row in this release</summary>

The chart below compares the shipped controllers on each scored task with its
expert, from the records of the protocol before v1. Those rows were recorded
on earlier versions of the tasks, so this release draws none; they show again
once the chart is rebuilt on the v1 records, here and in the
[interactive version](https://yannberthelot.github.io/TargetGym/latest/baseline-results/#at-a-glance).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://yannberthelot.github.io/TargetGym/latest/images/results-vs-expert-dark.svg">
  <img alt="Each scored task's shipped controllers against its expert, on a log scale; no rows until re-recorded" src="https://yannberthelot.github.io/TargetGym/latest/images/results-vs-expert.svg" width="680">
</picture>

</details>

Every environment ships a tuned PID, and all but six (`cstr`, `wake_surf`,
`plane`, `plane_energy`, `plane3d_heading` and `plane3d_racetrack`) an MPC. On `patrol_range_bearing`, which
withholds the slot error a planner would read, the MPC slot holds `patrol`'s
oracle, which reads the true state, and its page says so.

Controller structure is chosen per plant:

- **Boiler drum**: three-element control, so feedwater tracks measured steam
  flow and shrink-and-swell cannot mislead the level loop.
- **Cement kiln**: cascade, because integral action on a 25-minute-old
  measurement oscillates at the delay period.
- **Four-tank**: crossed loops, since the negative RGA element makes the
  diagonal pairing unstable.
- **Unstable CSTR**: cascade, an outer PI on concentration setting the
  temperature an inner PD holds, since no P or PI loop on concentration alone
  can stabilise the reactor's middle steady state.
- **Compressor surge**: a pressure PI on the drive's speed and an anti-surge PI
  on the recycle valve, with a full-opening override near the surge line. This
  is the pairing industrial anti-surge systems use, and the recycle valve gets
  a loop of its own because the margin it protects is not a tracked output.

The MPC slot holds the best controller each task allows. On thirteen tasks it
is a shared interior-point planner (`target_gym.oracles`), which plans the
episode's reward on the plant with its noise zeroed: `plane_sine`,
`first_order`, `four_tank`, `ph_neutralization`, `distillation`, `reactor`,
`hvac`, `cement_kiln`, `boiler_drum`, `wind_turbine`, `unstable_cstr`,
`compressor_surge` and `overhead_crane`. The glass furnace plans with SciPy's
SLSQP through the plant's own step, and the battery searches its settlement
baselines without derivatives. The two 3D path tasks outside the suite plan
by gradient through the JAX dynamics, and the patrol tasks and the formation
fly the lead's own autopilot on the follower's state with a short residual
planner on top. Solver convergence is recorded alongside every result.

Each baseline must beat the best constant action on its environment, a
deliberately low bar that a mis-wired controller fails. Weak baselines are
documented as such on their environment page.

> **A PID losing on a task says something about that task, not about PID
> control.** These environments are selected for problems where anticipation
> pays. Where reacting to the reference and the disturbances is sufficient, a
> PID is optimal or close enough that the difference does not appear in a
> return. Two environments were corrected after measurement showed exactly
> this: a battery whose dispatch signal was mostly noise, and a patrol follower
> tracking a lead at one fixed turn rate, which a single feedforward term
> cancels.

**[How the baselines work](docs/baselines.md)** says how each controller is
built and what to know before quoting an MPC number; each scored task's card
gives its numbers.

---

## Physics validation

Each environment carries a `PHYSICS.md` stating what it models and where that
holds, a parameter table citing or deriving every constant (flagged
`TUNED - not sourced` when neither applies), the published numbers it must
reproduce, and its known deviations.

Tests assert consequences rather than formulas: ISA table values, L/D ratios,
thermal time constants, energy balances, equilibria. A test that recomputes the
implementation's own expression would pass on a wrong one.

All 26 environments are covered by nineteen contracts, since aircraft variants
share a plant. A shared conformance suite additionally checks determinism, PRNG
handling, `jit`/`vmap`/`scan` compatibility and numerical health over full
episodes.

**[docs/PHYSICS_METHODOLOGY.md](docs/PHYSICS_METHODOLOGY.md)** documents the
method and lists what each model is validated against.

---

## Documentation

| | |
|---|---|
| **[Comparing an agent with the reference](docs/comparing.md)** | `tg.score`: the saving over each scored task's reference, and how to read it |
| **[Known limits](docs/known-limits.md)** | What a scored number can and cannot tell you |
| **[Getting started](docs/getting-started.md)** | Episodes, vectorised rollouts, the registry, Gymnasium |
| **[Using the PIDs](docs/using-the-pids.md)** | Running the baseline, scoring against it, using it in training |
| **[Environment reference](docs/environments.md)** | All 26: shapes, tracked variables, baselines, contracts |
| **[Choosing an environment](docs/complexity.md)** | Which task to start with for what you want to test |
| **[Public API](docs/api.md)** | Stable and provisional surface |
| **[Certified values](docs/certified-evaluation.md)** | A policy's expected cost on a scored task, with its standard error |
| **[Value oracles: cost and precision](docs/value-oracle-costs.md)** | How long a certified value takes, whether its error bar holds, and recipes for critics, advantages and paired comparisons |
| **[Transfer track](docs/transfer-track.md)** | Scoring a policy on hidden plants that differ from the design model |
| **[RL protocol](docs/rl-protocol.md)** | Measuring a learned policy |
| **[Target MDPs](docs/target-mdp.md)** | The formal setting |
| **[How the baselines work](docs/baselines.md)** | PID and MPC controllers, tuning, solver reporting |
| **[Reward shaping](docs/reward-shaping.md)** | The reward and why it has that shape |
| **[Rendering](docs/rendering.md)** | Dashboards, toolkits, regenerating media |
| **[Throughput](docs/performance.md)** | Steps per second per environment |
| **[Physics methodology](docs/PHYSICS_METHODOLOGY.md)** | Sourcing, validation, bounds |
| **[Model review checklist](docs/model-review-checklist.md)** | Thirteen checks for any plant model |
| **[Testing](docs/testing.md)** | Suite organisation |

Rendered with search and navigation at
**[yannberthelot.github.io/TargetGym](https://yannberthelot.github.io/TargetGym/)**.
The links above point at the Markdown in this repository, which reads on
GitHub and is rewritten for the site at build time.

---

## Related projects

- **[gymnax](https://github.com/RobertTLange/gymnax)**: the JAX environment API
  TargetGym implements.
- **[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)**: supported
  through a wrapper for non-JAX libraries.
- **[PC-gym](https://github.com/MaximilianB2/pc-gym)**: process-control
  environments; source of the CSTR, first-order and four-tank models.
- **[safe-control-gym](https://github.com/utiasDSL/safe-control-gym)**: closest
  in intent, comparing classical control, MPC and RL on shared tasks. It covers
  more controllers, TargetGym covers more plants.
- **[JaxMARL](https://github.com/FLAIROX/JaxMARL)**: the multi-agent API the
  formation task follows.

---

## Roadmap

0.9.0 scores eleven tasks. Later releases add tasks to the scored suite as
they pass the same bar, and learned-policy results beyond the PPO and SAC
lines. Known gaps are recorded rather than omitted.

**[Full roadmap →](docs/roadmap.md)**

## Contributing

Bug reports, new environments, improved baselines and physics corrections are
welcome.

```bash
git clone https://github.com/YannBerthelot/TargetGym.git
cd TargetGym
uv sync --group dev
make ci                # ruff, ruff format --check, docs, fast tests
```

Further targets: `make test`, `make test-all`, `make figures`, `make videos`,
`make tuning`.

Adding an environment means registering an `EnvSpec`, which inherits every
shared check, and writing a `PHYSICS.md` sourcing its numbers.
**[CONTRIBUTING.md](CONTRIBUTING.md)** has the details.

---

## Citation

To cite a result on a scored task, name the task's frozen ID and the package
version, as in `TargetGym/hvac-v1` with target-gym 0.9.0. A task outside the
scored suite has no frozen ID: cite its development stamp, written
`<task>-dev<N>`, with the package version. [Public API](docs/api.md#citing-a-result)
gives the rule. To cite the package:

```bibtex
@misc{targetgym,
  title        = {TargetGym: Reinforcement Learning Environments for Target MDPs},
  author       = {Yann Berthelot},
  year         = {2026},
  version      = {0.9.0},
  url          = {https://github.com/YannBerthelot/TargetGym},
  note         = {Lightweight physics-based RL environments for aircraft, process control, and industrial systems}
}
```

## License

MIT.
