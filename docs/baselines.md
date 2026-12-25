# How the baselines work

Every environment ships a PID expert, and 20 of the 26 also ship an MPC, so
that a learned policy has something real to beat. Each scored task's
[card](cards/cstr.md) gives the numbers. This page says what each controller
is, what to know before quoting one, and how the numbers are kept current.

## Read the results as facts about these tasks

The suite collects tasks where **anticipation pays**: lookahead, constraint
handling or a model earn their keep. It is not evidence that PID control is
inferior, and no number in it should be quoted that way.

A PID is optimal, or close enough that the gap cannot be measured, whenever the
reference and the disturbances can be reacted to rather than foreseen. Twice
this project found a task where no controller could beat the PID, and both times
the task was at fault: the battery tracked a dispatch signal that was mostly
noise, and the patrol lead flew one constant turn that feedforward cancels
outright. Both tasks were changed (see their `PHYSICS.md`).

So where a PID sits close to the MPC, the usual reason is that a good reactive
controller can solve that task, which is often the right answer in practice. A
PID is cheap, transparent, certifiable and runs on a microcontroller; none of
that shows up in a return.

## Calling a baseline like an agent

The expert steps like the environment, so it runs in the same loop:

```python
import jax
import target_gym as tg

env, params = tg.make("cstr")
expert = tg.make_expert("cstr")
memory = expert.reset()

key, reset_key = jax.random.split(jax.random.PRNGKey(0))
obs, state = env.reset_env(reset_key, params)
total = 0.0
for _ in range(int(params.max_steps_in_episode)):
    key, step_key = jax.random.split(key)   # a fresh key every step
    action, memory = expert.step(memory, obs)
    obs, state, reward, terminated, _ = env.step_env(step_key, state, action, params)
    total += float(reward)
    if bool(terminated):
        break
```

**The expert reads only `obs`**, as a plant controller does. The MPC,
`tg.make_oracle(name)`, is called as `oracle.step(obs, state)` and **reads the
true simulator state**, so it is the best known plan rather than a peer to a
policy that sees what a plant instruments. Its cost is achieved, not a bound: a
planner backs off its limits and is only as good as its solve.

On a scored task, compare your agent with the task's reference, not with the
expert: `tg.score` runs both on the scoring seeds 200 to 209, as
[Comparing an agent with the reference](comparing.md) explains. The baselines
here were recorded on seeds 0 to 9, a separate comparison of the two shipped
controllers. Each scored task's card gives its baselines on the scoring seeds.
[Using the PIDs](using-the-pids.md) walks through scoring against the expert,
and through using the PID in training.

## The PID

Each PID reads the observation and is tuned once per environment. Most are a
single loop or two; where the plant needs it, the structure does the work that
gains cannot:

- **Three-element control on the boiler drum.** Feedwater follows measured
  steam flow, so shrink-and-swell cannot fool the level loop. The drum level
  *rises* when steam demand increases, and a plain level controller would cut
  feedwater at exactly the wrong moment.
- **A cascade on the cement kiln.** Integral action on a measurement half an
  hour old oscillates at the delay period; an inner loop on a faster
  measurement makes the outer loop tractable.
- **Crossed loops on the four-tank.** Its relative gain array puts λ11 at
  −0.067, so pairing each pump with the tank beneath it is unstable. The
  shipped PID pairs them the other way.
- **A fixed-wing autopilot for the aircraft**, as PX4 and ArduPilot fly it:
  TECS for height and speed over a pitch loop, and on the 3D tasks a bank loop
  under a course hold or L1 path guidance. A single loop from altitude error
  to elevator departs controlled flight on large climbs.

The aircraft experts are tuned by `scripts/tune_aircraft_guidance.py`, on
training seeds and never on the scored ones, and their numbers live beside
them in code. The process plants `first_order`, `cstr`, `ph_neutralization`,
`unstable_cstr`, `four_tank` and `distillation` are tuned by SIMC from step
tests on training seeds, with a held-out check on seeds 200 to 209:

```bash
uv run python scripts/tune_process_experts.py --envs cstr --write --check
```

Every PID's gains live in `src/target_gym/data/pid_gains.json`.
`scripts/tune_pid.py` re-tunes the rows it has a recipe for, `plane` and
`plane3d_heading`, by a search on episode return:

```bash
uv run python scripts/tune_pid.py --envs plane    # or `make tuning-plane`
```

That script skips environments already in the file, so naming one with
`--envs` is how you re-tune it. Before keeping a re-tune:

- **Measure it against the shipped gains.** The search is stochastic and
  sensitive to the operating point, and a fresh "best" can be worse.
- **Check the winner is not on the edge of the grid.** A score that rises all
  the way to the last grid point is a boundary, not an optimum.
- **Check the task is feasible first.** No gain flies a circle that needs more
  bank than the aircraft allows.

## The MPC

The MPC slot holds a controller that plans with the true state, as a line for
context. Its cost is achieved, not a bound: it can lose to the reference. Each
task's controller lives in its package's `oracle.py`:

| Planner | Tasks | How it plans |
|---|---|---|
| The shared interior-point solver (`target_gym.oracles`) | `plane_sine`, `first_order`, `four_tank`, `ph_neutralization`, `distillation`, `reactor`, `hvac`, `cement_kiln`, `boiler_drum`, `wind_turbine`, `unstable_cstr`, `compressor_surge`, `overhead_crane` | A problem definition, not a tuned controller: the episode reward on the noise-free plant, over the horizon the horizon protocol measured, solved once every Cooper sample time by IPOPT's algorithm in JAX with the trips as hard limits. Each solve's certificate is recorded |
| SciPy's SLSQP through the plant's own step | `glass_furnace` | The fuel bill and the rejected plates, with the fining and canal marks as limits on every step |
| A derivative-free search (`BaselineOracle`) | `battery` | A grid, then compass search, over the open settlement periods' baselines, on the regulation signal's mean path |
| `GradientMPC` | `plane3d_circle`, `plane3d_figure8` | Differentiates the JAX dynamics and descends the objective |
| Feedback law plus a residual planner | `patrol`, `patrol_range_bearing`, `formation` | Flies the lead's own autopilot on the follower's state, and a 30-step planner adds a correction; on formation one planner corrects every seat, the lead's too |
| None | `plane`, `plane_energy`, `plane3d_heading`, `plane3d_racetrack`, `cstr`, `wake_surf` | Each task's page says why; a scored task's card records an MPC that reads only the observation |

The MPC has no learned parameters. It solves its problem online at every step
(the oracles on the shared solver once every Cooper sample time, three steps on the four-tank), and carries only a warm start and a few estimator or
fallback states from step to step. **Call `reset()` between episodes**, or that
memory leaks into the next one.

### Four things to know before quoting an MPC number

**It reads the true state.** It knows the reactor's xenon inventory, the
column's interior profile and the turbine's rotor-effective wind, which are
exactly what those environments hide. So part of every MPC lead is
information rather than planning, and the results are not a comparison at equal
information. On `patrol_range_bearing` the slot holds `patrol`'s oracle reading
the true state, so its score there measures what the hidden lead heading is worth
plus what the PID leaves on the table.

**It plans on the mean disturbance.** The planners zero the noise amplitudes the
spec declares in `noise_fields` for their own copy of the params, so they plan
on the mean path: certainty equivalence, not a robust formulation.

**It does not always minimise the reward exactly.** See the next section.

**It is slow**, from about 0.1 s per solve on the battery to a few seconds on
the cement kiln. The planners keep their plans on the host between steps, so
they run one episode at a time. Use the oracle as a reference to measure
against, not inside a training loop; the recorded returns save you running it
at all.

### Why the MPC does not minimise the reward

An MPC objective must share the reward's **minimiser**, not necessarily its
shape, and must give the optimiser a gradient.

- **The gradient planners** descend the plant's own cost in floor units. Where
  the tracking cost is linear in the error, they square it, which keeps the
  minimiser and gives a gradient that vanishes at the optimum. A trip is a
  boolean with no gradient, so they add a smooth barrier on the approach,
  weighted at the failure cost.
- **The shared solver** plans the episode's reward itself on the noise-free
  plant, with the trips as hard limits rather than a penalty. Each solve
  then replays its plan on the plant, and the record keeps the worst gap
  between the planned reward and the paid one (below).

### Solver budget

The shared solver's solves run to IPOPT's tolerance under an iteration cap. A
warm solve that fails or hits the cap is solved again from a cold start, and
every record keeps the counts:

| field | meaning |
| --- | --- |
| `solver_calls` | solves performed across all seeds |
| `solver_retries` | warm solves that failed or hit the cap and were solved again cold, not counted below |
| `solver_failures` | solves that failed |
| `solver_capped` | solves stopped by the iteration cap and applied |
| `solver_mean_iters` | mean iterations per solve |
| `solver_max_error`, `solver_max_violation` | the worst KKT error and limit violation |
| `solver_max_replay_gap` | the worst gap between a plan's reward and the reward the plant paid replaying the plan |

### What the MPC does not guarantee

- **No stability certificate.** No planner has a terminal set or a terminal
  cost. The shared solver plans over the horizon of Cooper's recipe
  (`target_gym.oracles.horizon`, sized from the bump tests in
  `data/oracle_horizons/`) and cuts the plan at the episode's end, so there is
  no nominal stability guarantee in the Mayne sense. The baselines are
  measured, not certified.
- **The circle's horizon is short.** `scripts/audit_mpc_horizons.py` checks
  each horizon against the time a viable controller needs to close the error.
  When the audit last ran, the 30-step horizon covered 0.75 to 0.81 of that
  time on `plane3d_circle` and on the two aircraft tasks that had an MPC then,
  `plane` and `plane3d_heading`. The gradient MPC of `plane3d_circle` still
  plans 30 steps. A longer horizon helps only at several times the size and
  about 9 times the compute, so the short horizon is an open item rather than a
  tuning knob.

## How the numbers are kept current

Rolling out every controller takes about 40 minutes of CPU, and the answer only
moves when the physics, the controllers or their gains move. So the rollouts
are recorded by hand and committed, and CI checks the record instead:

```bash
make baselines              # everything, ~40 min
make baselines-plane        # or one environment
```

Or add the `re-record` label to a pull request: CI records every stale
environment on GitHub's runners and commits the result to the branch. A weekly
run re-records everything, to catch a dependency bump that moves the numbers
without touching the code.

**A stale record cannot pass.** Each record carries a fingerprint of everything
that determines it: the environment's modules, the shared controller and
integration code, its tuned gains, the parameters it was measured at, and the
protocol's burn-in. A test refuses a record whose fingerprint no longer matches
the tree, and names the command that regenerates it. These checks run as CI's
`records` check, apart from the other tests, so a stale record never hides a
real failure. Comments and docstrings
are excluded, so prose edits never stale a record. `src/target_gym/provenance.py`
explains why the fingerprint is taken over source rather than behaviour.

**What CI asserts from the record**, on every push:

- The PID beats the best constant action. A weak bar, but exactly the one a
  mis-indexed setpoint fails.
- The MPC returns no less than the PID's mean return minus 10% of its size.
  That tolerance is a tripwire against an MPC that has stopped controlling, not
  the published comparison. No MPC currently loses to its PID; one that did
  would say so in its task's `baselines_note`.
