# Known limits

0.9.0 is a beta. This page says what a 0.9.0 number can tell you and what it
cannot, so that you can quote one fairly. Each scored task's own gaps are on
its card, under "What it does not model".

## What a scored number is

- **A saving over a frozen reference, on this simulator.** `tg.score` compares
  a policy with the task's reference controller on the scoring seeds, 200 to
  209, in every scenario at its share of operating time. It says how a policy
  compares with that reference on the model, not what it would save on a real
  plant.
- **Ten seeds.** The interval is over seeds, and over training runs for an
  agent. A scenario with a small share, such as hvac's cold snap, moves the
  headline little and has a wide interval of its own. A seed within the task's
  noise floor is a tie.
- **A certified value's standard error covers the episodes run.** A trip rarer
  than one in as many episodes as were asked for can carry a cost that the
  standard error does not show: `Value.trip_rate` gives the share of the
  episodes run that tripped. On `wind_turbine` the default method reads the
  scoring seeds, 200 to 209, exactly, so the value's standard error is 0 and says
  nothing about other seeds; `method="mc"` gives an estimate of the expected
  cost with a standard error.
- **A state's value fixes the state's future instrument noise.**
  `certified.values_at` runs every episode from a state with the same future
  measurement noise, keyed by the state's `sensor_key`; `resample_noise=True`
  averages over that noise instead. Where the reference reads noisy sensors the
  two values can differ well beyond the two values' standard errors, so a critic compared
  with the default values meets one draw of the noise
  ([The value of a state](certified-evaluation.md#the-value-of-a-state)).
- **Five rooms on four seeds.** The MPC lines of `wind_turbine`,
  `overhead_crane`, `plane3d_racetrack`, `plane` and `unstable_cstr` ran on
  seeds 200 to 203 of each scenario alone, against the reference on the same
  windows, so their rooms and intervals rest on four seeds. Each card marks
  that line's cost with its seeds and gives the reference's cost there.
- **The room is an upper bound for a deployed controller, not a ceiling for
  the score.** Each card's room is the saving of an MPC that reads only the
  observation. It plans on the task's own model, which no plant's controller
  has exactly, so a real controller would gain less. A policy may still beat
  it.
- **Prices.** Each card lists the price of every trade-off the score makes and
  its source. A price or a band with no published source says so on the card.
- **Learned policies.** The PPO and SAC lines on the cards are a preliminary
  slice, not a protocol result: 30 runs each of about 200,000 steps with one
  set of hyperparameters. PPO and SAC trained on the measured reward but on
  `tg.make`'s single default configuration rather than the score's scenario
  mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0
  to 29. PPO normalised observations and rewards; SAC normalised neither, as
  Ajax 0.5.0 does by default. Each card says so beside the lines.
  One beats its reference: on `cement_kiln`, PPO saves 10.1 % [4.8 %, 16.0 %]
  with no trip. Every other learned line on the eleven scored tasks costs more
  than the reference, often far more: on `plane`, PPO crashes in 415 of the line's
  2,700 episodes, and on `unstable_cstr` 22 of PPO's 30 runs settle on one
  policy that costs about 124 times the reference. These lines say what one
  cheap budget reached, not what reinforcement learning can reach on the
  tasks.

## Shared findings, fixed in the first v2 batch

These are in code that every frozen task's fingerprint covers (`base.py`,
`estimation.py`). A fix would change every frozen task at once, so they are
reported here and fixed together in the first batch of `<task>-v2` versions.

- **A policy that keeps tripping is overcharged.** `base.failure_kernel`
  charges each trip its restart's whole downtime as a lump and restarts the
  plant on the same window clock. A policy that trips again and again is
  charged more downtime than its window holds: on the reactor, a PPO run trips
  hundreds of times in a 7-day window (a card's Trips column counts the
  episodes with a trip, not the trips). Rankings and rooms are unchanged, since
  such a policy loses to the reference by far either way.
- **The shared estimator reads one step late.** The MPC on the observation
  estimates the hidden state with `target_gym.estimation`, whose update steps
  on the previous reading. This handicaps that MPC, so a card's room may be
  understated.
- **The estimator refuses a negative index.** Its field names accept
  `field[3]` but not `field[-1]`. A task that reads an instrument from the end
  of an array re-indexes it from the front, as distillation's oracle does.
- **Small end effects.** A policy that knows the step count can gain a little
  at the end of a scored window. On `cstr`, pushing the feed to its top for the
  last 15 min gains about 0.9 % of the cost, since the reactor overheats only
  after the window; the observation has no clock. On `wind_turbine`, torque at
  its top for the window's last 5 s gains 0.36 points of the reference's cost,
  all of it in the near-rated scenario. On `distillation`, a plan that knows the state
  draws about 1.4 kmol of purity down in the last 50 min, about 0.1 % of the
  score. The cards quantify each task's.

## Hidden plants

- **Test-split transfer figures are exploratory** until a confirmation on a
  fresh test seed confirms them ([Transfer track](transfer-track.md)).
- **`distillation`'s and `glass_furnace`'s hidden plants carry instrument and
  actuator errors only.** No sourced spread of the two plants' dynamics has
  been found yet; the search is open.
- **Transfer records are being taken again on the current plants.** Until a
  task's record is taken again, the task's catalogue page says the record is
  stale and shows the figures of the previous plants.

## What the simulator leaves out

- **Synthetic weather, loads and prices.** Disturbances are drawn from
  stochastic models whose parameters each `PHYSICS.md` sources, not replayed
  from recorded data. The 0.10.0 realism batch brings data-driven disturbances and prices.
- **Each plant's approximations** are listed in its `PHYSICS.md`, and a
  task's `REALITY.md`, where it has one, compares it with real plants. The reactor's
  axial damping, for example, does not change through the fuel cycle, and with
  no control at baseload its axial offset drifts.

## Reproducing a number

The frozen records were run on CPU. Eight of the eleven name the Python and
JAX versions their lines ran on. The records of `hvac`, `cstr` and `reactor`
name only the JAX each learned line trained on, and their cards say so. A run on another machine, another JAX version or a GPU agrees up
to floating-point rounding, which can move a seed's cost slightly; in a study
of the wind turbine's MPC, a GPU episode came within 4 % of the CPU one. One
line moves more: the cost of doing nothing on `wind_turbine` moves by up to
17 % between software stacks, since with the pitch held only the overspeed
supervisor acts on the rotor and that loop carries rounding far. Its card says
how CI checks it.

## Tasks outside the scored suite

The other tasks run through `tg.make` but are not scored. Their recorded rows are
not kept current with the code, `tg.score` refuses them, and their pages say
where each stands: under review, Extra (kept, with its reason) or a test
fixture. `tg.score_policy` still compares a policy with a task's shipped
expert.

Eight checks fail on these tasks. Each is a known failure with an issue, and
the test stays as a strict expected failure, so a fix shows:

- `compressor_surge`: the policies its trip tests expect to trip no longer do
  ([#365](https://github.com/YannBerthelot/TargetGym/issues/365),
  [#366](https://github.com/YannBerthelot/TargetGym/issues/366)), and the
  expert's episode on seed 100 shows no target change
  ([#367](https://github.com/YannBerthelot/TargetGym/issues/367)).
- `battery`: its target cycles last 2 steps, against twice a settle of 6
  ([#368](https://github.com/YannBerthelot/TargetGym/issues/368)).
- `four_tank`: its target cycles last 299 and 1000 steps, against twice a
  settle of 581 ([#369](https://github.com/YannBerthelot/TargetGym/issues/369));
  its expert's scored level is 2.07 times its level on a doubled episode
  ([#370](https://github.com/YannBerthelot/TargetGym/issues/370)); and a table
  null policy beats its expert on all 10 seeds
  ([#371](https://github.com/YannBerthelot/TargetGym/issues/371)).
- `plane3d_heading`: on held-out seed 202 its expert misses its heading by
  0.368 rad on average, against a floor of 0.0087
  ([#372](https://github.com/YannBerthelot/TargetGym/issues/372)).

Two aircraft tasks under review have an MPC line on the observation whose room
is still an open question:

- `plane3d_heading`: the MPC costs 698 % more than the reference
  [-1,519 %, +2,924 %] on seeds 200 to 203 of each scenario, and one episode
  sets that number. On `long_zone` seed 202 the MPC holds the throttle at 0 and
  the pitch at 0.53 from about step 375 of 600, and costs 598 a step against
  about 1.0 for the reference, with no trip. On the other four scenarios the MPC
  costs at most 0.55 % more than the reference, and saves on two of the four.
  Why the MPC breaks on that episode is being diagnosed, so the task's room is
  not measured yet.
- `plane_energy`: the MPC saves 15.9 % [-17.5 %, +45.9 %] over the reference on
  seeds 200 to 203, with no trip. The interval spans zero, so four seeds do not
  yet show whether the task has room.

Both lines are in `src/target_gym/data/unscored_lines/`.

## Stability

A frozen task does not change: a change to the task's plant, score or
reference gives the task a new frozen ID, `<task>-v2`. The release that ships
`<task>-v2` retires `<task>-v1`. The v1 manifest stays in the package as a
superseded record, and from that release on
`gymnasium.make("TargetGym/<task>-v1")` raises `target_gym.v1.TaskRetired`, an error that names `<task>-v2`
and the release line that still runs v1: target-gym 0.9.x for the tasks that
move to v2 in 0.10.0. To reproduce a v1 result, install that release. The
Python API can still change
between minor releases before 1.0. Calls that 0.8.0 replaced, such as the
expert's `.host()` and `score_policy(name, make_policy)`, still work and warn,
and go in a later minor release. 1.0.0 comes after three months with no change
to a scored task.
