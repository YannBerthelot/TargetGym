# Changelog

Notable changes to TargetGym. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org/).

Tags before this file were named `vX.Y.Z`, except `0.5.0`; future tags use the
`vX.Y.Z` form.

## [Unreleased]

### cement_kiln joins the scored suite, frozen as `TargetGym/cement_kiln-v1` (2026-12-07)

The kiln's v1 build under the task protocol, on the owner's picks of 2026-12-05
to 2026-12-07.

- `cement_kiln` is a scored task (`tg.FLAGSHIP`). Its reference is its shipped
  expert, frozen in the package. Its tie is its measured noise floor, a
  relative gap of 1.4e-5 (`data/charter/noise_floor/cement_kiln.json`).
- Its v1 record holds five lines on seeds 200 to 209, all on Python 3.14.10 and
  JAX 0.11.2. The observation-only MPC, run on every seed and every step
  (owner, 2026-12-06), saves 12.3 % [6.2 %, 17.5 %] over the reference. PPO
  saves 10.1 % [4.8 %, 16.0 %] with no trip. Doing nothing costs 194 % more,
  and SAC 866 % more, with 59 trips in its 300 episodes.
- The room held at both ends of the off-spec bracket: 12.3 % at the clinker's
  whole value, and 3.4 % [2.8 %, 3.9 %] at the strength-loss low end.

Upgrade notes: `gymnasium.make("TargetGym/cement_kiln-v1")` gives the episode
its score runs. A change to the task now becomes `cement_kiln-v2` beside it.
Code that loops over `tg.FLAGSHIP` now gets the kiln too.

### cement_kiln-v6: a score in euros on the day's free-lime limit (2026-12-05, unreleased)

The owner un-paused the kiln for v1 (2026-12-05). Breaking for `cement_kiln`:

- **The score is money.** A step costs the kiln burner's coal and its CO2 at
  2024 prices, and the clinker made while discharge free lime is over the day's
  limit at its whole value; a trip costs 24 h of clinker. Read over every step
  after an hour's burn-in, with the kiln's heat as the window's edge charge,
  both ways: the heat it ends without is charged and a fuller kiln credited
  (owner, 2026-12-07). Upgrade: the reward terms are now `fuel`, `carbon`, `off_spec` and `failure`,
  in EUR; `tracking` and `running` are gone.
- **The observation's index 7 is the day's limit,** drawn in 1.0 to 2.0 % a
  window (was a target in 0.8 to 1.8 %).
- **The expert** holds a margin of 0.5 % under the limit (the zone rule), and
  its two scaling factors come from written rules, not a grid.
- The kiln is job-scored (`scoring.JOB_SCORED`); it leaves `TRACKED_TERMS` and
  `CONSUMPTION`.

### wind_turbine made certifiable, frozen again in place as `TargetGym/wind_turbine-v1` (2026-12-06)

The certified-evaluation study (2026-12-02) found the expert's expected cost
decided by rare cascades of overspeed trips that the 10 scored seeds a scenario
never drew. The plant is fixed and every line recorded again (owner, 2026-12-02
to 2026-12-05).

- A reset in a strong rotor wind balances the rotor at feather. It started at
  fine pitch and tripped again at every restart.
- A trip keeps the turbine down for its 2 h restart, so a window holds at most
  one.
- A smooth overspeed supervisor from about 1.10 times rated, reading the rotor
  in the free wind, feathers whatever the controller sends. Its level is the
  observation's eighth channel. No line in the record trips.
- The reference, S1's baseline controller, was frozen again on the fixed plant.
  It costs 6.13e-5 $ a step on the scoring seeds, with no trip.
- Every line was recorded again on Python 3.14.10 and JAX 0.11.2. The
  observation-only MPC saves 64.9 % [53.1 %, 71.4 %] over the reference, on
  seeds 200 to 203 of each scenario: a window takes it 5 to 11 h on one CPU
  (`record_v1.LINE_SEEDS`). Doing nothing, PPO and SAC cost far more than the
  reference.
- A 1 s re-plan of the MPC, its 30 moves each held 4 steps, was tried and
  dropped. It cost 1.2 to 27 times the expert's on seed 200 of each scenario,
  most of it tower fatigue, and ran no faster.
- CI holds doing nothing to its record on the stack that recorded it (the
  `own_stack` marker and job). Its cost moves by up to 17 % between software
  stacks, so on CI's records stack it is held to its trips.
- A card's breakdown of a line run on fewer seeds sets it against the expert on
  that line's seeds.

Upgrade notes: `wind_turbine`'s observation gains a channel, the supervisor's
level (7 to 8), and its dynamics and rewards change at every step the supervisor
acts and at every reset in a strong wind. wind_turbine-v6 is re-stamped in place,
since no release shipped it. The earlier v1 manifest and records are
superseded.

### distillation joins the scored suite, frozen as `TargetGym/distillation-v1` (2026-11-30)

The owner's picks of 2026-11-23 and 2026-11-29 on the column's score (PR 228),
under the v1 task protocol.

- `distillation` is the fifth scored task (`tg.FLAGSHIP`), frozen as
  `TargetGym/distillation-v1`. Its reference is the reference ladder's cascade
  rung, which holds the distillate at 0.98857, frozen in the package.
- Its score is in kmol of boilup a step, and it prices what a column sells.
  The light key lost in the bottoms and the distillate's give-away past its spec
  cost 100 kmol of boilup a kmol, from Column A's product and energy prices
  (Jacobsen and Skogestad 2012). Distillate under its spec sells a grade down,
  8.45 kmol of boilup a kmol, from propylene's contract grades. Bottoms over
  their spec go through the column again at the nominal V/F, 3.206, which stays
  unsourced (owner, 2026-11-29).
- `distillation.oracle.observation_only_mpc` is the MPC on the observation that
  `scripts/record_v1.py` records. It saves 6.65 % [6.57, 6.73] over the
  reference on seeds 200 to 209. PPO and SAC lose to the reference.
- Its tie is its measured noise floor, a relative gap of 0.00227
  (`data/charter/noise_floor/distillation.json`, measured on 2026-12-01), not
  the default 0.001. distillation-v1 was first frozen on the default; no release
  shipped that version, so it was frozen again in place on the floor and every
  line was recorded again (owner, 2026-12-01). Every line kept its figures.
- A frozen task's scoring definition divides the declared shares by their
  correctly rounded total (`v1.scenario_names`), so its digest is the same on
  Python 3.11 as on 3.12 and later. `scenarios.weights` keeps the plain sum,
  which differs on 3.11 by a rounding error at most.

Upgrade notes: `distillation`'s rewards change at every step that gives away
purity or sends the distillate off spec. distillation-v9 is re-stamped in place,
since no release shipped it, and its earlier records are superseded. Code that
loops over `tg.FLAGSHIP` now gets five tasks.

### wind_turbine frozen as `TargetGym/wind_turbine-v1` (2026-12-01)

The fourth frozen task, under the v1 task protocol.

- Its v1 record holds five lines on the scoring seeds, all on Python 3.14.10 and
  JAX 0.11.2. The observation-only MPC saves 68.8 % [60.0 %, 74.4 %] over the
  frozen reference, with no trip. Doing nothing trips on 53 of the 60 windows,
  PPO 159 times and SAC 30 times; all three cost far more than the reference.
- The card (`docs/cards/wind_turbine.md`) breaks the saving down by term. It
  reports how fast each line runs the rotor near rated, which no price charges,
  and an end effect: torque at its top over the window's last 5 s gains 0.33
  points of the reference's J on near_rated. The owner accepted both
  unpriced (2026-11-30).
- `tg.score` runs doing nothing compiled, one episode at a time, whether its
  episodes are saved or not, so a line assembled from saved episodes is the
  line run in one process.

Upgrade notes: `gymnasium.make("TargetGym/wind_turbine-v1")` gives the episode
its score runs. A change to the task now becomes `wind_turbine-v2` beside it.

### wind_turbine joins the scored suite, on sourced prices (2026-11-30)

The owner's picks of 2026-11-29 ("Published load, source all") and 2026-11-30
("Wind, on its session's picks"), under the v1 task protocol.

- `wind_turbine` is the fourth scored task (`tg.FLAGSHIP`). Its reference is
  S1's baseline controller with its published gains (`published`), frozen in
  the package; peak shaving no longer pays at the sourced prices.
- Its score is priced on published figures. Lost production is valued at 39
  $/MWh, NREL's land-based LCOE for 2022, and the tower and the pitch system
  cost $1,225,000 and $60,000, from NREL's cost review of the same year. The
  tower's design rate is a published 20-year load, a damage-equivalent load of
  86 MN m (Guo, Schlipf and Cheng 2023), where it was S1's own damage. The
  pitch's design travel is 0.19 deg a step, the top of ROSCO's travel on the same
  turbine, where it was S1's own. A trip costs $1,390: 2 h of production at the
  energy price and the $1,000 callout, which stays unsourced (owner, 2026-11-30).
- The trip's `failure_cost` is derived from the same constants as the energy
  price, so the two agree. It was fixed at 60 $/MWh.
- `wind_turbine.oracle.observation_only_mpc`, the MPC on the observation that
  `scripts/record_v1.py` records: the receding oracle with the tower's rainflow
  rows counted online, fed the shared estimator, on a 30 s horizon.

Upgrade notes: `wind_turbine`'s rewards change at every step that loses
production, moves the tower or moves the pitch, and its earlier records are
superseded. Code that loops over `tg.FLAGSHIP` now gets four tasks. A caller
who replaces `energy_price` on `WindTurbineParams` replaces `failure_cost` too.

### Three scored tasks, and frozen tasks checked on their v1 record (2026-11-29)

The owner's picks of 2026-11-29 on the integration branch's CI triage.

- The scored suite is `reactor`, `hvac` and `cstr` (`tg.FLAGSHIP`).
  `compressor_surge` and `ph_neutralization`, parked since 2026-11-28, ship
  registered and under review, and `tg.score` refuses them as it refuses any
  task outside the suite.
- A task frozen as `TargetGym/<task>-v1` is checked against its v1 record: the
  record was taken on the parts the task froze with, and it shows the task
  ready. Its charter record, baseline rows and protocol row stay in the package
  and are no longer held current, and the recorders leave them alone
  (`charter.charter_recorded`).
- `compressor_surge`'s expert is tuned again by its recipe, on the demand range
  that has been the default since 2026-11-27 (0.7 to 0.95, the normal day). The
  ladder now passes at the 10 % control line, where it passed at 15 %, and the
  speed loop's gain falls from 0.289 to 0.094. The gains are stored at all three
  noise levels; the task's recorded rows are stale.

Upgrade notes: code that loops over `tg.FLAGSHIP` now gets three tasks. To
compare a policy on `compressor_surge` or `ph_neutralization`, use
`tg.score_policy`, which runs a task outside the suite against its expert.

### The reactor's score: an end charge, and every trade-off price sourced (2026-11-28)

The owner's three picks of 2026-11-28 (v1 task protocol, items 2 and 3).

- A scored run is charged what its core's stock lost from the reset to its last
  step, and credited what it gained, spread over the run's steps (`scoring_runs`,
  the reactor's protocol). The stock is the boron the core owes
  (`reactor.env.owed_dilution`): the dilution that brings Tavg back on its program
  with the rods at their park, at the core's own coefficients, less the boron the
  line already carries, valued at the effluent it takes (`reactor.env.stored_value`). Without it the MPC stopped
  diluting on a run's last day for 75 % of its 12.85 % baseload saving; with it,
  knowing the end no longer pays: 9.39 % against 9.99 % for the planner that plans
  past it (seeds 100 to 109). The reward carries no such charge.
- Rods cost nothing to move (`rod_step_price` 0): no published price for a rod step
  was found. Their travel is still counted (`rod_moved`).
- Tavg off its program is priced as lost output at spot, $184/h per K
  (`imbalance_multiple` 0.0023), as every other lost output is; it was 1.25 x spot,
  ours. The floor costs follow ($0.0767 a step).
- The effluent's $0.0628/kg is sourced: EPRI 1011728 (2005) puts US plants' liquid
  radwaste processing at $0.040 to $0.159 a kg.
- The day planner plans past a run's end, which the end charge prices, and its cold
  solve's second start prices a rod step at $100 (`DEAR_ROD_STEP`), whatever the
  task's own price.
- reactor-v10 is re-stamped in place: it shipped in no release. Every reactor
  record is stale until it is recorded again.

### Frozen tasks: `TargetGym/<task>-v1` (2026-11-28)

Item 9 of the task protocol. No task is frozen yet.

- A task with the protocol's nine items is frozen once, by
  `scripts/freeze_v1.py <task>`. Its manifest, `src/target_gym/data/v1/<task>.json`,
  fingerprints three parts. The plant is the environment's code, the shared physics
  and the scored parameters. The scoring is each scenario's weight and parameters,
  the scoring seeds, the scored window and its edge charge, the run length and the
  tie tolerance. The reference is the frozen reference's law and the code that
  builds it. `tests/test_v1_freeze.py` fails when any part moves. A change to a
  frozen task becomes `<task>-v2` beside it.
- `import target_gym` registers every frozen task with Gymnasium.
  `gymnasium.make("TargetGym/<task>-v1")` gives the episode its score runs: the
  heaviest scenario by default, another with `scenario=`. The reactor's is its
  scored 7-day run.
- The version stamps the environments carry today (`reactor-v10`, `hvac-v6` and
  the rest) become development stamps. They keep counting changes to the code,
  re-stamps in place included; a published result cites a frozen ID instead. Each
  manifest records the development stamp its task froze at.

### compressor_surge's MPC holds the reference's control line (2026-11-28)

- The MPC's surge limit is the vendors' 10 % control line on the map, the line the
  reference holds (`compressor_surge.oracle.control_line`), in place of the
  machine's true line, which the observation hides. Planned on the true line, the
  last recorded MPC line tripped 19 of 20 approach episodes (v1 task pages, finding
  1; owner, 2026-11-28). The step's soft minimum of Phi is compared with the line
  less its steady allowance, so a plant resting on the line meets it as the
  reference's does. The MPC's record is stale until it is recorded again.
- The task's sentence says what the job is: the header pressure is held inside its
  zone about a constant setpoint at the least recycle energy, each surge is
  charged, and three within 15 s trip the plant (finding 7).

### hvac: an observation-only MPC, and the reference frozen again (2026-11-28)

- hvac's reference was frozen again on the plant PR 306 re-stamped
  (`scripts/reference_ladder.py --freeze`, int at caaf3cd0, Python 3.13 and JAX
  0.6.2 from the lock). **The comparator changed: the ladder now keeps the PI rung,
  not the feedforward rung**, on the room at 22.0 C as before. Under the shortfall
  charge the two cost 0.006577 and 0.006607 EUR a step on the ladder's seeds, 0.45 %
  apart. Every saving on hvac is quoted against the PI rung from this change on.
- `hvac.oracle.observation_only_mpc(env, params, plan)`, the line
  `scripts/record_v1.py` records for item 5: the window planner fed the shared
  estimator's belief, pricing comfort at its expected cost under the weather's
  forecast error (`oracle.room_spread`, `oracle.expected_excess`). The registry's
  full-state MPC is unchanged.
- The planner smooths the slab heat's two edges at the smoothing protocol's
  width, 0.38 K (`data/oracle_widths/hvac.json`): the file predated the heat
  source's size and listed no site, so every solve ran at width 0 and about 80 %
  of them hit the iteration cap.

### The learning check is reported (2026-11-27)

The owner's decision of 2026-11-27, "Report-only", as charter J7 says.

- **`tests/rl/test_learning.py` reports and no longer gates.** It trains five PPO
  runs through `target_gym.learned.train`, the v1 record's runner, and records
  their mean returns, the best constant action's and the shipped expert's on
  validation seeds 300 to 309. `TG_LEARNING_REPORT` names a folder for one JSON
  file per task, and CI's learning job tables them in its summary. The test fails
  only on a return that is not finite.
- **A stale record no longer stops CI's learning job.** It still runs after
  `records`, whatever that job found, on every push and on pull requests into
  main, so its numbers stay visible on the integration branch.
- Why: the 200k-step PPO lost to the best constant on all eight tasks. Each task's
  result changed with its own plant's rebuild (plane, battery and glass_furnace on
  2026-11-06), and neither a squashed policy nor 64 times the steps cleared the bar
  on cstr or battery. glass_furnace turns NaN under a constant full fuel valve on
  seed 209 (#310).

### Docs for comparing an agent, and a beta (2026-11-27)

After the outside review of 2026-11-27 (M2, M4, L3) and the owner's pickers the
same day.

- 0.8.0 is labelled a beta in the README, as PyPI's classifier says. A new page,
  [Comparing an agent with the reference](docs/comparing.md), which the README
  links first, shows how to train on the scenarios, where to choose checkpoints
  and how to read `tg.score`. The README's examples run on scored tasks.
- The docs no longer call the MPC an upper bound, or the ceiling a limit: both
  are achieved costs. The README counts its tasks and their MPCs right.
- The throughput benchmark (`benchmark_speed`) times gymnax's `step` with its
  auto-reset on the scored configuration, a key for every environment and step,
  random actions, and everything `step` returns kept, where it kept only the
  state with one key and zero actions. `docs/performance.md` is measured again
  on one named machine, where the old method overstated the rate 1.6 to 19
  times.
- The install notes say matplotlib, seaborn and pandas come with gymnax, which
  requires them; an extra for them would make no install lighter.

### hvac's window edge and the scored defaults (2026-11-27)

Two findings of the outside RL research review, fixed as the owner decided by
picker on 2026-11-27.

- hvac's evaluation no longer credits a store left fuller at the end of the scored
  days (H2, "No credit, charge a shortfall"). A store left emptier than it began is
  charged its shortfall once, at the dearest price heat can cost the plant: the
  punta tariff over the heat pump's COP at the valve's top supply, EUR 0.0769 per
  kWh of heat (`hvac.env.shortfall_price`). Ending at the start level is neutral.
  The old charge, at the night tariff over the design supply's COP, both ways, paid
  an agent for a night at full supply on the last scored day (0.9 % under the
  expert) and for the supply shut after 08:00 on that day (4.8 % under it), and its
  credit made one shoulder-season seed's cost negative. The rule is
  `evaluation.Evaluation`'s, so any task that names an edge charge has it. The
  training reward is unchanged and still carries no edge charge (hvac's
  `PHYSICS.md` section 5 says how the two differ).
- hvac's oracle plans the same objective: the store's shortfall at the window's end
  is a fourth hinge, paid once, with the store's value at the window's start
  carried as a third planned state (`hvac.oracle.WindowOracle`).
- `tg.make(name)` gives each scored task's heaviest scenario (H1, "Heaviest
  scenario"): `normal` for `ph_neutralization` and `compressor_surge` (as for
  `hvac` and `cstr` already), `baseload` for the `reactor`. Every scenario resolves
  to exactly the parameters it resolved to before, so only a run on the defaults
  moves (`tests/test_scored_defaults.py`). The reference ladder's pH row reads its
  bump tests' upset sizes from the bad day, where it read them from the default.
- Two checks that read only the default now read the heaviest scenarios, and the
  owner settled what they found (picker, 2026-11-27). On pH's normal day random
  actions survive an episode at 8879 L, above the 6480 L a trip charged, so
  `failure_cost` rises from 9 to 13 L a step: a trip charges 9360 L and never
  pays. At the reactor's baseload with no input the axial offset drifts from the
  reset's xenon tilt, so the conformance check lists the reactor as open-loop
  unstable, an uncontrolled axial xenon transient, until the 0.10.0 realism batch
  reviews axial damping across the fuel cycle.
- `hvac-v6`, `ph_neutralization-v6`, `compressor_surge-v5` and `reactor-v10`, which
  no release shipped, are re-stamped in place.

### The charter's comparison as one call (2026-11-27)

After the outside review of 2026-11-27 (C1, M1, L2, H5) and the owner's pickers
the same day.

- `tg.score(name, policy)` runs the charter's protocol on a scored task: every
  scenario at its share of operating time, on the scoring seeds, each episode
  read over the scored window with its edge charge, the reactor on its pinned
  7-day streams, and the frozen reference run beside the policy on the same
  seeds and worlds. It returns `scoring.headline`'s saving with its interval,
  one row per scenario beside it, the charter record's reference, best null,
  MPC and ceiling `J` and the room, the reference's exits out of sample, and
  whether the policy read the state. On the reactor it reports baseload days
  and load-following days apart (`days`). A list of policies is one per
  training run.
- It runs a policy given as `policy(obs) -> action`, or in the experts' form,
  compiled once for every seed (`scorecard.rollouts`), where the older scorer
  stepped one episode at a time on the host. A policy that keeps its own Python
  memory, any with `jit=False`, and a `FullState` still run on the host.
- The ladder's rows ship in the package, `target_gym.reference.rows`, with what
  a row is made of in `target_gym.reference.row`, so `tg.make_reference` and
  `charter.charter_tasks` work from an install. `reference_ladder.py --freeze`
  with no task named freezes the scored suite, and says when a re-freeze
  changes a task's kept rung or setpoint: the CHANGELOG then announces it as a
  change of the comparator (CONTRIBUTING.md).
- cstr's frozen reference is gone with cstr from the scored suite.

### Verdict statistics and the RL protocol (2026-11-27)

The outside review's statistics findings (H3, H4, L1, H2, M6, M7, M8, L4, L5),
under the owner's decision "Fixed seeds, run-level bootstrap".

- **The scoring seeds are fixed.** J4 reads the ten anchor seeds 200 to 209 in
  every scenario, once. `charter.stop_seeds`, `charter.paired_interval` and the
  `STOP_*` constants are removed: the stop rule looked up to five times at an
  unadjusted interval and declared a false win 10 to 11.5 % of the time.
- **`scoring.headline` has one verdict statistic, the weighted-mean saving.** One
  policy gets a t interval on its paired per-seed costs (Fieller's); an agent,
  whose `"policy"` costs hold one row per training run, a two-level bootstrap over
  runs and then seeds, with `run_savings` beside it. Scenarios with the same seeds
  are resampled together. Costs may be negative while `J_reference` is above 0.
  `tie` makes a seed within the task's noise floor a tie (`ties`), and travel and
  reversals per seed add `travel_ratio` and `reversal_ratio`, reported only.
- **Each scored task's noise floor is published** in `data/charter/noise_floor/`
  (`scripts/record_charter.py --noise-floor`), and `charter.tie_tolerance` reads
  it. `charter.VALIDATION_SEEDS`, 300 to 349, is where agents choose checkpoints
  and hyperparameters.
- The charter record's anchor line records each seed's actuator travel and
  reversals, so its fingerprint moved: the anchor parts are stale until the
  re-record.
- `rl_results.record_result` takes `costs` and `seeds`, each run's cost on each
  scoring seed of each scenario, stamped with the charter's fingerprints of the
  reference; a re-record of the reference makes the result stale.
- `docs/rl-protocol.md` sections 2, 4, 5, 6 and 9 follow the charter: train on
  `info["measured_reward"]`, 30 runs, validation seeds, the discount
  `gamma = 1 - 1/(10 T)` with each scored task's `T`. The learning check (J7)
  covers the five scored tasks.

### The charter's reference from an install (2026-11-27)

After the outside review of 2026-11-27 (C1, M3, M5, H1).

- `tg.make_reference(name)` gives a scored task's reference controller: the rung
  of the reference ladder the charter kept for it, or the reactor's shipped
  expert. It steps like `tg.make_expert`'s expert, reads the observation only,
  and is built from package data, `data/reference/<task>.json`, with no bump
  test. `ref.rung` names it and `ref.params(scenario)` gives the configuration
  its line runs on. A reference frozen on another plant is refused
  (`target_gym.reference.StaleReference`). The files are written by the
  ladder's export command, which checks that the rung rebuilt from the file
  costs, seed by seed on the scoring seeds, what the ladder's own rung cost:

      uv run python scripts/reference_ladder.py --freeze

  The files in this tree are a working sample on the plants of this date; the
  re-record of the scored suite freezes them again with the same command.
- `tg.make(name, scenario="bad_day")` gives any of a task's scenarios: the
  scored configuration with that scenario's overrides, then any field given.
  `tg.list_scenarios(name)` names them with their share of operating time, the
  weight the score gives each.
- The reference ladder places a zone's setpoint on seeds 110 to 119, apart from
  every seed a line is read on (J3's 100 to 109, J4's scoring seeds from 200,
  J2's hash seeds). The export records the kept rung's placement and its exits
  on J2's hash seeds. A setpoint placed on the lines' own seeds made the
  reference's line optimistic there. This can move a task's kept setpoint, so
  the re-record of the scored suite is a change of the comparator.
- A policy reads the simulator's true state only when it is wrapped as
  `tg.FullState(policy)`. The runners decided it from the signature, so a
  `policy(obs, deterministic=True)` was handed the state as its second argument.
  An episode's `read_state` says which a policy was.

### Scaled observations and rewards (2026-11-25)

- `target_gym.scaled.ScaledEnv`, an optional gymnax wrapper for training, maps
  each observation's documented range to [-1, 1] and divides the reward by one
  fixed constant per task (`scaled.SCALES`, the five scored tasks). The raw
  reward rides in `info["raw_reward"]`. The score never reads the wrapper, and
  `scaled.raw_policy` hands `score_policy` a policy trained on scaled
  observations.

### Reactor curve book, cycle draw and limits (2026-11-25)

- The reactor's expert reads a measured curve book: the recipe's physics tests at
  power (a dilution bump, a calibrated rod bump) at both ends of the load-following
  range replace the plant's own lines. Its turbine thresholds follow a rule on the
  measured load wobble.
- A reactor run's core is drawn so it never reaches the end of its load-following
  range (reactor-v10, re-stamped in place: it never shipped). Scoring runs build
  their stream's params with the run's length.
- The reactor's DNB limit follows NUREG-1431 Rev. 5.0 (ML21259A155), LCO 3.4.1: 2 h
  to restore, then the turbine unloads along a straight line to MODE 2's 5 % over
  6 h, and the plant goes to hot standby after 8 h above the limit without a break,
  where it went at 2 h (`dnb_restore`, `dnb_allowed`, `mode_2_load`).
- The reactor's rod insertion limit follows NUREG-1431 Rev. 5.0, LCO 3.1.6
  Conditions B and D: 2 h to restore, then the turbine unloads along a straight
  line to no load over 6 h, and hot standby after 8 h past the limit
  (`ril_restore`, `ril_allowed`).
- The reactor's expert lets its Tavg loop go once Tavg is back inside its free
  band. Holding the loop's output there kept moving boron for a Tavg nothing
  charges, which made the expert fragile to its curve book late in the cycle.
- The reactor's boron line delay is the plant's: `boron_delay` (20 steps on the
  shipped member) replaces `boron_delay_range`, drawn at every reset, and the
  family sweep draws it per member, 10 to 30 steps. The expert leads the plan's
  boron, and pulls in its xenon tool's edges, by the dead time its recipe measures
  (`theta`, 660 s on the shipped member), where it led by a fixed 600 s.
- The reactor recipe halves a rod bump that crosses Tavg's floor, and repeats it,
  instead of tripping the plant (at most three halvings, then refused). Members
  whose bumps stay above the floor read the same numbers.

### Upgrading from 0.7.0

The next release is 0.8.0, because these changes break code written for
0.7.0:

- **The scored tasks' defaults are their heaviest scenarios** (2026-11-27). A
  changed default changes what `tg.make(name)` and `env.default_params` give.
  Upgrade notes:
  - `ph_neutralization`: `acid_upset_size` and `flow_swing` default to 0, the
    normal day. The old default, both at 0.2, is the bad day:
    `tg.make("ph_neutralization", scenario="bad_day")`.
  - `ph_neutralization`: a trip now charges 13 L of reagent a step for its
    720-step restart, where it charged 9, so episodes with a trip cost more.
  - `compressor_surge`: `demand_range` defaults to (0.7, 0.95), the normal day.
    The old (0.35, 0.95) was the dropped load swings' range, which no scenario
    scores; pass `demand_range=(0.35, 0.95)` to run it.
  - `reactor`: `ramp_down_range` defaults to (1e6, 1e6), a baseload day whose ramp
    never comes. The old default, an EDF daily load follow, is
    `ramp_down_range=(1800.0, 7200.0)`; each load-follow scenario now sets it.
  - Every scenario's parameters are unchanged, so nothing scored through
    `scenarios.params_for` or a stream moves.
- **hvac's evaluation charges a shortfall and credits nothing at the window's
  edge** (2026-11-27). Upgrade notes:
  - A store left fuller at the end of the scored days earns nothing; one left
    emptier pays its shortfall at `hvac.env.shortfall_price`, EUR 2.137e-8 per J.
    hvac's scored costs move, and can no longer be negative.
  - `HVACParams.T_out_design` is gone: it priced the stored heat and nothing else.
    `hvac.env.stored_heat_price` is replaced by `shortfall_price`, and
    `hvac.env.stored_heat_cost` is gone.
  - `env.stored_value` prices the store at the shortfall price.
- **A win needs more than float noise.** `score_policy`'s `win_rate` and
  `transient_win_rate` count a seed within the task's tie tolerance as not won
  (`charter.tie_tolerance`: each scored task's noise floor, 1e-3 elsewhere), so
  a controller scored against its own expert no longer wins seeds by rounding.
  pH's `off_spec` share reads its permit, 6 to 9, where it read 6.5 to 8.5.
- **On a scored task, `score_policy` is the charter's comparison.** With its
  default arguments on a task of `tg.FLAGSHIP` it returns `tg.score`'s result,
  on its first `seeds` scoring seeds. Upgrade notes:
  - Read `saving`, `saving_ci` and `scenarios` where you read `ratio`,
    `score` and `headroom`: the tracking score is not defined on a task charged
    in money, and the old fields were NaN or 0 there.
  - Pass `params` to keep the older protocol against the shipped expert.
  - The ladder's rows moved from `scripts/ladder_rows/<task>.py` to
    `target_gym.reference.rows.<task>`, and `Cv`, `Inner`, `Limit`, `Valve`,
    `Row` and `corners` to `target_gym.reference.row`;
    `scripts/reference_ladder.py` still offers them by their old names.
- **A policy is given the simulator's true state only when it says so.** The
  runners (`runners.one_episode`, `eval.run_episode` and the scorers built on
  them) passed `(obs, state)` to any policy whose signature took two arguments.
  Upgrade notes:
  - Wrap a policy that reads the state: `tg.FullState(policy)`, with
    `policy(obs, state)`. One that needs two arguments and is not wrapped is
    refused with a `TypeError` that says so.
  - Every other policy is called as `policy(obs)`, whatever its signature: a
    second argument with a default keeps its default.
  - `runners.baseline_policy(spec, "mpc")` returns a `FullState`; the private
    `runners._wants_state` is gone (`runners.reads_state` says the same, by the
    wrapper alone).
- **Five tasks are scored, and the other twenty ship registered, not scored.**
  `tg.FLAGSHIP` names the scored suite: `reactor`, `hvac`, `cstr`,
  `compressor_surge` and `ph_neutralization`. `cstr` left it on 2026-11-27 and
  rejoined it on 2026-11-28 (owner). Upgrade notes:
  - Every task still runs through `tg.make`, and `tg.list_envs()` still gives
    all 25 names.
  - Results are published for the scored suite only. The page of a task
    outside it says where the task stands (under review, Extra or a test
    fixture) and prints no recorded number. Its recorded rows stay in
    `src/target_gym/data/` and are no longer kept current.
  - `suite.run_suite` runs the scored tasks by default, and `suite.profile`
    counts a task's tags only if it is scored. Name a task in `tasks` to run
    it anyway.
  - The capability profile page and its chart are left out of the docs for
    this release. `target_gym.suite` still works, and the page returns when
    the radar is rebuilt on the saving over the reference.
  - The generated pages publish a recorded row only while its fingerprint or
    version stamp matches the code. A stale row stays in `data/`; its task's
    page says it was recorded on an earlier version and shows the numbers
    again once it is re-recorded. `records.current_parts` gives the current
    part of an old-format row.
  - Each scored task's page names the hidden facts its ceiling reads (the
    true surge line, the acid strength, the weather or load ahead), so part
    of the room may be out of reach of a policy; the list is
    `charter.CEILING_READS`.
- **The aircraft family was rebuilt after the 2026-11-10 review, and its ten
  versions went up by one; `wake_surf` is new.** Upgrade notes:
  - The A320's longitudinal airframe is now a swept wing (DATCOM's lift slope and
    Mach growth) and a real horizontal tail with the wing's downwash, with
    inertias from JSBSim's A320. `PlaneParams.I`, `PlaneParams3D.I`, `I_x` and
    `elevator_surface` are gone: use `pitch_gyration_radius`,
    `roll_gyration_radius` and the `tail_*`, `stabilizer_*` and
    `elevator_effectiveness` fields. The fixed attitude loop was retuned on it.
  - The engine's lag lengthens with altitude in corrected time (6.3 s at FL350).
  - Every controller's pitch demand is held to an autopilot's 0.2 g either side
    of the flight path's load (`ap_load_increment`).
  - `plane` and `plane3d_heading` charge an `economy` term, fuel and time by the
    cost index; the band costs are unchanged.
  - `plane3d_heading` scores and observes the heading flown, not the track: a
    nineteenth observation, `heading` (22 with the wind sensor).
  - `plane3d_racetrack`'s turns are sized for the maximum ground speed at 25 deg.
  - `plane3d_circle` and `plane3d_figure8` fly the amended plant (protections,
    light zones, an established start): the circle at 10.5 to 15 km for 600 s,
    the figure-8 at a half-width of 36 to 38 km.
  - `patrol`, `patrol_range_bearing` and `formation` fly an F/A-18 Hornet
    (`plane3d/hornet.py`) on AFF's mission: slots, separation and tolerance
    change, and the patrol's air keeps 20 s, not 5. Their lead turns at up to
    0.0303 rad/s, the parade turn's 30 deg of bank. Their expert is NASA AFF's
    direct hold (`FormationHoldParams.law` 1), over a Hornet attitude loop
    whose roll D rises to the F/A-18's own roll damper. On
    `patrol_range_bearing` the range is known from vision: it has no reading.
  - `wake_surf`: an A320 surfing an A320's wake 3 km in trail.

- **`glass_furnace` charges the defects its tank blocks give off, reads them, and
  has a new oracle without a seed.** `glass_furnace-v6` is unreleased and was
  re-stamped in place. Upgrade notes:
  - The plant carries the temperature of the blocks its glass touches. A block at or
    above 1450 C gives off defects when its temperature rises, and fining still
    running past the last port is reboil (REALITY.md section 10; the two rates and
    the 1450 C are ours). On a step that keeps both marks, the reward's lost-glass
    term charges the plates those defects reject. `PhysicalParams` gains
    `block_lag`, `block_release_T`, `block_release` and `reboil_plate`, and the
    plant's fields `block` and `defects`.
  - The observation has 13 channels, not 12: the last is the defects per plate read
    at the cold end, 0.3 h late.
  - The oracle without a seed, which `make_oracle("glass_furnace")` and the runners
    build, plans every 4 h and prices the chance of a lost step in place of a limit
    on the fining share; the one it replaces lost a tenth of its steps on this
    plant. `GlassOracle` takes `spread` and `paths` and no longer `replan_hours`,
    and `oracle.solve` takes `fining_spread`. With a seed the oracle is unchanged.
  - Every recorded row of the task predates this plant, except its ceiling
    (`data/oracle_ceilings/glass_furnace.json`: reference 49.23, ceiling 46.96).
- **`reactor` has a third action, a core at a drawn point of its fuel cycle, and
  the standard specification's offset limits** (2026-11-15; `reactor-v10`, which no
  release shipped, keeps its number). Upgrade notes:
  - The action is `[rod demand, boron flow, turbine loading rate]`: a policy with
    two outputs must be rebuilt. With the third action at +1 the turbine follows
    the dispatch's plan, as it always did before. The plan the turbine does not
    take is charged as lost output at $80/MWh.
  - The observation has 16 channels: the core's cycle point (13), the plan's load
    now (14) and the offset's penalty time in hours (15) joined.
  - The core sits at a point drawn evenly over the first 90 % of its cycle, with
    that point's boron (1690 ppm at the start, 0 at the end), moderator
    coefficient and boron worth. `ReactorParams(cycle_range=(0.0, 0.0))` is the
    start-of-cycle core of before. `renewal_days` is gone: a stream's core burns
    through the range and refuels at its end (`refuels`).
  - The turbine takes no more load than its valves pass wide open on the steam
    it has: 105 % of rated flow at rated steam, less on colder steam
    (`valve_margin`, `steam_slope`, `env.turbine_capacity`). On Tavg's program it
    never binds; with Tavg 3.5 K under it at full load the turbine falls under its
    plan, and what it does not take is lost output.
  - The turbine does not load while Tavg is 10 F (5.556 K) or more under its
    program at the turbine's load, and loads again once Tavg is back
    (`loading_stop`, the units' interlock C-16). It holds the load and unloads
    nothing. What it does is Vogtle's safety report's; the setpoint is a training
    card's, flagged in `REALITY.md`.
  - The steam generators' safety valves relieve the steam over 1176 psig
    (570.0 K; `relief_temperature`, `relief_accumulation`, `env.steam_relief`).
    On Tavg's program they never lift. They bound how hot the primary can sit
    at part load: 7.7 K over its program at half load, past which added
    reactivity raises the power and blows steam.
  - The offset's band is 5 % of rated delta I at every power (it was 5 % of
    offset, so half as wide at half power). Penalty time counts in full at 50 %
    of rated power and above, by half from 15 % to 50 % and not below; at 90 %
    and above the flux difference must be back in its band within 30 min; from
    50 % to 90 % it must stay inside the acceptable operation limits (NUREG-1431,
    Bases B 3.2.3A).
  - The expert is rebuilt for it: the same procedure, run from the curve book at
    the day's cycle point, with the turbine loaded at the rate the boron line
    carries. `ReferenceParams` lost `t_Kc`, `t_Ti`, `ff` and `dead_band` and
    gained `theta`, `backoff` and `longest`; the helpers `curve_book`,
    `ppm_per_load`, `tavg_per_ppm`, `tavg_spread`, `carried_rate` and
    `turbine_demand` are new. `make_reactor_pid_controller(plant=..., wd_Kc=...,
    wd_Ti=..., theta=...)` builds the expert on a family member's own curve book
    and bump-test numbers; with no argument it is the shipped expert. Its boron
    dead time `theta` is 600 s, the recipe's reading on this plant (it carried the
    previous plant's 615 s).
  - The oracle is rebuilt too: `make_oracle("reactor")` now plans the whole day
    ahead on a 5 min knot model, with the turbine's load as one of its moves, and
    solves again every half hour (`reactor/oracle.py`, `reactor/oracle_model.py`).
    It replaces the five-minute plan of the rods and the boron, which kept the
    turbine on its plan. Its first step of an episode solves for a minute or
    two, and a day takes it a few minutes. `data/oracle_widths/reactor.json` is
    gone with the model it described.
  - A trickle of boron flow now moves the boron it pays for (2026-11-23). The
    mixing summed changes smaller than a single-precision boron can hold over a
    sub-step, so 72 kg of water diluted as 130 kg and 36 kg as none. The sum now
    carries its rounding (`ReactorState.boron_carry`); large flows are unchanged.
  - The oracle's first solve of a day also solves from the plan that leaves the
    rods parked, and keeps the cheaper of the two. From its first guess alone it
    ended, on baseload days whose xenon dips, on a plan $13 dearer in its own
    model, and lost those days to the expert.
  - A reset holds the reactor's own starting move (`Reactor.initial_action`: rods
    parked, no boron flow, the turbine on its plan). The action held after a reset
    was the middle of the box, so the charter's "hold reset" null drove the rods
    to half their stroke. No step, reward or observation changes.
- **Every task now reads through noisy instruments, and all 24 versions went up
  by one.** Observations report what a plant's sensors would, with their scatter
  and digital steps, so `tg.make(name)` gives different observations, and experts
  and tuners read them too. The figures and their status are in each task's
  `PHYSICS.md` and in docs/proposals/measurement-noise.md.
  - `reward`, trips, termination, the score and the time-in-band and settle KPIs
    stay on the true state, and oracles still read the exact state. Scoring floors
    and ceilings did not move.
  - To get the noise-free task back, pass `sensor_noise_scale=0` in the params,
    which also turns rounding off. Other values test how far a result depends on
    the figures. Two experts changed for good: `unstable_cstr`'s inner loop and
    `patrol_bearing_only`'s lead estimator now filter what they differentiate.
  - `info["measured_reward"]` holds the cost a plant could compute from its own
    sensors, for a learner to train on. Trips in it come from the true state.
  - A policy trained on exact observations will meet noise it has not seen, and a
    number published against an earlier version does not describe these tasks.
  - `wind_turbine`'s state gains a `power` field, and `patrol_bearing_only`'s
    elevation now inherits a 25 ft step on the lead's altitude.
- **Readings can be late.** `Reading` has `dead_time`, `sampled` and `lag`, and
  `distillation`'s analysers now report a sample 5 minutes old, every 5 minutes.
  `sensor_noise_scale` 0 removes noise only, so it no longer means the plant as it
  is: use `base.true_obs` for that. `measured_reward` reads the same late copy.
  Each state has `sensor_history`, and a state built by hand with a batch axis
  needs it batched too.
- **`info["applied_action"]` reports what the actuator did,** on every task, and
  `Episode.actions`, `travel` and `reversals` read it. `actuator_held` now records
  it at the defaults too, so `actuate` changes the state even with every field 0.
- **A state carries `sensor_key` and `actuator_held`.** `EnvState` has a
  keyword-only `sensor_key`, which `canonical_reset` stores and a restart keeps,
  so `get_obs(state, params)` takes no key and the same episode key gives the
  same noise to every policy. A restarted state therefore differs from
  `reset_env` at the restart key in this field as well as in `time`. Every task's
  state also holds the actuator's output in `actuator_held`. A state built by
  hand needs neither field unless it has a batch axis, where `vmap` wants both
  batched. `reward_terms` and `compute_reward_terms` take `tripped=None`.
- **The shared PID filters its derivative.** `pid_update` runs
  `Kd s / (1 + T_f s)` with `T_f` one tenth of the derivative time `|Kd / Kp|`,
  and `prev_error` now carries the filtered error. A loop built on `siso_pid`,
  `mimo_pid` or `pid_update` with `Kd` set returns different actions. No shipped
  expert runs one today: the three that use the loop have `Kd = 0`.
- **`ratio` and `win_rate` read the whole episode.** `compare` and `score_policy`
  used to drop the burn-in, half the episode on 12 tasks, so a trip inside it
  cost nothing. `consumption_ratio` reads the whole episode too. These numbers
  move on any task with a costly first reach. `hold`, `score` and the recorded
  rows do not. Use `beats_expert` as the verdict, because the ratio's interquartile
  mean can still trim a trip.
- **`consumption_ratio` reads the quantity itself** on `glass_furnace`,
  `cement_kiln`, `boiler_drum`, `distillation`, `ph_neutralization` and
  `compressor_surge`, where the reward clips it at `c_hold`, so a saving shows.
- **The patrol family's lead engages in trim.** The scripted lead of `patrol`,
  `patrol_range_bearing` and `wake_surf`, which is part of the plant, and
  `formation`'s reference lead now start their TECS on the level trim they spawn
  in, as the A320 tasks' autopilot does (owner, 2026-11-24). They used to start
  on the airliner's trim constants and sink 11 to 22 m in their first seconds.
  The versions keep their number (none shipped); the records are re-recorded.
- **`first_order` has left the capability radar.** It is a sanity fixture, and
  `CAPABILITIES["first_order"]` is now empty.
- **`boiler_drum` is Extra, as solved, and the radar has ten axes.** Its
  classical reference costs nothing on normal days, so it leaves
  `registry.benchmark_specs()` and the headline; its plant, expert and oracle
  stay (`boiler_drum/PHYSICS.md`, Status). An Extra task now carries no
  capability tag: `CAPABILITIES` is empty for `boiler_drum` and `four_tank`
  too, and `"instability"` and `"inverse_response"` are gone from
  `suite.AXES` and `suite.LABELS` until a core task is shown to carry them.
- **Five aircraft tasks are Extra, and the radar has nine axes.** By the owner's
  decisions on the aircraft five-task review (2026-11-24): `patrol` and
  `patrol_range_bearing` as solved, `formation` as several agents (outside the
  charter's one plant, one agent), `plane3d_circle` and `plane3d_figure8` as
  solved with no airliner duty. They leave `registry.benchmark_specs()` and the
  headline, carry no capability tag, and stay registered and usable (each
  package's `PHYSICS.md`, Status). `"multi_agent"`, which only `formation`
  carried, is gone from `suite.AXES` and `suite.LABELS`.
- **The aircraft tasks clip their actions.** On `plane`, `plane3d`, `patrol` and
  `formation` a raw action past `[-1, 1]` now acts as its bound, as it already
  did on every other task; a raw stick of 100 used to ask for 23.6 rad of
  elevator. Every action inside the box reaches the plant as before, so these
  tasks keep their versions, but a policy that sent actions outside the box to
  one of them will not reproduce under the same version. A planner also reads
  a different slope now: half at the bound and zero past it, as on the other
  tasks. Their oracle rows were re-recorded: on `formation`, hold rose 0.2% and
  time in band fell from 0.70 to 0.65 between the old and new code on one
  machine. No oracle seed changed sides against its PID.
- **CasADi, do-mpc and the `[mpc]` extra are gone.** Every oracle now runs on
  JAX, so `pip install target-gym` runs all of them and `make_oracle` no
  longer raises `ImportError`. `[all]` now installs `[render]` only; pip warns
  about, and ignores, an `[mpc]` left in an install command.
- **Removed names, and what replaces them:**
  - `target_gym.experts.CasadiMPC`, `ShrinkingHorizonNLP` and
    `casadi_step_map`, with `IPOPT_MAX_ITER`, `IPOPT_MAX_CPU_TIME`,
    `NLP_TOL`, `NLP_ACCEPTABLE_TOL` and `NLP_MAX_ITER`: `NewtonMPC`, a
    box-constrained iterative LQR on the environment's own `step_env`, with
    `window_weights` for a shrinking horizon. Build an oracle with
    `target_gym.make_oracle(name)`.
  - The per-task CasADi classes `FirstOrderCasadiMPC`, `PHCasadiMPC`,
    `UnstableCSTRCasadiMPC`, `ReactorCasadiMPC`, `HVACCasadiMPC` and
    `GlassFurnaceCasadiMPC`, the step maps `cstr_step_map` and
    `four_tank_step_map`, the pH plant's `q2_forecast`, and the unstable
    CSTR's `MPC_TVP`, `MPC_ERROR_SCALE`, `MPC_MOVE_WEIGHT`,
    `MPC_PNR_MARGIN_K`, `FALLBACK_STEP_BOUND_K`, `one_step_linearisation`
    and `terminal_weight`: the planners' stages (`ph_stage`, `reactor_stage`,
    `unstable_cstr_stage`) and each task's `make_*_mpc` factory.
  - The compressor's `stage_openings`, `MPC_STATES`, `MPC_IPOPT_WARM_START`
    and `MPC_SOLVE_BUDGET_S`, and since its oracle moved to the shared solver
    (below) also `CompressorSurgeMPC`, `preview`, `mpc_step`, `soft_min`,
    `surge_penalty`, the `MPC_*` constants and `compressor_surge.experts_ipm`:
    `target_gym.oracles` (the solver is `target_gym.oracles.ipm`).
- **Recorded results changed.** The eight oracles on `NewtonMPC` plan on the
  plant itself, so their returns moved; over the ten seeds each matched or
  beat its 0.7.0 record. The compressor's keeps its NLP
  and matches its 0.7.0 records. The reactor and the HVAC now
  declare their noise (`demand_sigma`, `T_out_noise_std`), which their
  planners zero.
- **Five oracles are rebuilt on the shared solver, so their oracle rows
  changed.** cstr, first_order, four_tank, unstable_cstr and compressor_surge
  now follow the oracle rule (docs/proposals/oracle-audit.md): they plan the
  episode reward on the plant with its noise zeroed, over the horizon the
  horizon protocol measured (`data/oracle_horizons/`), with a rate-limited
  actuator's ramp added on the compressor, solving once every
  T_c and holding the move, a cold solve from every planned state at the
  measured one; clips and reward kinks are rewritten exactly,
  trips are hard limits planned inside the line by the planner's error on
  them, and the compressor's commands stay within their actuators' reach
  over the step, with the corner inside it smoothed at the widths in
  `data/oracle_widths/`. A tie-break too small to resolve picks one plan where
  the reward leaves moves undetermined. Each oracle beats its expert on every
  recorded seed, a records check. One solver
  (`target_gym.oracles`) runs them to convergence, and each record's oracle
  part sums its certificates (`solver_max_error`, `solver_max_violation`,
  `solver_max_replay_gap`, `solver_max_output_gap`, `solver_replay_trips`,
  `solver_guard_flags`). Their expert rows did not change.
- **These five oracles read no expert code or gains.** The unstable CSTR's is
  no longer guided by the cascade PID, and the compressor's no longer hands a
  failed solve to the pair: a warm solve that fails or hits the cap is solved
  again cold, and one that still fails applies the last plan's next move.
  Their `make_*_mpc(env, params)` take no keyword arguments, and the unstable
  CSTR's `MPC_HORIZON`, `MPC_PNR_ROUNDING_K`, `MPC_PNR_PENALTY` and
  `unstable_cstr_stage` are gone.
- **Six more oracles moved to the shared solver, so their oracle rows
  changed.** hvac, battery, boiler_drum, wind_turbine, glass_furnace and
  cement_kiln follow the same rule as the five above. The battery's
  feedforward of the dispatch level and the wind turbine's one-step feedback
  law are gone, since an oracle now plans the episode's reward. Their
  `make_*_mpc(env, params)` take no keyword arguments, and
  `ScheduleFeedforward`, `BoilerDrumGradientMPC`, `WindTurbineNewtonPI` and
  `make_wind_turbine_gradient_mpc` are gone, with the wind turbine's version-1
  oracle. Their expert rows did not change. The reactor keeps its planner for
  now, since it cannot meet the horizon protocol. The glass furnace's protocol
  gives one move per 15 minutes, too slow to answer a 25-minute reversal, so
  its oracle scores about 2 times worse than the old one, though it still beats
  the expert about 2 to 1. The wind
  turbine's oracle beats the old one on nine of its ten seeds, and on seed 9
  falls to -0.064 against -0.0071, just ahead of the expert.
- **`unstable_cstr` is version 3.** Its floor `rho_floor_tracking` is
  re-derived from the new oracle's hold, which is tighter than the old
  floor.
- **The expert has one form, used like the environment.**
  `memory = expert.reset()` at each episode start, then
  `action, memory = expert.step(memory, obs)`, in a Python loop or under
  `jit`, `vmap` and `lax.scan`; for a batch, `expert.reset(n)` and
  `jax.vmap(expert.step)`. `make_expert(name).host()`, `.batched()`, `.act()`
  and `.init_state` still work and warn, and go in a later minor release. A
  loop that called `pid = tg.make_expert(name).host()` and `pid(obs)` now
  carries the memory as it carries `state`. `make_expert` returns an
  `Expert` rather than the `Controller` it wraps.
- **`score_policy` takes the policy itself:** `score_policy(name, policy)`,
  with `policy(obs) -> action`. A policy with a `reset()` method is reset
  before each episode. The 0.7.0 factory, `score_policy(name, make_policy)`,
  still works and warns.

- **Plants and task definitions changed, so 0.7.0 results do not carry over.** The
  sources, and which figures are ours, are in each task's `PHYSICS.md`.
  - `distillation`: tray hydraulics with `tau_L = 0.063 min`, wider flow limits (`L`
    2.20 to 3.40, `V` 2.70 to 3.90), and corrected RGA, condition number and
    stiffness figures. A task definition change: results before this do not carry
    over.
  - **`cstr`:** the analyser reports `C_a` 1 min late, and unmeasured
    feed-temperature and feed-concentration steps arrive after the settle. The
    target band narrows to (0.87, 0.90) mol/L. The plant has no trip, and the docs
    no longer say it does. **`four_tank`:** unmeasured flow steps on the lower tanks
    arrive after the settle. The plant constants are labelled as PC-gym's, not the
    Johansson rig's.
  - Expert gains are stored by noise level: `make_expert(name,
    sensor_noise_scale=level)` takes the gains tuned at that level, and a level with
    no stored gains raises. `gain()` raises on a missing key instead of using its
    default. `target_gym.identification` gains single-run bump tests for tuning on
    noisy, late readings (`Plant.bump`, `single_run`, `noise_tune`).
  - `ph_neutralization`: the pH probe has a 10 s lag and 10 s of dead time.
  - `unstable_cstr`: `T` reads through a 10 s thermowell, the coolant passes a 2 s,
    8 %/s valve, targets ramp at 1/30 mol/L per minute, and the jacket is labelled
    synthetic.
  - `battery` is rebuilt: a 4 h regulation window, 2880 steps, with a 7-entry
    observation and cycle-depth wear. `reactor` is rebuilt: a steam generator, a
    100-50-100 day at 30 s steps, 1440 steps, a 6-entry observation, and Tavg as the
    tracked output. Recorded numbers for both no longer apply.
  - `wind_turbine`: the NREL 5 MW power coefficient now comes from ROSCO's published
    table. Generator torque is rate limited, the power target moves every 25 s,
    overspeed above 1.10 x rated is charged, and fatigue charges pitch travel.
  - `compressor_surge`: setpoints ramp over 10 s, each episode has a hidden surge
    line up to 5 % right of the map's, and valve travel is charged as a new `wear`
    reward term.
  - `boiler_drum`: fuel and feedwater now have rate limits and lags, and steam flow
    follows drum pressure at a hidden turbine valve; `obs[3]` and `obs[4]` report
    actuator positions. `glass_furnace`: fuel slews at 1/1800 of its span per
    second; reset sits on the settled orbit; the observation gains `pull` at index
    5, from 5 channels to 6; the gas's heating value is a hidden disturbance.
    Removed params: `initial_T_melt_offset`, `initial_T_work_offset`,
    `initial_T_regen_hot`, `initial_T_regen_cold`, `initial_m_batch`. New:
    `lhv_noise_std`, `initial_T_meas_offset`. `hvac`: `solar_peak` falls from 350 to
    175 W/m2, a heating season's mean, so the building needs heat.
  - Aircraft policies, experts and oracles now send 1 Hz bank and pitch demands. A
    fixed inner loop in the plant flies the surfaces, so a policy no longer touches
    them.
  - Aircraft trip on load factor, EAS, Mach and bank, and the wing's lift stops at a
    buffet line.
  - Turbulence reaches the bank through a rolling gust. The engine has a 1.7 s lag,
    from 14 CFR 33.73(b)'s 5 s from idle to 95%, and 5% idle. A reset aircraft
    engages in trim.
  - The plane family's airspeed demand is 290 kt CAS then M 0.78: target_speed is
    replaced by target_cas and target_mach.
  - plane3d_figure8 is about 35 km across its half-width, and its episode is 1000
    steps.
  - **`cement_kiln` steps calcination exactly, which changes the task.** The 30 s
    explicit step was far past what RK4 can follow, so a fraction's error grew up to
    231 times a step behind a clip at 1, the reaction's heat came from RK4's stage
    rates (about 13 times the carbonate in a hot zone), and discharge free lime ran
    up to 0.47 of `e_floor` off the model's own equations. Numbers recorded on
    earlier versions do not carry over. `calcination_step` and `advance` are the new
    step. `compute_velocity` remains the model's equations, and an integrator run
    over it alone is no longer the env's step. Over the ten test seeds the kiln's
    oracle goes from 234 failed solves of 7000 to none, its mean return from -406 to
    -29, and it beats the expert on every seed, by at least 65 times.
  - Renamed patrol_bearing_only to patrol_range_bearing, and PlanePatrolBearingOnly
    to PlanePatrolRangeBearing: the task measures range, so it is not bearings-only.
    tg.make on the old name raises a KeyError naming the new one.
  - patrol, patrol_range_bearing and formation: a follower meets the lead's gust a
    slot distance later, and what its offset leaves unshared is its own draw, so
    turbulence no longer cancels in the slot error. Each wing has its own rolling
    gust.
  - These tasks trip on the aircraft envelope: load factor, EAS, Mach and bank.
  - min_separation is 40 m, over the wingspan, from 25 m.
  - The lead's route turns at up to +-0.03 rad/s, from 0.003, about 30 deg of bank.
  - The patrols' scripted lead is the 3D heading expert on the speed schedule, and
    every aircraft spawns on that schedule. The formation expert's lead flies it
    too.
  - Upgrade note: replace the old task and class names. The `-v4` stamps moved with
    the task, and old recorded rows carry the new name.
  - The hold is now the same steps for every controller: each task has a fixed lead
    before a target change, replacing a window searched per run. `hvac`'s is 18
    steps. `running_cost` is now `w * c / c_hold`, so a saving below `c_hold` pays.
    The running term adds about `w` per step on `glass_furnace`, `cement_kiln`,
    `boiler_drum`, `distillation`, `ph_neutralization` and `compressor_surge`, which
    compresses `seed_scores` there. New: `reward.excess_cost`, for activity charged
    past a dead band. `ceiling("reactor")` is per control step, $0.0958.
    `wind_turbine`'s resolution is 1.7 kW, a class 0.1S meter at 5 MW. `cstr` and
    `unstable_cstr` floors move to 5e-4 mol/L and `distillation`'s to 4e-4, the
    analysers' scatter, so tracking costs there fall by 25 and 16 times.
    `FIXED_SETTLE`: `reactor` 20, `wind_turbine` 48. New:
    `target_gym.null_policies`, policies that do no real control, for reference
    rows; `records.load("credibility")`, each task's record. `SPEC_BAND` altitude is
    +-65 ft, from the RVSM rule, on `plane`, `plane_energy`, `plane_sine` and the 3D
    tasks. `glass_furnace` has a vendor's figure, marked secondary, and `reactor`'s
    band is labelled ours until its source is re-opened.
  - **`first_order`, `cstr`, `four_tank`, `ph_neutralization`, `distillation`,
    `unstable_cstr`, `compressor_surge`:** the experts are retuned on the new plants
    by fixed recipes from single-run bump tests, and gains are stored at noise
    levels 0.5, 1 and 2.
  - **`distillation`:** the episode doubles to 400 steps, a task change, so results
    before this do not carry over. The expert runs a tight tray-temperature loop
    with a ramped setpoint under two composition loops gated on the analysers'
    updates.
  - **`compressor_surge`:** the control line is 0.10, with the override at 0.05, and
    the anti-surge gain is capped at 1.
  - **`unstable_cstr`:** the inner loop's gains come from the datasheet, and
    `PNR_LINE` is refit.
  - The expert guards on `unstable_cstr` and `compressor_surge` report and no longer
    refuse gains.
  - patrol, patrol_range_bearing and formation: a follower flies in the lead's wake,
    a horseshoe vortex with Burnham's core that takes the lead's lift, lies on its
    past track and sinks. It reaches the follower as lift, side force and rolling
    moment, and the drag saving of the sweet spot follows from the upwash.
    wake_strength=0 turns it off.
  - `scripts/pjm_regulation_score.py` computes PJM's regulation performance score on
    the `battery` expert.
  - Check 2's credibility records now say what kind of number each figure is, and
    carry more of them: `battery`, `boiler_drum`, `plane3d_figure8`,
    `unstable_cstr`, `wind_turbine` and the patrol family. Eight tasks with no
    published figure carry a written exception.
  - `battery`: cycle wear is counted by rainflow, with a stack of open turns in the
    state, so a swing no longer restarts a half-cycle. Recorded numbers for
    `battery` no longer apply. The `reactor` oracle moves to the shared solver.
    Oracle horizons are rerun under a new rule: a fit failing V1 alone at a fit of
    at least 95 % counts toward P, so `hvac`, `wind_turbine`, `compressor_surge` and
    `distillation` change.
  - **`hvac`:** the expert is an outdoor reset with indoor feedback, as a hot-water
    system in a dwelling runs, in place of ASHRAE Guideline 36's zone loop. Optimal
    start stays.
  - **`wind_turbine`:** the pitch PI uses Jonkman's gain schedule on the ROSCO
    surface, held on the region-3 curve.
  - **`battery`:** the expert is retuned on the rebuilt plant, and its integral no
    longer acts under the state-of-charge guard.
  - **`boiler_drum`:** the expert is retuned on the rate-limited plant. The level
    trim's own limit is gone, and its integral stops at the feedwater's limits.
  - **`glass_furnace`:** the crown PI is retuned on the slew-limited plant, with a
    filter on the reading. `Kp` falls from 12 to 0.3.
  - **`reactor`:** the stale relay gains leave the store. The rod program is
    unchanged.
  - Gains for all six are stored at noise levels 0.5, 1 and 2.
  - `scripts/tune_pid.py` no longer tunes `glass_furnace` or `reactor`.
  - `plane`, `plane_sine` and `plane_energy`: the oracles move to the shared solver.
    Recorded oracle numbers for these tasks no longer apply. Oracle horizons for all
    ten aircraft tasks are new.
- **`reactor`'s restart and its dispatch (the re-record pass, step 2).** Upgrade
  notes:
  - The observation grows from 11 to 13 channels: obs 11 is the day's ramp rate (%
    of rated load a minute) and obs 12 its minimum load. The first 11 are unchanged.
  - After a trip the plant restarts at 15 % of rated power and the turbine reloads
    at 15 %/h to 50 % and 3 %/h above, until it meets the plan. Obs 3 shows the
    reloading turbine's load, and the plan it does not take is charged in tracking.
    New params: `restart_load`, `reload_knee`, `reload_fast_rate`, `reload_rate`.
    `target_n` and `T_ref` left `Reactor.OUTSIDE_WORLD`.
  - A hot standby's lump falls from 15 h to 6 h (`standby_steps` 1800 to 720), and
    its xenon decays over 6 h: a standby trip costs $480,000, not $1.2 M.
  - The expert reads each day's dispatch, with the day's own rate and minimum, and
    feeds forward only the load the turbine takes. Its edf_daily, edf_short_hold and
    baseload windows are unchanged; its Krsko and fast_return windows no longer trip.
  - Windows are unchanged up to their first trip. Recorded reactor numbers no longer
    apply.

### Changed

- **hvac steps its two slow nodes exactly.** With the supply, the weather and
  the gains held over a step the network is linear, so the plant now takes the
  exponential step `exp_1` (`integration.exponential_step`, with the plant's
  own closed form for its 2 by 2 network) in place of `rk4_2`. At the shipped
  15 min step the two agree to rounding (4e-11 of the cost in float64); the
  exact step stays exact at any length. `BuildingHVAC(integration_method=
  "rk4_2")` is the old behaviour.

- Before moving to the shared solver (above), the compressor's oracle solved
  the NLP of its CasADi build, term for term, with IPOPT's algorithm written
  in JAX, which became `target_gym.oracles.ipm`: the filter line search with second-order corrections, the inertia correction,
  IPOPT's scaling, the monotone barrier for a cold start and the adaptive one
  for a warm start, and a Riccati solve of each Newton step. Over the ten
  recorded seeds it reproduces the 0.7.0 records (return per episode, both
  rows from the records):

  | seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | CasADi, 0.7.0 | -358789.6 | -11401.9 | -2561.1 | -113283.7 | -428861.7 | -53658.0 | -50346.9 | -118980.9 | -50751.5 | -38266.4 |
  | JAX | -358813.0 | -11405.2 | -2556.0 | -113286.2 | -428863.3 | -53657.2 | -50356.8 | -118981.8 | -50749.8 | -38266.6 |

  with no trip, one solve in 12,000 handed to the PID and 5.8 iterations a
  solve, as against IPOPT's 6.8.

### Added

- `integrate_dynamics(..., method="exp_N")`: the exponential Rosenbrock-Euler
  step, exact where the field is affine in the state, with an optional
  `drift` for a caller that knows its Jacobian's structure. `integration.
  STEPPERS` maps a name to a step, so `"<name>_<N>"` takes N of a stepper a
  caller registers.
- `target_gym.tables.smooth_table(grids, values, point)`: a table read with a
  continuous gradient in one or more dimensions, through the table's nodes, so
  a plant and the planner that models it can read one copy. No plant reads it
  yet.
- `utils.ou_decay(theta, dt)`, `exp(-theta dt)`.
- `tests/test_reference_solve.py` (medium tier): each plant's cost at its
  integration setting against SciPy's LSODA at 1e-10 on the plant's own field,
  held to 0.1 %.
- `scripts/trips_inside_a_step.py`: counts limits crossed and recovered inside
  one control step, on the null-policy gate's runs.
- `target_gym.scoring_runs`: a task scored on its stream pinned to each
  scenario, from the reset, over a protocol's days, with twin scenarios folded
  and a stop rule for seeds set before results. The reactor's protocol (owner,
  2026-11-24): 7 days, baseload, edf_daily, fast_return and krsko_slow, 10 seeds
  and 10 more where a scenario's room interval contains 1.
- `tg.make_stream(name)`: the task as a continuing plant, the form an
  average-reward algorithm trains on. It never ends, its scenarios take turns
  by their weights, and the reset key fixes its world.
  `tg.make_gymnasium(name, stream=True)` gives it behind the Gymnasium API.
  See [Continuing tasks](docs/continuing-tasks.md).
- **Sensor noise core.** A task declares `readings` of two kinds:
  `FieldReading`, on a measured copy of the state before `get_obs`, and
  `ChannelReading`, on its output. Each has a sigma, optional rounding and an
  optional update interval, over which a slow instrument holds its noise while
  its value stays current. `@measured_obs` on `get_obs` turns them on.
- **Actuator dynamics.** `actuator_rate` and `actuator_lag` limit how the output
  follows the command, as one number or one per action, and a task's
  `initial_action(state, params)` starts its actuator where the plant is. They
  default to 0, and each plant sets its own.
- **Opt-in actuator defects.** `actuator_dead_band`, `actuator_stiction` and
  `action_noise`, default 0, as fractions of the action's span, in a shared
  stage (`base.actuate`) on He et al.'s two-band stiction model.
- `experts.pid.filtered_derivative`, for a task's own derivative loop.
- **A `py.typed` marker** (PEP 561), so mypy and pyright check calls into
  TargetGym against its annotations.
- **What an owner asks, beside the ratio.** `score_policy` and `compare` now
  report `beats_expert`, `expert_trips` and `policy_trips`, and each side's
  actuator `travel` and `reversals`. `score_policy` also reports each side's
  `off_spec` share of the hold, against `scoring.spec_band`, and `s_max`, the
  most of the score a task's best known hold allows. `Episode` carries `actions`
  as fractions of their span, and `eval.run_episode` takes `record`. Most bands are
  a rule of ten floors for now, not a plant's figure.
- **Protocol rows record the expert on 10 seeds** from the next re-record, as
  `pid_seeds`, because 3 seeds miss the `ph_neutralization` expert's cycling on
  seeds 3 to 5. Oracles stay on 3.
- `score_policy`, `run_suite` and `env.save_video` take the expert as it is,
  as in `tg.score_policy("cstr", tg.make_expert("cstr"))`.
- Python 3.14. gymnax's floor is now 1.0.1, its first release that installs
  on 3.14, where it needs JAX 0.8.1 or later.

- Each release now has a GitHub Release, with its changelog entry as notes and
  the wheel and sdist PyPI received.
- **`scoring.seed_scores` gives one score per training seed**, for a test across
  trained agents such as AdaStop: the mean over episodes of
  `clip(log10(max(b, c) / max(x, c)), -3, +3)`, on costs per step over the whole
  episode with no burn-in. With `trips` it also returns the trip rate, which the
  clip hides.
- **`record_result(..., expert_based=True)` stamps `expert_fingerprint`, and
  `is_current` checks it**, so retuning an expert marks the runs that used it
  stale. A tabula-rasa run stays current through a retune, and records without
  the field stay valid.

### Fixed

- **Four disturbances decayed faster than their stated rate.** hvac's weather,
  the pH buffer flow, the kiln's raw-meal feed and the reactor's load wobble
  kept `1 - theta dt` of a deviation per step, an Euler step that forgets
  `theta dt / 2` faster than `theta` says (1.0 %, 0.5 %, 1.2 % and 0.8 %) and
  changes with the step. They now keep `exp(-theta dt)` (`utils.ou_decay`),
  and so do the forecasts of hvac's expert and the oracles' models of the
  four. The stationary spread is unchanged. The same draws give a slightly
  different path: on one noisy 300-step run the kiln's cost moved by 0.2 %,
  the reactor's by 7e-6, hvac's by 2e-7, and pH's not at all.
- `cement_kiln.env.compute_next_state` took `rk4_2` when no setting was given,
  while the registered plant runs `rk4_1`. Its default is now the plant's.

- `make_gymnasium` environments and `save_video` compile the task's step once.
  They called it as plain Python, where a task's sub-step loops are compiled
  again on every step and JAX keeps each program: 14 of the 25 tasks grew
  with every step, the reactor by 22 to 50 MB, until the process ran out of
  memory. `env.step` was never affected. Values agree with the uncompiled
  step to float32 rounding.
- **`score_policy` raised `KeyError: 'tracking'` on the tasks scored on their
  job** (battery, boiler_drum, compressor_surge, distillation, hvac,
  ph_neutralization, wind_turbine). It now returns their cost ratio, and the
  numbers read against a tracking hold (`score`, `headroom`, `room_left`, the
  holds, the settling ratio, `s_max`) are NaN there. `headroom` is NaN, not 0,
  for an unknown ceiling.
- **A seed where neither side cost anything counted against the policy.** The
  ratio floored only the policy's cost, so 0 over 0 read as 0; both are floored
  and it reads as 1.
- **On a step that tripped, an episode's reward terms were the restarted
  plant's**, with no failure charge, while its cost held the trip. Every
  environment now reports the step's terms in `info["reward_terms"]`, on the
  state the reward was computed on, and `run_policy` reads them. Rewards,
  observations and states are unchanged.
- **The aircraft's air above the tropopause was not the standard atmosphere.**
  Density kept the troposphere's lapse above 11 000 m (2.9 % high at 12 000 m,
  0.8 % at FL370), and the airspeed schedule held the tropopause's pressure
  above it (17 % high at 12 000 m, 4.5 % at FL370), so a Mach 0.8 cruise at
  12 000 m read 136 m/s of CAS where the tables give 126. One
  `plane.dynamics.standard_atmosphere` now serves density, speed of sound, the
  schedule, the CAS reading and the engine's lag. Below 11 000 m density moves
  by a part in 100 000, from the pressure exponent's last figure.
- **Four disturbances were wider than their stated spread.** hvac's weather,
  the pH buffer flow, the kiln's raw-meal feed and the reactor's load wobble
  took an Euler step whose stationary deviation is `1 / sqrt(1 - theta dt / 2)`
  times the parameter: 0.5 %, 0.25 %, 0.6 % and 0.4 % too wide. The innovation is
  now `std * sqrt(1 - decay ** 2)` (`utils.stationary_innovation`), and the
  decay per step, which the oracles and hvac's forecast model, is unchanged.
- **A reading's `interval` was counted in sub-steps on a plant whose step holds
  several** (the reactor, 6): its noise would have been held 6 times too long.
  No shipped reading was affected; the interval now counts control steps.
- **`plane3d_heading` gave the same heading at every clearance to a caller that
  kept one key** (the video writer, the planners' models). Each clearance is now
  drawn from the key and the step. Scored runs draw other headings from the same
  range; the version stays v9, which no release has shipped.
- **The discount table in `docs/rl-protocol.md` had three stale rows.** `four_tank`
  runs 1200 steps, not 500, and `cstr` and `first_order` 150, not 100, so their
  `gamma` is 0.99917, 0.99333 and 0.99333. A test now reads the table against
  each task's params, and the page says drivers compute `gamma` from them.
- **The docs said `b / x` covers the whole scored episode.** It starts at the
  task's burn-in, up to half the episode, so the first reach and early trips are
  not in it. The behaviour is unchanged, and `scoring.py` and
  `docs/rl-protocol.md` now say so.
- **`gymnasium.utils.env_checker.check_env` passes on every task.** It failed on
  the ten tasks with an array in their state, because `info["last_state"]` was
  a state dataclass and Gymnasium compares info values with `==`. Through
  `make_gymnasium`, `info["last_state"]` is now a plain dict of NumPy arrays.
- **`GymnasiumEnv` accepts scalar action bounds**, which gymnax allows. It raised
  a `ValueError` on `spaces.Box(-1.0, 1.0, (n,))`.
- **`env.state_space()` works on every task.** It raised an `AttributeError` on
  the 2D and 3D aircraft and returned a one-dimensional placeholder on patrol and
  formation.

### Removed

- **`target_gym.interpolator`, `target_gym.runners.utils`, and
  `target_gym.utils.run_n_steps` and `compute_episode_returns_vectorized`.**
  Nothing in the package called them, and they passed one key to the reset and
  to every step, so a plant's noise was a single repeated draw. Use
  `target_gym.benchmark.run_policy` or `target_gym.eval.run_episode`.

## [0.7.0] - 2026-11-02

Grouped by what it changes for a user rather than by commit.

### Upgrading from 0.6.1

A minor release, because these changes break code written for 0.6.1:

- **Install the extras you use.** CasADi and do-mpc moved to the `[mpc]`
  extra, and pygame and moviepy to `[render]`. `pip install 'target-gym[all]'`
  installs what 0.6.1 did. Without `[mpc]`, `make_oracle` on the nine CasADi
  tasks raises an `ImportError` that names the extra.
- **NumPy 2 is required:** the floors are now numpy 2.0, scipy 1.13,
  pandas 2.2.2 and matplotlib 3.8.4. Under numpy 1 the HVAC expert's clock
  ran in float64 and its warm-up decision differed from the recorded
  episodes. JAX stays open from 0.6.2 to the newest release gymnax allows,
  and both ends are tested.
- **Start from `target_gym.make(name)`**, which returns the environment and
  its scored parameters. `env.default_params` is now that scored
  configuration on every task, so code that relied on the old defaults
  (episode lengths, schedules, disturbances) should pass its own `params`.
- **Returns from 0.6.1 are not comparable.** Every reward is now a
  floor-normalised cost (reward version 2), every task's version went up
  (`<name>-vN`), the experts copy field practice, and rollouts draw a fresh
  key every step. The 0.6 reward is still built with `reward_version=1`, and
  its baselines are in `src/target_gym/data/baseline_returns_v1.json`.
- **Removed names, and what replaces them:**
  - `PlanePatrolMARL` and `PatrolMARLParams`: the multi-agent task is now
    `formation`, through `FormationMARL`.
  - `CSTRCasadiMPC`, `FourTankCasadiMPC`, and the per-task MPC factories that
    `target_gym.experts` re-exported: use `target_gym.make_oracle(name)`.
  - The comparison helpers in `target_gym.utils` (`save_comparison_gif`,
    `save_comparison_figure`, `load_or_run_mpc_episode`,
    `load_or_build_interpolator`, `run_episode_headless`,
    `run_episode_headless_with_state`, `plot_curve`,
    `plot_features_from_trajectory`): `target_gym.runners.runners` draws the
    comparisons.
  - `plane.env_jax.run_timesteps`: use `env.step` in a loop or `lax.scan`.
- **Deprecated, still working with a warning:** `env.make_mpc` (use
  `target_gym.make_oracle(name)`) and `GymnasiumPlane` (use
  `target_gym.make_gymnasium("plane")`).
- **Recorded data moved** to one file per task under
  `target_gym/data/<kind>/<task>.json`. Read it through
  `target_gym.records.load(kind)` rather than by path.

### Added

- **Versioned documentation.** The site keeps one version per release
  (`0.7` onwards), opens on the latest, and has `dev` for `main`, with a
  banner saying so and how to install it. Links into the site from before
  0.7.0 redirect to the same page of the latest release.

- **A release workflow that checks the package users install**
  (`.github/workflows/release.yml`), started by hand with the version. It
  publishes nothing until the version's CHANGELOG entry is on main, the large
  tests and the records are green on that commit, and the built wheel,
  installed outside the repository on Python 3.11 and 3.13, runs the README's
  and the docs' examples, the quickstart notebook, a scored expert episode on
  every task (matching its recorded return) and each extra on its own
  (`.github/workflows/package.yml`, which also runs on pull requests that
  change the packaging). It tags the release, publishes by PyPI trusted
  publishing from the protected `pypi` environment, and installs the release
  back from PyPI to check it. It replaces `publish.yml`, which uploaded
  whatever a GitHub release built, with a stored token.

- **One way in by registry name.** `env, params = target_gym.make(name)`
  returns the environment and its scored parameters, in the shape of
  `gymnax.make`. `make_expert(name)` returns the shipped PID as a pure
  controller, so the caller picks its form: `.host()` for a NumPy loop, as the
  baselines are scored, or `.batched()` for `jit`, `vmap` and GPU.
  `make_oracle(name)` builds the full-state MPC as the records build it,
  `make_gymnasium(name)` wraps any task for Gymnasium, `list_envs()` lists the
  tasks and `score_policy` is `scoring.score_policy`. `env.make_pid()`,
  `env.expert_policy`, `GymnasiumPlane` and `gym_wrapper_factory` still work
  and warn. `wrapper.GymnasiumEnv` takes an environment instance.
- **`target_gym.scoring`, which replaces NEA.** A policy is scored against the
  expert on three numbers: `b / x`, how many times cheaper it is over the
  episode, with the share of seeds it wins; `S = log(b / x) / log(b / c)`, where
  it sits between the expert (0) and the ceiling (1) while holding; and
  `H = log10(b / c)`, the decades of room the task leaves. The ceiling is every
  tracked quantity within its instrument's resolution. `score_policy(name,
  make_policy)` runs a policy and the expert on the same seeds. NEA, the linear
  share of the gap from the PID to the oracle's best hold, put almost any
  working policy above 0.99 on 19 of 24 tasks, so `eval.nea` and the `nea`
  and `abs_gap` entries of `eval.evaluate` are gone. The hold is now scored
  after a settle fixed per plant (`eval.fixed_settle`), the same window for
  every controller. The design is in `docs/proposals/scoring-and-experts.md`.
- **A capability profile, `target_gym.suite`.** Every task is tagged with the
  difficulties its physics poses (instability, delay, coupling, a hidden
  state and nine more), and `run_suite(make_policy)` averages a policy's
  scores per capability into two radars, hold and reach, with the expert as
  the 0.5 ring and the ceiling or the best known as the edge.
  `docs/capability-profile.md` says how to read them and why each task has
  its tags.
- **Scores for the moves.** `transient_ratio` now counts the approach from the
  reset as a move, so `first_order` and `cstr`, which have no other, are no
  longer NaN, and it is paired per seed with an interval and a win rate.
  `settling_ratio` compares the steps until the tracking cost settles within
  the plant's band (`scoring.settle_band`), and `score_policy` adds the
  oracle's recorded ratios as the best known. `eval.evaluate` records
  `move_cost` and `settling_time`.
- **`target_gym.experts.reset_where_done`**, the jitted form of `pid.reset()`:
  inside `lax.scan` it puts a carried PID state back to its initial value
  where an episode ended, for one environment or a batch. Without it, a loop
  over an auto-resetting `env.step` had to clear the memory by hand, or each
  episode started with the last one's integral. `docs/using-the-pids.md` now
  says which form of the PID to use in which loop and who holds its memory,
  and warns that `env.expert_policy(obs)` with one argument has none.
- **A Baseline results page** (`docs/baseline-results.md`), first under
  "Beating the baselines": the PID's and MPC's protocol scores (gain and NEA)
  and episode returns for every environment, in two tables grouped by family.
  It is generated from the recorded data by `scripts/generate_baseline_table.py`,
  which CI checks, so the protocol headline is no longer pasted by hand. The
  tables used to sit at the end of the 1,000-line methodology page, now titled
  "How the baselines work".
- **A benchmark runner** (`target_gym.benchmark`, provisional): one policy
  interface (`reset(key, obs, task)`, `act(carry, obs, t)`) and a runner that
  plays any controller on one task or on every registered task, on episodes
  paired across controllers by their keys, scored by `target_gym.eval`'s
  protocol. It runs the registered task definition by default, and wraps the
  shipped PID / MPC as policies. A study can record named per-step
  quantities beside the reward (`record=`, e.g. the version-1 tracking score)
  and get their per-episode means.

### Changed

- **The quickstart notebook uses the 0.7 API** (`tg.make`, `make_expert`,
  `score_policy`, `make_gymnasium`), describes the version 2 cost, and no
  longer refuses a Colab TPU runtime: gymnax 1.0.1 lifted the `jax<0.7` cap
  that made installing there downgrade JAX.

- **One record file per task.** The recorded returns, protocol rows, hold
  measurements and version stamps moved from one shared file per kind to
  `src/target_gym/data/<kind>/<task>.json` (`env_versions/<task>-vN.json`),
  read and written through the new `target_gym.records`. Re-recording a task
  now changes that task's files only, so two recording pull requests no
  longer conflict. Each new recording notes the CPU it ran on, and the CI
  recorder keeps a row a re-record reproduces within 1 %
  (`records.same`): runners with different CPUs moved plane3d_racetrack's
  PID hold by 0.1 % with no code change. `provenance.load_recorded_baselines`
  and `scoring.recorded` return what they did; `provenance.BASELINES_PATH`
  is now the directory. `pid_gains.json` stays one file for now: its loader
  is hashed into every baseline fingerprint. No recorded number changed.
- **The results page and its charts are built with the docs.** The docs
  build writes `baseline-results.md`, the README chart and the capability
  radars from the records (`docs/hooks.py`), so they are no longer committed
  or drift-checked. The README links the chart on the published site, so it
  shows on PyPI too. The test jobs wait for the `records` job.
- **Every scored episode captures the expert reaching its hold.** The
  expert is the reference a policy is scored against, so its scored hold has
  to be its steady state. `tests/test_episode_length.py` holds every task to
  two checks on the expert, on seeds 100 to 102:
  - every target cycle with scored hold steps lasts at least twice the
    task's settle;
  - the expert's scored hold is at most twice its hold on an episode twice
    as long.

  Lengthened to pass them:
  - `plane_energy-v4`: 1,200 to 1,600 steps, eight treads of 200;
  - `plane3d_heading-v4`: 200 to 300 steps.

  `four_tank` and `distillation` are strict xfails until their expert rework
  lengthens them; the formation-hold experts pass at today's lengths.
  `compressor_surge` skips the
  second check, because its schedule ends at step 1,200 and a longer run only
  adds quiet steps.
- **`env.default_params` is the scored configuration on every task.** An
  environment reset without parameters now runs the task the baselines are
  recorded on: the aircraft over 200 to 1,200 steps instead of 10,000, the
  reactor over 864, and the 3D aircraft with their own floors. What is scored
  did not change, so no version moved. The values live in each environment
  (`default_params`), `spec.make_test_params()` returns them, and
  `EnvSpec.test_params` is gone. `plane_energy` and `plane_sine` get their own
  classes, `PlaneEnergy` and `PlaneSine`, since one `Airplane2D` cannot carry
  three defaults. The params classes keep their own defaults.
- **`env.make_mpc` is deprecated** in favour of `target_gym.make_oracle(name)`,
  which plans on the mean disturbance as the recorded baselines do. The
  environments' own copies of it are gone, so every environment takes it from
  `expert_access.RegistryExperts`, which warns.
- **pygame and moviepy are the `[render]` extra**, imported only when an
  aircraft panel is drawn or a video is written; `[all]` installs every extra.
  `save_video` and `convert_frames_from_gym_to_wandb` moved from
  `target_gym.utils` to `target_gym.video`, and `env.save_video` comes from one
  mixin there (`SavesVideo`) instead of a copy in each environment.
- **patrol declares the code its physics imports** (the 3D aircraft and the
  shared heading PID its lead flies) in `fingerprint_sources`, so an edit to
  them now moves patrol's version stamp and baseline fingerprint.
- **One rollout loop, with a fresh key every step.** `runners.rollout`,
  `runners.rollout_mpc_batch` and `eval.run_episode` now run
  `benchmark.run_policy`, so seed `s` is its one-episode run on `PRNGKey(s)`:
  the episodes reset on one key and take a fresh key at every step, as in
  gymnax and TargetFoundation (`benchmark.episode_keys`). They reused one key
  for the whole episode before, so every recorded baseline and protocol number
  was re-recorded, with the `cstr` and `first_order` PID returns of
  `baseline_returns_v1.json`, which a test reproduces; the episodes differ from
  the reset on. `run_policy`'s own episodes are unchanged, and it now compiles
  its step once per process. The examples in the README and the guides take a
  fresh key every step too.
- **`experts.pid.load_gains` and `gain`** are the public names of
  `_load_gains` and `_g`, which a task's experts use to read the tuned gains.
  Every task package now reads the public names, and the private ones are gone.
- **CasADi and do-mpc moved to the `[mpc]` extra.** `pip install target-gym` no
  longer pulls them; `pip install "target-gym[mpc]"` does. The experts and the
  JAX oracles work without them, and a CasADi oracle names the extra when it is
  missing.
- **Importing `target_gym` keeps your matplotlib backend.** The runners and
  the renderers switched every caller to Agg on import; now only the runners'
  command line does, and the renderers draw on an Agg canvas of their own.
- **The aircraft experts are what fixed-wing autopilots fly.** All seven
  aircraft tasks now use TECS for height and speed (`plane/experts_tecs.py`)
  over a PI pitch loop. The 3D tasks add a bank loop damped on roll rate,
  stall prevention, and a course hold (`plane3d_heading`) or L1 path guidance
  with curvature feedforward (circle, racetrack, figure-8), as PX4 and
  ArduPilot do. `scripts/tune_aircraft_guidance.py` tunes them inner loop
  first on training seeds 100-109 and checks them on held-out seeds 200-209,
  never on the scored seeds. On the held-out seeds they hold altitude within
  1.9 m on average on every task, the circle within 1 m, the racetrack within
  2.3 m and the figure-8 within 1.4 m where its lobes are flyable. The
  figure-8 does not observe its curvature, so its expert reads it from where
  it is on the pattern, using the altitude twist. It still cuts the tips of
  the smaller lobes, where stall prevention keeps the airliner too fast to
  turn that tight. The cascades they replace were tuned on the scored seeds,
  and two of them fed roll rate back with the wrong sign: they held 44 m and
  1 rad off on `plane3d_heading` and drifted kilometres on the racetrack and
  figure-8. Every aircraft record is re-recorded.
- **The patrol and formation experts hold a formation slot as flight research
  flew it.** `patrol`, `patrol_bearing_only` and the formation's wingmen fly
  a formation hold over the 3D tasks' autopilot, as in AFIT's and NASA's
  F/A-18 formation-flight trials: the slot error closes along track on speed,
  across it on course and vertically on height, with the lead's motion fed
  forward. No deployed wingman autopilot exists, and the docs say so. The
  bearing-only expert estimates the lead from range and bearings first. The
  formation's lead flies the 3D heading autopilot at a set power, as a
  formation lead does. `scripts/tune_formation_hold.py` tunes them on training
  seeds 100-109 and checks them on held-out seeds 200-209: the followers hold
  3.4 to 5.7 m RMS of the slot against an 8.5 m limit (NASA's 10 ft scaled by
  span), and the formation's lead its altitude within 1.6 m. One formation
  wingman, on seed 208, rejoins late from a high spawn (32.6 m RMS) and is a
  strict expected failure. The pursuit PIDs they replace held 35 to 68 m, and
  the formation's lead 141 m off its altitude. The patrol and formation records
  are re-recorded. The new experts join their slot more slowly than the
  pursuits closed on it, so the three tasks' expert settles are re-measured
  (`scripts/measure_hold.py`): the fixed settle rises from 44 to 84 steps on
  both patrol tasks and from 37 to 45 on the formation, and their protocol
  rows are re-evaluated with it.
- **Seven industrial and energy experts copy field practice.** Each was tuned
  off the scored seeds, by its field's recipe.
  - `hvac` runs ASHRAE Guideline 36's zone heating PI (0.1 per K, 900 s)
    with LBL's optimal start.
  - `reactor` runs Westinghouse rod control on average temperature: the
    NRC's speed program, deadband and power-mismatch channel, in place of a
    flux PID whose maths ran on a 0.5 s step against the 10 s control step.
  - `boiler_drum` keeps three-element control, lambda-tuned from step tests.
  - `glass_furnace` keeps its crown PI, SIMC-tuned. Practice adds an MPC
    over that loop.
  - `compressor_surge` keeps its vendor anti-surge pair, re-searched on the
    training seeds.
  - `battery` is checked against its spec and unchanged.
  - `cement_kiln` runs the published fuzzy rule base of Swain and Subudhi
    (1996), over a SIMC-tuned fuel loop. The rule base moves the
    burning-zone setpoint on free lime and the kiln-speed trend. It acts only
    by steps on a half-hour delay, so it holds 20.1 on the held-out seeds,
    against the PID cascade's 5.09.

  `scripts/tune_industrial_experts.py` tunes on seeds 100-109 and checks on
  200-209. Held-out holds, old to new: `reactor` 22.1 to 4.40, `boiler_drum`
  635 to 142, `compressor_surge` 5.29 to 3.93, `glass_furnace` 0.84 to 0.74
  (within its ceiling), `hvac` 0.0172 to 0.0179. Their records are re-recorded.
  `test_pid_controller_builds_with_finite_gains` becomes
  `test_expert_builds_with_finite_parameters`, since not every expert is a
  PID.
- **The wind turbine's expert is the NREL 5 MW baseline controller**
  (Jonkman et al. 2009, chapter 7). It has a 0.25 Hz speed filter, the
  region 1 to 3 torque table at the dispatched power, and a pitch PI with
  Jonkman's pole-placement gains on this plant's Cp
  (`scripts/wind_turbine_gains.py`). The gains are fixed: the sensitivity's
  best-fit line is flat on this surface, so the gain schedule is 1.
  On the held-out seeds it holds 1.10e-4 against the old PID's 2.81e-5. Its
  filtered-speed torque law lets the power lag the rotor's speed swings. The
  oracle keeps the old PID's pitch constants as its own and is unchanged. The
  wind turbine's records are re-recorded.

- **The four-tank and the column run their practice's loops, and their tasks
  change (v3).** `four_tank`'s expert is the rig's multi-loop PI on the
  crossed pairing through a static decoupler, SIMC-tuned; its loops come
  within 1.3 times the speed the plant's right-half-plane zero allows, and
  reach the 1 mm resolution about 570 s in, so the episode is now 1200 steps
  (500 in v2). `distillation`'s expert is the base layer under a column's
  MPC: the LV-configuration with boilup holding the stage-15 temperature,
  reflux on the distillate and the temperature setpoint on the bottoms. Its
  observation gains that temperature (7 entries, from 6), on column A's
  linear boiling-point curve. The column's tight SIMC settings saturate the
  flows and run it off, so its temperature loop takes SIMC's input-usage
  bound. Both experts replace grid searches on the scored reward. On the
  held-out seeds both hold inside the ceiling of 2: the four-tank 1.33 (from
  22.7) and the column 0.155 (from 391).

- **Four process experts are what practice runs, tuned by SIMC.**
  `scripts/tune_process_experts.py` step-tests each plant on training seeds
  100-109, fits a first-order-plus-delay model and applies the SIMC rules
  (Skogestad and Grimholt 2012), then checks the expert on held-out seeds
  200-209. `cstr` is now a cascade, concentration trimming a temperature loop
  on the coolant, as reactor practice runs it. `ph_neutralization`
  linearises the pH through the titration curve and biases the base valve by
  the target's steady demand. `first_order` is a SIMC PI, and
  `unstable_cstr` keeps its cascade with SIMC gains in place of a search
  over seeds that included the scored ones. On the held-out seeds the
  `first_order`, `cstr` and `ph_neutralization` experts hold within their
  instruments' resolution (pH 0.94 against a ceiling of 1, from 43.6), and
  the unstable CSTR holds 6.0, against 3.2 for the gains it replaces. The four
  tasks are re-recorded. `first_order` and `cstr` change (v3): their episodes
  are 150 steps (100 in v2), twice the 63 and 67 steps their new experts take
  to come within twice the level they hold, as the episode-length rule asks.

- **Shorter docstrings in the core modules** (registry, experts, eval, reward,
  runners, base): they keep the contracts and drop the measurement history,
  and `eval.evaluate` now documents every number it returns.
- **The docs are reorganised and trimmed for users.** The sidebar is now User
  guide, Environments, Results, Background and Contributing, and design drafts
  under `docs/proposals/` are no longer published. `baselines.md` (1,042 lines
  to 233), `reward-shaping.md` (621 to 229), `rl-protocol.md` and
  `rl-baselines.md` keep what a user needs to use and quote the numbers; the
  history they carried is in this file and in git. The hold and transient
  table moved from a hand-pasted block into the generated
  `docs/baseline-results.md`.
- **stable-baselines3, torch and tensorboard left the `dev` group** for an
  opt-in `agent` group (`uv sync --group agent`). They added about 550 MB to
  every development environment and CI job for one PPO smoke test, which now
  skips without them. Gymnasium's own `check_env` on `GymnasiumPlane` takes
  its place in the default suite.
- **The glass furnace's oracle applies the move it plans, plans on the known
  loads, and estimates its model error as a heat rate.** Three changes to its
  CasADi MPC. It applies the plan's input at index `FUEL_DEAD_TIME_STEPS`, the
  first one that reaches the predicted dynamics, and makes it do-mpc's
  previous input; it applied the plan's first input, which the dead time
  keeps out of the prediction and only the move penalty set, a third of the
  way from the previous input to the one that mattered. It takes the pull at
  its AR(1) conditional mean, read from the state, and the pulsed batch
  charge at that pull as time-varying parameters, where it used the nominal
  pull and a continuous charge. And a crown heat-rate disturbance, estimated
  from the one-step prediction error (gain 0.02, clamped at 0.6 K a step,
  never reset within an episode), replaces the setpoint bias, which integrated
  the tracking error, pushed against the plan's anticipation of a trim, wound
  up to -22 K with the fuel at its minimum and was dropped at every trim. The
  plant runs about 0.15 K a step hotter than the reduced model, and the
  estimate settles there. The factory's `bias_gain` and
  `bias_reset_on_setpoint` keywords are replaced by `disturbance_gain`, and
  the horizon doubles to one hour (120 steps), which lets it start
  pre-cooling early enough for a large trim. On the protocol seeds the cost
  falls from 0.300 / 1.783 / 0.326 to 0.168 / 0.845 / 0.167 per step (mean
  0.803 to 0.394, -51%; the same changes at the old 30-minute horizon gave
  0.468), with zero trips and no solver failure, matching the oracle audit's
  measurement (2026-10) to every digit. Over the ten baseline seeds the
  episode cost falls 37-53% on every seed (0.494 to 0.274 per step), with zero
  trips and none of 16 000 solves failed or capped. A solve takes 1.7 to 1.9
  times as long as at 30 minutes. The NEA floor follows the better oracle: its
  long-run hold is 0.061 / 0.077 / 0.088 K per seed (`scripts/measure_hold.py`,
  against 0.192 / 0.175 / 0.228), so `rho_floor = rho_floor_tracking =
  (0.0614 / 1.0)^2`, from 0.0306, and the NEA is 0.813 (0.625 before). `e_floor` is the 1 K
  thermocouple resolution and does not move, nothing behavioural reads
  `rho_floor`, so `glass_furnace-v2` is re-stamped in place. The spec now
  declares `noise_fields=("m_pull_noise_std",)`, which the registry test
  listed as pending; the oracle never rolls the simulator, so this changes
  no number.

- **The CSTR and four-tank oracles plan the rest of the episode.** A new
  shared class, `ShrinkingHorizonNLP` in `experts/mpc.py`, solves one NLP
  with IPOPT over every remaining step, on the environment's own discrete
  step written in CasADi (the same integration method and substeps, in
  float64; a test holds each task's map equal to `step_env`). The cost is the
  version-2 tracking term in floor units, with the steps before the
  protocol's burn-in weighted 1e-3, so the oracle optimises the window the
  protocol scores; the burn-in is read from the hold row by the factory. It
  starts cold from zero, warm-starts from its shifted plan, re-solves every
  step on the CSTR and every 25 on the four-tank, and is capped at 500
  iterations with no wall-clock limit. It replaces `CSTRCasadiMPC` and
  `FourTankCasadiMPC`, which are removed. On the protocol seeds the CSTR's
  gain falls from 0.317 to 9.4e-9 per step (hold 4.2e-5 to 0, reach cost
  611 868 to 609 936) and the four-tank's from 0.0074 to 3.1e-8 (reach cost
  192 414 to 184 765), with zero trips and none of the 360 solves failed,
  matching the oracle audit's probes (2026-10) to every printed digit. The
  old CSTR oracle's move penalty, in raw mol/L, was 1e4 in floor units and
  alone made its 0.317; the old four-tank oracle charged every step alike, and
  on that non-minimum-phase plant even the exact optimum of such a cost leaves
  0.0098 in the scored window. Over the ten baseline seeds the episode cost
  is 5752 per step against the recorded 5803 (CSTR) and 336 against 345
  (four-tank), lower on every seed, with zero trips. Three protocol seeds take
  16 s and 28 s. Both floors are documented minima with `rho_floor` 0, so
  neither moves. `first_order` keeps its `CasadiMPC`.
- **`GradientMPC` has no move penalty any more.** `move_penalty_fn` and the
  last applied action it read are removed. Only the turbine's version-2
  gradient planner set it, and that planner stopped being the oracle when the
  Newton feedback law replaced it; the audit had also found the penalty half
  dead, read when the solve was traced, before any action existed. The
  version-1 turbine planner never had one and is unchanged.
- **The baseline fingerprint covers every gains entry a task reads, and its
  burn-in.** It hashed only the `pid_gains.json` keys starting with the task's
  name. `plane_sine` and `plane_energy` fly a PID baseline on
  `plane_cascaded`, which reached their fingerprints only through the copies
  their oracle reads; a retune of `plane3d_heading` left patrol's records
  looking fresh, and one of `patrol` left `patrol_bearing_only`'s. It now also
  hashes the `tuned_gains_key` entry and any keys in the new
  `EnvSpec.gains_keys`, which `plane_sine` and `plane_energy` set to
  `plane_cascaded` and patrol and `patrol_bearing_only` set to
  `plane3d_heading` (their oracle and the lead fly that autopilot). The field
  feeds the baseline fingerprint only; the version stamp still sees no gains.
  It also hashes the burn-in the protocol scores from (`eval.scored_burn_in`:
  the task's row in `hold_measurements.json`, capped at half the episode),
  which the new CSTR and four-tank oracles plan on. Registry tests check every
  declared key exists and that the fingerprint covers these. Every
  fingerprint moves with this change, and every task is re-recorded.
- **`scripts/tune_pid.py` writes `plane_sine_cascaded` and
  `plane_energy_cascaded` with `plane_cascaded`**, the copies the
  `plane_sine` and `plane_energy` oracles read and a test holds equal to it.
  A retune used to leave that test failing until they were edited by hand.
- **The 3D aircraft oracle decays its step, and the four 3D tasks are
  `-v3` with their floors at the instrument resolutions.** The gradient
  planner's fixed normalised step of 0.05 was also its resolution, and left
  steady offsets (4.1 to 4.5 m of altitude and 14.3 to 15.5 m of path on the
  circle). The step now decays from 0.05 to 0.002 over each solve, over 200
  iterations on all four tasks; the settings sit in a table in
  `plane3d/experts.py`, which is in the four tasks' baseline fingerprint.
  The oracle then held below the 1 m altimeter and 3 m GPS resolutions, so
  the floors were reset to them: altitude 1.44 / 4.06 / 1.39 m to 1 m
  (heading, circle, racetrack), path 8.12 / 6.17 / 14.6 m to 3 m (circle,
  racetrack, figure-8). Those were an earlier oracle's holds, except the
  circle's 8.12 m path floor, which was labelled one but equals 2 x 4.06 m
  (that oracle's recorded hold there was 14.3 m). That changes the reward,
  so `plane3d_heading`, `plane3d_circle`, `plane3d_racetrack` and
  `plane3d_figure8` are `-v3`, and `failure_cost` follows the floors. The
  heading's floors are set in the registry rather than in the
  `PlaneParams3D` defaults, which patrol inherits. Under the earlier floors
  the oracle audit measured the protocol cost falling from 5.05 to 0.380
  (heading), 9.84 to 0.123 (circle) and 2.10 to 0.031 (figure-8) at 200
  iterations, and from 7.04 to 1.49 (racetrack) at 50. Re-measured under the
  `-v3` floors, which weight its objective, it costs 0.726, 1.93, 1.07 and
  0.770 per step with zero trips (the racetrack cost 4.58 at 50 iterations
  on the same seeds, so it moved to 200 too), and `rho_floor =
  rho_floor_tracking` follows its re-measured holds: 0.454, 0.466, 0.487 and
  0.184, from 1.0, 2, 2 and 1. The budget costs compute: 0.9 to 1.3 s per
  step on the four tasks in the recorded protocol rows, about 8 min a seed
  on the figure-8 and 10 on the racetrack, against 0.4 to 0.5 s per step for
  the fixed step in the oracle audit's timings.
- **The 2D aircraft oracle hands its throttle to the PID's airspeed loop
  once it has captured its altitude, and `plane_energy` is `-v3` with its
  altitude floor at its oracle's hold.** The gradient planner never moved its
  throttle after its first plan: on `plane` the command was constant to three
  decimals over every protocol seed's scored window while the airspeed sat 10
  to 27 m/s off cruise. On `plane` and `plane_sine` that planner now flies only
  the capture of the initial altitude offset. Once the aircraft has held within
  3 m for five steps, a second planner takes over: the throttle is the
  cascaded PID's airspeed loop, live in the plant and as a JAX port inside the
  planner's rollout, and the planner optimises the elevator alone, 100
  iterations with a step decaying from 0.05 to 0.002. Past 20 m off, the first
  planner takes back over. The speed-loop planner flown from the first step
  held 4.6x tighter on `plane`'s protocol but captured more slowly: over ten seeds it was worse on 9
  of 10 `plane` seeds and all 10 `plane_sine` seeds, by 4 to 29% per seed
  whatever the start offset (`plane` seed 0, 591 m off: 2.04e6 over its first
  140 steps against 1.75e6). With the handover, protocol cost falls from 3.45
  to 0.516 (`plane`) and from 2.99 to 0.546 (`plane_sine`), with zero trips
  and the reach cost of the shipped planner to within 0.01%, and over ten
  seeds the episode costs 3273 per step against the shipped planner's 3276
  (`plane`) and 1249 against 1251 (`plane_sine`), lower on every seed of
  both. `plane_energy` keeps the planner it had, since neither change moved
  its ladder transients. Its 4.55 m altitude floor was an earlier oracle's
  hold, 3.8x the current one, so it is reset to 1.20 m, the oracle's best
  per-seed hold under the old floor (1.198 m); `failure_cost` follows, and the
  reward changes, so the task is `plane_energy-v3` (511 per step on the
  protocol against the PID's 11 210). `plane`'s floor is the 1 m altimeter
  resolution and `plane_sine`'s 1.26 m is within 1.5x of it, so both stay and
  only `rho_floor = rho_floor_tracking` follows the oracle's holds (0.46 m and
  0.53 m): 0.706 to 0.210 and 1 to 0.176, with 0.963 on `plane_energy`; those
  two are re-stamped in place. The planner now divides its objective by a
  fixed scale per task rather than by `rho_floor_tracking`: while it read the
  reference its holds set, re-measuring moved the holds by up to 19% and the
  value never settled. Each task's oracle reads the PID gains from a key its
  own baseline fingerprint collects (`plane_cascaded`, and copies
  `plane_sine_cascaded` and `plane_energy_cascaded` that a test holds equal to
  it). Over ten seeds the MPC leads the PID on every seed of all three, with
  zero trips.
- **The patrol oracle flies the lead's own autopilot, and the slot floor is
  the GPS resolution (`patrol-v3`, `patrol_bearing_only-v3`).** The MPC slot
  was a 20-step `GradientMPC` started from the PID's rollout, which kept the
  follower within 29-32 m RMS of its slot on the protocol seeds. It now holds
  `PatrolTwinOracle`: the follower flies the lead's heading autopilot on its
  own state, aimed at the slot, so in the slot the shared gust drops out, and
  a 30-step planner adds a residual to that law inside its rollout of
  `step_env`. Under the earlier floors the protocol cost falls from 3.02 to
  0.0316 per step (-99%). That slot floor, 18.6 m, was the old planner's own
  hold, 45x the new oracle's, so it moves to the 3 m relative-GPS
  resolution. The reward changes, so both tasks (they share `PatrolParams`)
  become version 3, and `failure_cost` follows (2.7e5 to 7.6e5 per step).
  Under the new floor the oracle costs 0.0371 per step against the PID's
  265 (NEA 1.000), holds the slot to 0.10-0.12 m and the heading to about
  1.7e-3 rad, and never trips; `rho_floor = rho_floor_tracking` goes from
  1.03 to 0.0363. `patrol_bearing_only` gains an MPC, the same oracle reading
  the true state and labelled a full-state bound, and a hold row, so its
  protocol window now starts after the capture, as `patrol`'s does (its PID
  costs 199 there). The oracle's law hands back its memory with the types it
  was given, so its jitted step compiles once per episode rather than twice
  (about 40 s saved per episode without a persistent compile cache).
- **The wind turbine's oracle is a feedback law.** Generator torque comes
  from four Newton steps through the plant's own model, with the turbulence at
  its mean, so the next step's power meets the target and only the one-step
  wind innovation is left. Pitch comes from the shipped PI on rotor speed,
  with the setpoint at 1.05 x rated and the command slew capped at 0.13 deg
  per step near it, opening to the actuator's rate toward the edges of a
  0.97-1.13 band. It replaces a gradient MPC whose descent left a mean of
  0.9-1.8 kW of power error its own model predicted. Protocol cost falls from
  2.10e-5 to 1.30e-5 $/step (-38%, better on every seed), the 10-seed
  episode cost from 3.56e-5 to 1.38e-5 (MPC ahead on 10 of 10, from 9), at
  about 0.1 ms per step instead of about 0.4 s (plus a one-off JIT compile of
  about 0.4 s per instance). Over seeds 3-199 it never trips and keeps the
  rotor within 0.836-1.178 of rated speed. The NEA floor
  follows its 1454 W best hold: `rho_floor = rho_floor_tracking` goes from
  1.17e-5 to 1.01e-5, and NEA is 0.821 against it (0.365 before). `e_floor`
  (1680 W, an earlier oracle's hold) is within 1.16x of the new hold and
  stays, so the reward is unchanged and `wind_turbine-v2` is re-stamped in
  place. The gradient planner is kept as `make_wind_turbine_gradient_mpc`,
  still the oracle for version-1 params.

- **The boiler, kiln and distillation oracles plan on the mean noise, with
  stronger optimisers.** Their plant noise (steam demand, raw-meal feed, feed
  composition) was not in `noise_fields`, so their planners, which roll the
  simulator with a fixed key, saw the exact noise of protocol seed 0 and a
  wrong path on every other seed. It is declared now, and a registry test
  requires every non-zero noise amplitude to be declared; the glass furnace,
  reactor and HVAC are listed as pending, since their CasADi oracles never
  roll the simulator. With the noise out of the plan, each optimiser got the
  budget the oracle audit measured it needs: the boiler 1280 iterations with
  a step decaying 0.15 to 0.005, distillation 80 iterations decaying 0.08 to
  0.004, the kiln 32 CEM iterations of 96 samples from a 0.1 spread,
  returning the best sample. Protocol cost falls from 23.8 to 4.67 (boiler),
  1.33 to 0.0705 (kiln) and 0.297 to 0.0125 (distillation), with zero trips.
  The NEA floors follow the re-measured holds: kiln 0.468 to 0.00956,
  distillation 0.127 to 8.5e-5, and the boiler up from 1.32 to 1.92, since
  its old value came from the seed-0 foresight. Every `e_floor` stays (the
  boiler's 2.67 mm level floor is within 1.1x of the new 2.45 mm hold), so
  the rewards are unchanged and the three versions are re-stamped in place.

- **The pH oracle reads the buffer flow.** Its CasADi model took the buffer
  flow q2 at its nominal value and left feedback to absorb the drift; it now
  takes q2 as a time-varying parameter, forecast from the state by the env's
  OU mean decay, as it already read the hidden invariants Wa and Wb. Protocol
  cost falls from 3.06 to 0.096 per step (-97%) and the mean hold error from
  0.0146 to 0.0022 pH. The NEA floor follows the better oracle:
  `rho_floor = rho_floor_tracking = (0.0013 / 0.01)^2`, from 0.64. `e_floor`
  is the 0.01 pH electrode resolution and does not move, so the reward is
  unchanged and `ph_neutralization-v2` is re-stamped in place. The spec now
  declares `noise_fields=("q2_noise_std",)`.

- **The battery's oracle is a feedforward of the scheduled dispatch level.**
  It commands the level of the block the next step is scored against, which
  leaves only the dispatch noise: its mean error is 1577 W against the
  closed-form floor of 1596 W, where the gradient MPC it replaces held about
  3.9 kW. Protocol cost falls from 1.115e-3 to 7.82e-4 $/step and NEA rises
  from 0.724 to 0.827 (it cannot reach 1, because the floor leaves out
  degradation). The floor is closed form, so it does not move. Measured in the
  oracle audit; shading the command toward zero to save degradation would
  gain about 0.03%.

- **Each task's oracle lives in its own package.** The MPC-slot controllers
  of the 21 original tasks moved out of `experts/mpc.py` into their packages'
  `experts.py` (for example `target_gym.plane.experts.make_plane_mpc`), as the
  two newest tasks already had it. `experts/mpc.py` keeps the shared
  machinery: `GradientMPC`, `CasadiMPC`, `SamplingMPC`, `plan_params` and the
  objective helpers. An oracle change now re-records only the tasks of its
  package instead of all of them. The move changes no number, and the version
  stamps did not move, since they leave `experts*` files out. Every baseline
  and protocol row was re-recorded because the baseline fingerprints moved.
  `target_gym.experts` no longer re-exports the per-task MPC factories; reach
  them through `EnvSpec.make_mpc`.

- **Every reward is now a floor-normalised cost, and every environment is a
  new version (`-v2`; the reactor `-v3`).** `reward = -(tracking + running +
  failure)`: tracking as `(max(|e| - e_tol, 0) / e_floor) ** p` with
  `e_floor` the achievable hold floor measured or certified under the plant's
  own reference and disturbance (`scripts/measure_hold.py`,
  `scripts/floor_reactor_hold.py`; `data/hold_measurements.json`), running
  cost charged only above the hold-phase consumption `c_hold` -- at weight 1
  on the dimensionless plants, at the owner's prices on the reactor, the
  battery and the wind turbine (one imbalance price, $100/MWh; fade
  $300/kWh) and the building (gas at EUR 0.10/kWh, comfort at EUR 0.03/K^2 h,
  twice the gas it takes to remove the discomfort) -- and a trip that never ends
  the window: the step that leaves the envelope is charged the trip cost, a
  documented restart time at `failure_cost` per step, and the plant restarts
  at once (`base.failure_kernel`, `reward.trip_cost`), so no plant raises
  `terminated` any more. (A first form froze the plant for the restart time
  instead; same total, but a dead stretch of steps that taught a learner
  nothing and, inside a test window shorter than the restart, priced a trip
  by when it happened.) The pH loop and the CSTR cannot reach their envelope
  limits and no longer pretend to trip; the aircraft fly in light-to-moderate
  turbulence (2 m/s gust std) with no altitude dead zone, since in still air
  with a +-30 m band both controllers held within 0.1 m and the altitude
  term scored nothing. Convex, additive, in
  defensible units; the per-step scale is no longer capped at 1 and differs
  by orders of magnitude between plants, so cross-plant comparison is the
  protocol's job (`target_gym.eval`), not the return's. The positioning and
  the per-plant table are in docs/reward-shaping.md; each PHYSICS.md carries
  its floor, tolerance, hold-phase consumption, exponent and prices with the
  script or source behind them, and marks the ones that are provisional
  stand-ins for numbers a plant owner would supply (tolerances, wear and
  comfort prices, the reactor's rod-wear weight). The version-1 reward stays
  constructible with `reward_version=1` on any params, its baselines are kept
  in `data/baseline_returns_v1.json`, and a contract test
  (`tests/test_reward_contract.py`) holds every plant to additivity,
  convexity, documentation and -- on the slow job -- to the shipped MPC never
  beating a measured floor. Per plant, old and new PID / MPC costs:

  | plant | v1 PID / MPC cost (1 − share) | v2 PID / MPC cost per step | units | MPC ranking |
  | --- | --- | --- | --- | --- |
  | `plane` | 0.110 / 0.075 (9/10) | 6333 / 6068 (5/10) | floor-widths | unchanged |
  | `plane_energy` | 0.382 / 0.244 (10/10) | 1.575e+04 / 2677 (10/10) | floor-widths | unchanged |
  | `plane_sine` | 0.386 / 0.046 (10/10) | 4881 / 3147 (7/10) | floor-widths | unchanged |
  | `plane3d_heading` | 0.840 / 0.149 (10/10) | 4.028e+04 / 8644 (10/10) | floor-widths | unchanged |
  | `plane3d_circle` | 0.565 / 0.080 (10/10) | 1.538e+04 / 2947 (10/10) | floor-widths | unchanged |
  | `plane3d_racetrack` | 0.533 / 0.055 (10/10) | 9.094e+05 / 1265 (10/10) | floor-widths | unchanged |
  | `plane3d_figure8` | 0.795 / 0.040 (10/10) | 1.153e+06 / 82.36 (10/10) | floor-widths | unchanged |
  | `patrol` | 0.444 / 0.159 (10/10) | 293.8 / 51.11 (10/10) | floor-widths | unchanged |
  | `cstr` | 0.106 / 0.054 (10/10) | 6319 / 5803 (10/10) | floor-widths | unchanged |
  | `first_order` | 0.070 / 0.046 (10/10) | 1018 / 1002 (10/10) | floor-widths | unchanged |
  | `four_tank` | 0.223 / 0.106 (10/10) | 1167 / 344.5 (10/10) | floor-widths | unchanged |
  | `ph_neutralization` | 0.246 / 0.131 (9/10) | 157.8 / 47.15 (10/10) | floor-widths | unchanged |
  | `distillation` | 0.389 / 0.227 (10/10) | 1019 / 127 (10/10) | floor-widths | unchanged |
  | `glass_furnace` | 0.098 / 0.054 (10/10) | 32.35 / 11.46 (10/10) | floor-widths | unchanged |
  | `reactor` | 0.667 / 0.365 (10/10) | 58.48 / 3.294 (10/10) | $/step | unchanged |
  | `hvac` | 0.475 / 0.443 (10/10) | 0.06478 / 0.04603 (10/10) | EUR/step | unchanged |
  | `cement_kiln` | 0.112 / 0.075 (10/10) | 8.202 / 2.213 (10/10) | floor-widths | unchanged |
  | `boiler_drum` | 0.381 / 0.242 (10/10) | 308.6 / 54.78 (10/10) | floor-widths | unchanged |
  | `wind_turbine` | 0.171 / 0.129 (8/10) | 2.622e-05 / 9.44e-05 (4/10) | $/step | **flipped** |
  | `battery` | 0.272 / 0.262 (8/10) | 0.003457 / 0.001569 (10/10) | $/step | unchanged |

- **The MPCs are ceilings under the new reward.** Five things in the
  planners had been written against the version-1 reward and stopped being
  upper bounds under version 2 (the wind turbine's MPC lost to its PID on 6 of
  10 seeds; the 2D aircraft's parked at the edge of the altitude tolerance
  55 m/s below cruise). The gradient and sampling planners now descend the
  plant's own version-2 cost in floor units, with their barriers kept and the
  linear (p = 1) tracking terms squared for a gradient that vanishes at the
  optimum; the HVAC CasADi planner minimises the priced dead-zone comfort and
  the gas; the 2D aircraft and the patrol follower plan without their
  60-step open-loop tail, which under an unbounded cost dominated the
  objective; the wind, 2D aircraft and patrol planners start from, and at
  every step are compared against, the shipped PID's rollout plan, so their
  plan is never worse than the PID's under the planner's model; and the turbine planner carries move suppression on the
  pitch command priced like the reward's fatigue term, plus a mild soft box
  on rotor speed (what its supervisory logic does), because re-planning
  creates activity no open-loop plan can see; and the gradient planner
  returns the best iterate of each solve, warm start included, where it took
  the last one -- a fixed step along a normalised gradient overshoots at a
  tolerance edge, and on the 2D aircraft the descended plan could score
  1000x worse than the plan it started from, after which the planner dived
  out of the band it had just reached. Every MPC now beats its PID on
  episode return and on hold cost (docs/reward-shaping.md,
  docs/baselines.md). `runners.baseline_policy` also built the MPC on the raw
  params rather than `plan_params`, so hand-run MPCs on the wind turbine and
  the battery planned against one fixed noise realisation; fixed.
- **`target_gym.eval`, the reach-and-hold protocol.** Gain after a per-plant
  burn-in over every step (the long-run cost), and over the settled steps only
  (the hold), each split into tracking and running cost, with each controller's
  transient measured on its own cycles; reach cost per target change; reach
  fraction; trip rate; the normalised expert advantage
  `(PID - x) / (PID - rho_floor)`, with `rho_floor = 0` on the deterministic
  plants (a documented resolution is a scale, not a bound, and the MPCs sit
  below it); the transient cost over the plant's burn-in window, which
  compares two controllers where the reach cost -- each relative to its own
  hold level -- does not; the share of cycles still unsettled at the end,
  which is what a negative reach cost means; time-in-band as a KPI only.
  `scripts/evaluate_baselines.py` scores the shipped controllers with it,
  three seeds on every plant, and writes `data/protocol_results.json`;
  `docs/baselines.md` carries the table.

### Fixed

- **`score_policy` crashed on the tasks that weight consumption at zero.**
  `consumption_ratio` divided by the expert's running cost, which is 0 there,
  so `tg.score_policy("distillation", ...)` raised `ZeroDivisionError`. It now
  reads 1 when neither consumes anything and infinite when only the policy
  does, as the settling ratio already did.

- **A fresh `pip install target-gym` could not be imported.** gymnax imports
  `six` without declaring it, and nothing brought it in after python-dateutil
  4.0 dropped it, so `import target_gym` failed on any new install. `six` is
  now a declared dependency. The release workflow's installed-package gate
  found it; the test suite, which installs every extra, could not.
- **unstable_cstr and compressor_surge failed on current JAX.** Their experts
  imported `jax.experimental.enable_x64`, which JAX 0.10 removed, while the
  declared `jax>=0.6.2` let a fresh install pick JAX 0.10 or 0.11. They now
  fall back from `jax.enable_x64` to the experimental name, which works on
  both. The release gate and a weekly compatibility job now test the lowest
  and the newest versions the ranges allow.

- **The time-in-band KPI held 12 tasks to no band.** The band read a single
  `e_floor` from the params, so the tasks that give a tolerance per output
  (the four 3D aircraft tasks, the two patrol tasks, formation, distillation,
  boiler_drum, hvac) were held to an infinite one, and battery and
  wind_turbine compared a floor in W with a power observed in MW. All 12 read
  `time_in_band` 1.00
  and `reach_fraction` 0.00, formation included, whose PID holds about 140 m
  off. `benchmark.task_info` now gives each observed output its own floor,
  in the observation's units (the kiln's free lime, observed in %, was held
  100 times too tight), and `TaskInfo.in_band(obs)` applies it. The two KPIs
  in `protocol_results.json` change at the next record; no fingerprint moves.
- **plane3d_figure8 and distillation declared less than their rewards track.**
  figure8 declared its altitude against the path's mean altitude, which the
  path swings 200 m around, so it had no band to hold. Its reward charges the
  distance to the curve, which it now observes, with a constant-zero target,
  as its tracked output (21 values, 24 with `observe_wind`; `plane3d_figure8-v4`).
  distillation declared yD alone, though its reward charges xB too; it now
  declares both. Each output is held to its reward's floor (`e_floor_path`;
  `e_floor_top` and `e_floor_bottom`). Eight version stamps move, since the
  plane3d package is shared: the four plane3d tasks, the two patrol tasks,
  formation and distillation. All but figure8 are re-stamped in place, as their
  dynamics, rewards and observations are unchanged, and the eight re-record.
- **The scorer missed small setpoint changes and invented cycles on drifting
  targets.** A target change counted only above 5 % of the first target's
  value, so the transient after a smaller step was scored as hold:
  `glass_furnace` saw none of its four 4 C trims, and `compressor_surge` and
  `plane_energy` missed some of theirs. The reactor's drifting demand crossed
  the 5 % now and then and was cut into up to 22 cycles. A change is now a
  step at least ten times the target's median step over the episode
  (`benchmark.target_changes`), which catches every scheduled step and no
  drift. The protocol rows of `glass_furnace`, `compressor_surge` and
  `reactor` are re-recorded; no environment changed.
- **An overshooting expert no longer passes its zero crossing off as its
  settle.** `scripts/measure_hold.py` took the hold level over everything
  after the burn-in, so a slow tail widened the band it settles into and the
  first crossing counted. The level is now each cycle's second half, as
  `target_gym.eval` takes it. Thirteen fixed settles moved (the aircraft by
  the most: `plane_sine` 24 to 81, `plane3d_heading` 50 to 116), their
  protocol rows are re-evaluated, and the CSTR's relay PID now holds 5.4e-7
  instead of 0.54 once its recovery is out of the hold.
- **`experts.mpc.casadi_step_map` without CasADi** raised a `NameError` on
  the missing module; it now raises an `ImportError` naming the `[mpc]` extra.
- **`Airplane2D.reset_env(key)` without parameters** read a class attribute
  that does not exist; it now uses `default_params`.

- **`plane3d_racetrack-v4`: the observed path ran backwards on one cap.** On
  the cap at the pattern's `-u` end the tangent heading in the observation
  pointed against the direction of travel, and the signed cross-track error
  flipped with it, so a controller following the observation turned back
  there. The reward and the dynamics are unchanged.

- **Docs that contradicted the code.** `docs/target-mdp.md` and seven
  physics notes stated the version-1 reward as the current one. Four
  docstrings described a trip four ways; they now match `base.failure_kernel`
  (one charge, then a restart). The README said the defaults are the scored
  configuration almost everywhere, when they differ on every aircraft task
  and the reactor. The two patrol tasks were labelled multi-agent, though each
  has one learner behind a scripted lead. Stale numbers in the complexity
  ladder, the HVAC episode length, the `pid.py` usage example and the
  versioning examples are corrected.
- **The Gymnasium wrapper follows two more of Gymnasium's rules.** A seeded
  `reset` now calls `super().reset(seed=seed)`, so `env.np_random` is seeded
  as the API promises (the dynamics still draw from the wrapper's JAX key, so
  returns do not move). `step` returns its `info` leaves as NumPy, like the
  observation, instead of JAX arrays.
- **The reactor's recorded baselines were understated about fivefold, and it
  is now `reactor-v2`.** The plant integrates ten 1 s physics sub-steps per
  environment step, and both `state.time` and `max_steps_in_episode` counted
  the sub-steps while every rollout in the suite counted environment steps.
  `runners.rollout` therefore ran 8640 env steps against a limit that fired at
  864, and `step_env` spent the remaining 7776 returning a frozen plant scored
  at a tenth of the reward: the published means (PID 0.081, MPC 0.125 per
  step) were exactly (864 × 0.33 + 7776 × 0.033)/8640. Both counters now count
  environment steps, as on every other plant and as gymnax's `is_truncated`
  assumes; the physics clock lives in `state.physics_time`. Within an episode
  nothing changed -- the trajectories are bit-identical -- but a number
  published against `reactor-v1` was taken over a different task, so the
  version is bumped and the baseline re-recorded on the same 2.4 h episode:
  PID 0.333, MPC 0.635 per step. `runners.rollout` also loops on the
  environment's clock rather than a step count, so this class of bug cannot
  score a plant past its own time limit again.
- **The generated facts tables labelled minutes as seconds for the PC-gym
  plants, and would have labelled the reactor's control step as 1 s.** The CSTR
  and distillation column integrate in their models' native minutes; their
  params now declare `time_unit_seconds = 60`, and `registry.control_step_seconds`
  folds that and the reactor's `control_period` into the seconds one env step
  advances. The distillation episode reads 200 min rather than "3 min", the
  CSTR's 25 min rather than "25 s". The two fingerprints moved with the new
  field; the baselines were re-recorded and reproduced to the last digit.

### Removed

- **Dead code from the hashed modules**: `plane.env_jax.run_timesteps` (it
  unpacked five values from a six-value step), the `__main__` demos at the end
  of 13 environment modules and `plane/dynamics.py`, `reward.proximity_cost`,
  `utils.plot_curve` and `utils.plot_features_from_trajectory`, and the 3D
  circle and figure-8 PID tuners in `experts/pid_tuning.py` with the
  `plane3d_circle`, `plane3d_figure8` and `plane3d_racetrack` entries of
  `pid_gains.json`, which no expert has read since the aircraft experts moved
  to TECS and L1 guidance. The `plane3d_heading` entry stays: patrol's lead
  flies on it.

- **The comparison helpers in `target_gym.utils`**: `save_comparison_gif`,
  `save_comparison_figure`, `load_or_run_mpc_episode`,
  `load_or_build_interpolator`, `run_episode_headless` and
  `run_episode_headless_with_state`, along with the `make clear-mpc` target
  that emptied their `data/mpc_cache/` and `data/interpolators/` caches. They
  drew the constant, PID and MPC comparison figure and GIF for the seven
  per-environment runners, and nothing has called them since
  `target_gym.runners.runners` replaced those. Its `figure_comparison` draws
  the reward comparison now and needs no cache, because it runs each MPC
  episode once. `utils.py` is hashed into every fingerprint, so the baselines
  and protocol rows were re-recorded, and came out bit for bit the same, and
  the version stamps were re-stamped in place.

### Known gaps

- No published RL baseline results yet.

## [0.6.2] - 2026-11-01

A patch to 0.6.1, released from the `release/0.6` branch. It changes nothing
but the declared dependencies.

### Fixed

- **A fresh `pip install target-gym` could not be imported.** gymnax imports
  `six` without declaring it, and nothing brought it in after python-dateutil
  4.0 dropped it, so `import target_gym` failed with `No module named 'six'`
  on any new install. `six` is now a declared dependency.

## [0.6.1] - 2026-09-11

The work between `0.5.0` and 0.6.1, released as 0.6.0 and 0.6.1: this file
was not split by release until 0.7.0. Grouped by what it changes for a user
rather than by commit.

### Added

- **Eleven environments**: building HVAC, pH neutralisation, Skogestad's
  distillation Column A, the NREL 5 MW reference wind turbine, a grid battery,
  a boiler drum, and a cement kiln; then four aircraft tasks that move the
  setpoint instead of holding it, since a tuned PID finishes an altitude hold
  with 0.0 m of settled error and can no longer tell two controllers apart:
  `plane_steps` (a staircase), `plane_sine` (a sinusoid, whose amplitude ratio
  and phase lag are the closed loop's frequency response), `plane_energy`
  (altitude and airspeed together, which removes the spare actuator), and
  `plane3d_racetrack` (a holding pattern, which is heading hold and a sustained
  coordinated turn in one task). Twenty-one in total.
- **Environment versioning.** `EnvSpec.version` and `spec.versioned_name` give
  every environment a public identity such as `plane-v1`, stamped in
  `data/env_versions.json` by `scripts/stamp_env_versions.py`.
  `tests/test_env_versions.py` fails when an environment's fingerprint moves
  without its version being bumped, so a published number keeps meaning what it
  meant. Everything ships as `v1`.
- **A harness for learned-policy results**: `data/rl_results.json`, written
  through `target_gym.rl_results.record_result` and guarded by an environment
  fingerprint deliberately narrower than the one the shipped baselines use, so
  re-tuning a controller cannot throw away a training run. The experimental
  design is fixed in advance in `docs/rl-protocol.md`. No results are published
  yet, and nothing in the suite presumes RL beats a PID.
- **`docs/target-mdp.md`**, stating the definition the whole suite is built on:
  the target set, the tracking shape, the admissibility criterion on the target
  and the feasibility condition on the plant.
- **A Colab quickstart** (`notebooks/quickstart.ipynb`), linked from the README
  and the documentation index, and executed by the test suite so it cannot rot.
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1).
- **A central registry** (`target_gym.registry`) describing every environment,
  its parameters and its baselines, and a **shared conformance suite** that runs
  the same contracts against all of them -- PRNG hygiene, determinism, the
  gymnax six-value step API, and a PID that beats the best constant action.
- **Physics contracts.** Every environment carries a `PHYSICS.md` with a sourced
  parameter table, published validation targets asserted by tests, and numbered
  known deviations. The method is written up in `docs/PHYSICS_METHODOLOGY.md`.
- **Documentation** under `docs/`: getting started, a public API contract, a
  baselines guide, and an environment reference generated from the registry.
  Every runnable example is executed by the test suite.
- `CONTRIBUTING.md`, `LICENSE`, `CITATION.cff`, and a pre-commit configuration.
- `tracked_names`, `obs_value_index` and `obs_target_index` on every
  environment, so generic tooling can find the tracked variable and its
  setpoint without naming the environment.
- Actuator lag parameters for the aircraft (`power_response_rate`,
  `stick_response_rate`, `aileron_response_rate`), previously literals.
- `CHANGELOG.md`, issue templates and a pull-request template.

### Changed

- **Migrated to the gymnax 1.0 six-value step API.** `step_env` now reports
  natural termination alone; the time limit is gymnax's, via `step`.
- **Every renderer rebuilt** on a shared control-room toolkit
  (`target_gym.render_kit`), and the README gallery regenerated and extended to
  every environment.
- **Seven per-environment figure/video runners consolidated** into one
  registry-driven module, which covers all twenty-one environments rather than
  eight.
- The PyPI development status classifier moves from `3 - Alpha` to
  `4 - Beta`. Not a promise of an API freeze, which stays deferred; a statement
  that the surface is settled enough to build against.
- Python support is 3.11 through 3.14, tested on all four in CI.
- The test suite runs in parallel; full-suite wall time went from about
  fifteen minutes to under two.

### Fixed

- **An installed package could not find its own tuned gains.** Both
  `experts/pid.py` and `provenance.py` resolved the data directory relative to
  the repository root, which is correct from a source checkout and nonsense from
  site-packages: an installed target-gym looked in
  `/usr/local/lib/python3.13/data/`, found nothing, and silently re-ran
  gradient tuning for minutes on every user's first PID, producing controllers
  that need not match the published baselines. The wheel did not ship the files
  either. `data/` now lives inside the package, is included in the wheel, and a
  clean install builds a PID in 1.8 s with no tuning. `scripts/tune_pid.py` was
  also writing to a path the loader no longer read, so tuning would have
  appeared to succeed and changed nothing.
- **Installing on a Colab TPU runtime breaks it, and the notebook now refuses.**
  A TPU VM ships jax and jaxlib 0.7.2 matched to its `libtpu`; gymnax 1.0.0 caps
  `jax<0.7`, so installing downgrades both to 0.6.2 and every later JAX call
  aborts the kernel with `Unexpected PJRT_Plugin_Attributes_Args size: expected
  32, got 24`. pip writes to the VM disk, so a plain `import jax` keeps crashing
  until the runtime is recreated. This clears when gymnax releases with its jax
  cap lifted.
- **Environment pages showed broken images on the published site.** The
  generator emitted `../videos/...`, and mkdocs serves these pages at
  `/environments/<name>/`, so the browser asked for
  `/environments/videos/...`. The homepage worked because it sits at the site
  root, which is why this went unnoticed.
- **The docs deploy died rendering the clips.** All twenty-one ran in one
  process, and since each environment compiles its own `step_env` and XLA keeps
  the executables alive, the cost climbed from 9 s to 92 s per environment until
  the runner killed the job. One process per environment keeps it flat.


- **Patrol had no MPC, for a reason that was wrong.** The obstacle on record was
  that its reference is a manoeuvring lead, so a planner would need the lead's
  future trajectory as a time-varying parameter. That is true of a CasADi model
  and irrelevant to a gradient planner: the lead is scripted and deterministic,
  so differentiating `step_env` propagates it for free. `patrol` now ships a
  `GradientMPC` leading its PID by 51% at 0.84 of ceiling. `patrol_bearing_only`
  still has none, and now says why: it withholds the slot error a planner reads,
  which is the point of the variant.
- **The patrol PID was missing a term, not mistuned.** Its settled error was
  exactly linear in the lead's turn rate and exactly symmetric in its sign, 25.9 m
  per 0.001 rad/step, which is proportional control against a rotating reference.
  A grid search over the gains had never closed it because no gain could.
  Feeding the lead's turn rate forward takes the hardest case from 77.8 m to
  2.4 m against a 60 m tolerance and a 3 m reward precision floor.
- **The patrol lead never manoeuvred.** It drew one turn rate at reset and held
  it for the whole episode, which a single feedforward term cancels outright, so
  the task rewarded no anticipation and its MPC had nothing to plan against. The
  lead now flies a routed circuit of eight legs, and settled error goes from
  2.4 m to 8-13 m with turn onsets measurably worse than mid-leg.
- **Default parameters now match the configuration the baselines are recorded
  at**, for the eleven environments that do not share a params class with a
  sibling, and their redundant `test_params` entries are gone. The episode
  lengths that became defaults are the reasoned ones; the old defaults were not,
  all nine aircraft having said exactly 10 000.
- **`requires-python` allowed 3.14, which jaxlib has no wheel for.** A clean
  `uv sync` resolved CPython 3.14.6 and failed on jaxlib; the test matrix listed
  3.14 as well, so that job could never have passed. Both stop at 3.13.
- **The episode-length rule stated a criterion nobody could check.** It asked for
  `N >= max(10 * tau_actuator, 3 * T_period)` while a later section of the same
  document recorded relaxing the period clause to one lap, and `tau_actuator`
  does not exist for two thirds of the suite: nine environments integrate, the
  aircraft oscillate under a held elevator, and the glass furnace does not settle
  inside eight thousand steps. The rule now says where it applies and what sets
  the episode elsewhere.


- **The MPC could see the future, once every ten seeds.** `GradientMPC` and
  `SamplingMPC` roll the real environment forward to score a plan, under a
  hardcoded `jax.random.PRNGKey(0)`, while `rollout` drives the plant with
  `PRNGKey(seed)`. On seed 0 those coincide, so the planner's simulated
  disturbance *was* the plant's actual disturbance and the MPC had perfect
  foresight. On the battery, whose tracked target is the noise, that was worth
  350.4 against an honest 151.8: a median tracking error of 22 W where the
  truth is 60 630 W. It inflated seed 0 of every environment with one of those
  planners, and with it every published mean. Planners now take a copy of the
  parameters with the fields named in `EnvSpec.noise_fields` zeroed, so they
  predict the mean disturbance. That is certainty equivalence, and
  `docs/baselines.md` had already flagged its absence as a caveat.
- **`plan_params` and `noise_fields` are inside the fingerprint.**
  `runners/runners.py` and `registry.py` are in neither `_SHARED_SOURCES` nor
  an environment's own sources, so a change to either altered every MPC number
  and invalidated no record. `plan_params` now lives in `experts/mpc.py`, which
  is fingerprinted, and `baseline_fingerprint` hashes `spec.noise_fields`.
- **The battery task was measuring the dice, not the controller.** Its dispatch
  target was an Ornstein-Uhlenbeck process whose one-step innovation had a
  standard deviation of 63.6 kW against a 150 kW tracking band, which puts the
  best attainable tracking reward at 0.429. The shipped PID scored 0.447 and
  the MPC 0.430: both were pinned on an irreducible noise floor and the
  environment could not tell a good controller from a mediocre one. The signal
  is now a schedule of twelve 300 s dispatch blocks drawn in ±0.8 MW with 2 kW
  of regulation jitter, which is what a grid battery is actually handed. The
  PID goes to 262.0 and the MPC to 265.8, from 160.8 and 174.2.


- **The MPC solver could hang, and nothing noticed.** IPOPT was left at its
  default of 3000 iterations and no time limit, so a single badly conditioned
  step could run for half an hour while its neighbours took a tenth of a
  second: nine glass-furnace seeds finished in about three and a half minutes
  each and the tenth was still going after seventy. `CasadiMPC` now caps
  iterations at 150 and CPU time as a backstop, the way a controller with a
  sample period has to. The iteration cap is deterministic, so a baseline
  recorded on one machine still reproduces on another.
- **A failed solve was indistinguishable from a converged one.** do-mpc neither
  raises nor warns when IPOPT gives up: it stores the failed iterate, returns it
  as the action, and warm-starts the next step from it. An MPC baseline could
  therefore quietly stop being the upper bound it is presented as. Every record
  now carries `solver_calls`, `solver_failures`, `solver_capped` and
  `solver_mean_iters`, and a solve that failed for any reason other than the cap
  makes the controller hold its previous action and restore its previous warm
  start instead of planning from the wreckage.
- **No CasADi MPC declared variable scaling.** IPOPT auto-scales the objective
  and constraints but not the decision variables. The reactor was handing it a
  vector spanning `rho_ext` around 0.0016 up to a precursor concentration around
  377, a factor of 605 000, with hard bounds on the smallest entry of it. Each
  subclass now declares a `SCALING` table of typical magnitudes.
- **The four-tank MPC was blind to half a termination condition.** The plant
  ends the episode when any level reaches `h_min` *or* `h_max`; the controller
  bounded only `h_min`, and bounded it hard. Both bounds are now present and
  soft, so the controller can see an overflow coming and a level that touches a
  bound cannot make the NLP infeasible at `x0`.
- **Recording lost everything when interrupted.** `scripts/record_baselines.py`
  wrote its results once, after the loop, so a run that was killed threw away
  every finished environment. It now checkpoints after each one, and runs
  environments concurrently rather than one after another, so a slow seed holds
  a single worker instead of stopping every other environment from starting.

- **Four-tank**: the target range sat entirely above what the plant can reach,
  so every episode was unwinnable. The range, the loop pairing (the RGA puts
  λ11 at −0.067, so the loops must be crossed) and the tuner objective were all
  corrected.
- **Aircraft lift curve**: `cl_alpha` was 54 % below what the wing's own aspect
  ratio implies, and the stall clamp was applied before the Prandtl--Glauert
  factor, so peak lift *rose* with Mach instead of falling past `M_crit`.
- **Reactor renderer** produced no frames for short episodes and never reset its
  history between episodes: it advances `state.time` by a control period, so the
  `time == 1` episode-start signal never fired.
- **Bearing-only patrol** gained a baseline, via a lead-state estimator feeding
  the same pursuit law the full-observation variant uses.
- The glass furnace setpoint band was narrowed and given a working tuner.
- **Four-tank gradients.** Outflow goes as the square root of the level and a
  tank can sit empty; written as `sqrt(max(h, 0))` the forward value is right
  but the reverse-mode derivative is NaN at zero, which made gradient-based PID
  tuning return NaN gains from a loss that evaluated perfectly well. Forward
  results are unchanged.
- **Gradient MPC could park an actuator at a limit and never move it again.**
  These plants saturate, an engine cannot make less than zero thrust, and
  saturation is written with `clip` or `maximum`, whose derivative at the kink
  is exactly zero. `GradientMPC._optimize` projected its iterates onto the
  closed action interval, so any overshooting step put an action exactly on a
  bound, where its derivative was then zero and gradient descent could never
  move it again. Measured on `plane_steps`, at the plan where the aircraft gave
  up: the true one-sided slope in thrust is +3.0 and autodiff returns 0.0, with
  thrust pinned at -1.000 for 800 steps while the elevator went on being
  optimised normally. Nothing looks wrong from outside, because a planner that
  has stopped searching still emits finite, in-bounds actions. Iterates are now
  held 1e-3 inside the bounds, which is what interior-point solvers do and for
  this reason. Twelve of the twenty environments with an MPC share it. The
  four plants among them were re-recorded and moved by under half a point of
  return, so the defect was latent there and real only on the aircraft.
- **The aircraft MPC flew the plan into the ground.** With altitude scored and
  two actuators available, the best plan over a 90 s window is a zoom climb
  that trades airspeed for altitude faster than the engines can replace it: on
  `plane_steps` it reached the commanded altitude at t=90 with 30 m/s of
  airspeed left, departed at 91 degrees angle of attack and hit the ground at
  t=372. The planner's objective now carries a barrier on airspeed against the
  stall speed at the current mass and altitude, the pattern
  `make_wind_turbine_mpc` already used. Fencing angle of attack instead does
  not work, since it sits at 4-8 degrees throughout the manoeuvre and only
  crosses 15 degrees one step before the departure. Together with the bound fix
  above, `plane_steps` goes from terminating early on all ten seeds and scoring
  656 against the PID's 1593, to flying full episodes and leading the PID on
  every seed tried.
- **`plane3d_racetrack` could not be rolled out at all.** The class declared
  `obs_value_index` and no `obs_target_index`, which `runners.rollout` reads to
  find the setpoint. The gain search scores candidates inside a `try`, so it
  reported every one as `-inf` and finished successfully having changed
  nothing, and no baseline could have been recorded for the environment. The
  conformance suite now checks both indices across the registry; the tests that
  covered this named three classes by hand, which is how a fourth got past
  them.
- **`plane3d_racetrack` guidance gains**, never previously searched. Settled
  cross-track error goes from 3.02 km to 0.31 km against an 8.4 km turn radius,
  and the return from 269.2 to 319.0, so it holds the pattern rather than
  flying its shape. The roll loop is deliberately held out of the search: left
  free it stiffens the loop and strips its damping, buying return while taking
  the achieved bank to 48 degrees against a 30 degree command limit and making
  the tracking worse. The environment's `expert_degraded` note is gone with it.
- **`render_mode="human"` raised on every environment whose renderer was
  rebuilt on the shared toolkit.** Those draw to an image and return no pygame
  screen, while the Gymnasium wrapper pumped the video system unconditionally,
  so `render()` failed with "video system not initialized". It now pumps only
  when a renderer actually opened a window.

- **The glass furnace was missing the two things that make furnace control
  hard.** It had thermal inertia but no dead time, and a first-order plant with
  no transport delay has no bandwidth limit, so a PID could be tuned arbitrarily
  tight against it: one held the crown to 0.078 K mean against a 10 K open-loop
  drift, roughly thirty times better than a real furnace is held, leaving the
  task no headroom. Its only load variation was an AR(1) drift on pull at a
  50 min correlation time, slower than the plant, and a slow smooth load is
  precisely what integral action cancels perfectly. Now: a 120 s crown
  thermocouple lag on the observation (the reward still scores the true crown
  temperature), 60 s of fuel transport delay, discrete batch charging on a 300 s
  charger cycle with dose-to-dose mass jitter, and the 40 s firing interruption
  at each reversal that deviation D2 had recorded as missing. Open-loop crown
  swing went from 10 K to 31 K, and the PID from 99% of the reward ceiling to
  90%.

- **Setpoint schedules re-derived against what the plants can actually be
  asked.** The 2D aircraft's staircase was a square wave between two altitudes
  2.4 km apart; it is now a ladder of eight levels with adjacent changes of 0.2
  to 0.8 of the amplitude. `plane_sine` commanded a peak climb rate of 20.9 m/s
  against an aircraft that can sustain 14.6, so the target was unreachable by
  construction; its amplitude is now 300 m, peaking at 7.9 m/s. The glass
  furnace's five setpoints were independent draws from a 45 K band, spanning
  30 K on average against the 10-20 K trim its own comment described; the
  schedule is now a bounded walk of at most 6 K a step. Every aircraft task and
  the furnace now start near the level they are commanded, rather than drawing
  the start independently of the target: the 3D tasks began a median 1.6 km
  from their assigned altitude, so the episode opened with minutes of open-loop
  climb.

- **Episode lengths cut where the protocol's own criterion says they are too
  long.** `plane_energy` ran 104 time constants against a suite that clusters at
  10 to 15; the path-following tasks ran up to 3.6 laps where one shows whether
  the path can be flown. Five aircraft episodes shortened, taking the aircraft
  recording from 12.9 h to about 4.5 h. See `docs/rl-protocol.md`.

- **One renderer for every aircraft panel.** `render_aircraft.py` now holds the
  palette, the console chrome, the A320 mesh and its projections; the 2D tasks,
  the 3D tasks and both patrol variants draw with it. `patrol` had been reaching
  into `plane3d.rendering` for eleven private names, so a palette change in one
  aircraft environment silently restyled another and nothing said so. Gallery
  clips are regenerated for both the PID and the MPC, all at 10 fps and about
  ten seconds.

### Removed

- **`plane_steps`**, absorbed into `plane_energy`. They were the same
  environment: same plant, same setpoint schedule, same disturbances, same
  episode length, differing only in `speed_weight` being 0.0 rather than 0.5.
  Two registered environments for one reward coefficient is not two tasks, and
  the pair cost 9 h of the 12.9 h it took to record the aircraft. The pure
  altitude staircase is still reachable as `PlaneParams(speed_weight=0.0)`.

- **Running-cost terms from seven rewards**, for this release line: fuel on the
  glass furnace, the boiler drum and the cement kiln, energy on the building,
  reboiler duty on the column, and reagent on the pH loop. All six weights are
  zero and those tasks score setpoint tracking alone.

  The battery was briefly in this list by mistake. Its `cost_weight` is not a
  consumption cost: it gates the degradation and state-of-charge terms, which
  are what keep that control problem well posed, and zeroing it made the
  optimal policy follow dispatch until the pack hit a limit. Restored, and the
  field now says what it is. Cost is real, but its weight against tracking accuracy silently picks a
  point on a Pareto front, and none of the seven had an argument behind its
  number. The glass furnace showed what that costs: a 0.1 fuel weight made a
  3.3 K standing error the optimum of what its MPC was asked to minimise, so the
  controller sat 6 K cold with fuel at minimum 80% of the time and lost to its
  own PID. The fields and the terms are still wired, so a weight can be restored
  once there is a defensible way to set one.

- Dead modules carrying no importers: `experts/degradation.py`,
  `experts/cpg.py` and `experts/pd.py` (the latter two were Brax/MuJoCo
  locomotion experts for environments this project does not have), and
  `scripts/benchmark_integration.py`, which imported an undeclared dependency
  and could not run.

### Known gaps

- ~~Both patrol variants hold formation only loosely, roughly 139 m of settled
  slot error against a 60 m tolerance.~~ **Resolved.** The error was exactly
  linear in the lead's turn rate and exactly symmetric in its sign, 25.9 m per
  0.001 rad/step, which is proportional control against a rotating reference
  rather than a mistuning; no gain could close it because the term was missing.
  Feeding the lead's turn rate forward takes the hardest case from 77.8 m to
  2.4 m, against a 3 m reward precision floor, and both variants now settle
  around 40 m at the benchmark settings, inside the 60 m tolerance. The strict
  xfail is removed.
- ~~Two of the seven gradient PID tuners return NaN gains.~~ **Resolved**, and
  the cause turned out to be one line. `plane.dynamics.aero_coefficients` wrote
  its stall blend as `CL_linear / (1 + exp(u))`; past about 77 degrees of
  incidence the exponent overflows float32, `exp` returns `inf`, and the
  reverse-mode derivative of `x / (1 + inf)` is NaN even though the forward value
  is a perfectly good 0. Any rollout long enough for the aircraft to depart
  reached that incidence, so every gradient through it came back NaN. Written as
  `jax.nn.sigmoid`, the same function evaluated stably, all seven tuners pass.
- No published RL baseline results yet.

[Unreleased]: https://github.com/YannBerthelot/TargetGym/compare/v0.7.0...HEAD
