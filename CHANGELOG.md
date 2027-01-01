# Changelog

Notable changes to TargetGym. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org/).

Tags before this file were named `vX.Y.Z`, except `0.5.0`; future tags use the
`vX.Y.Z` form.

## [Unreleased]

Seven of the eleven scored tasks are re-recorded and frozen as `-v2`: `cstr`,
`unstable_cstr`, `distillation`, `cement_kiln`, `hvac`, `plane` and
`plane3d_racetrack`. Hidden plants move to transfer v2, and certified values
change defaults and refuse calls that the `certified` module cannot answer
correctly. The upgrade notes below list what breaks.

### Upgrading from 0.9.0

0.10.0 breaks code and results written for 0.9.0 in the ways below.

- **Seven scored tasks are frozen as `-v2`.** `cstr`, `unstable_cstr`,
  `distillation`, `cement_kiln`, `hvac`, `plane` and `plane3d_racetrack` are
  frozen as `TargetGym/<task>-v2`, and `gymnasium.make` on the seven `-v1` IDs
  raises `target_gym.v1.TaskRetired`. Scores and records on `-v1` do not carry
  over: run a number again on `-v2`, or install target-gym 0.9.x to keep
  running the `-v1` IDs.
- **`cstr`'s observation grows from (5,) to (7,).** Channels 5 and 6 are the
  lab's conversion and feed-strength readings. Rebuild and retrain a policy
  trained on `cstr-v1`.
- **More tasks change version.** `compressor_surge` (v6), `ph_neutralization`
  (v7) and the aircraft tasks listed in the aircraft v2 item below change
  version. A number recorded on a task's 0.9.0 version does not describe the
  task's new version: run the number again.
- **`transfer.evaluate`'s `saving` is an estimate, not a tuple.** Replace
  `saving, low, high = report["saving"]` with `s = report["saving"]` and read
  `s.mean`, `s.low` and `s.high`.
- **Hidden-plant numbers from 0.9 do not carry over.** The transfer v2 plants
  change, and every transfer record made before v2 reads stale. Run a
  hidden-plant number again on this version.
- **`certified`'s `method="auto"` picks another estimator on some tasks.**
  `wind_turbine` now uses `"mc"`, and the defaults also move on `plane`,
  `plane3d_racetrack`, `battery`, `boiler_drum`, `unstable_cstr`,
  `glass_furnace` and `ph_neutralization`'s bad_day. Pass the 0.9 method by
  name to reproduce a 0.9 value.
- **RQMC values and family intervals change.** RQMC numbers differ from 0.9's
  within the numbers' error. `certified.across` takes the family's `df` by
  Welch-Satterthwaite, so a family interval widens where the shared noise
  dominates on few blocks.
- **`certified` refuses calls that the module cannot answer correctly** with a
  ValueError, for example a `seed` outside `[0, certified.MAX_SEED]`, a count
  below one episode, and `Evaluator(method="seed_set")`. Change such a call as
  the error's message says; for the seed set, call `value(...,
  method="seed_set")`.
- **`certified.gap` takes the plant by name.** Write `gap(task, policy,
  scenario, plant=plant)`. The 0.9 positional form still runs, with a
  DeprecationWarning.
- **compressor_surge's published values move.** Drawn episodes (`mc` or `rqmc`
  without `seeds=`) draw the machine over the whole range, host episodes run
  each seed's own parameters, and the observation-only MPC line is recorded
  again. Quote compressor_surge values from this version.
- **State values with `resample_noise=True` change on hidden plants that carry
  a noise of the plant's own**, such as the racetrack plants and boiler_drum.
  Values with the default `resample_noise=False` are unchanged.
- **`tg.make(task)` gives the heaviest scenario on a scored task**, the
  configuration `gymnasium.make` gives on the scored ID, and
  `tg.list_scenarios(task)` gives the score's weights (four folded scenarios on
  the reactor, not six). Pass `scenario=` for another scenario (#433).
- **`learned.train` follows the RL recipe by default**: the function trains on
  `make_training(task)`, takes gamma from rl-protocol section 6 and runs agent
  seeds 10 to 39. A learned line trained by 0.9's `learned.train` is not what
  the default call trains now (#432).
- **`EnvSpec.expert_degraded` and `EnvSpec.mpc_degraded` are removed.** Both
  were None on every task; drop code that reads the two fields (#409).
- **`plane_energy` and `plane_sine` are Extra tasks.** The registry now marks
  both tasks as Extra, where 0.9.0 listed the two tasks as under review, so
  `charter.status`, `benchmark_specs`, `charter_tasks` and `suite.CAPABILITIES`
  no longer count the two tasks. Code that loops over the benchmark's tasks no
  longer runs the two tasks; `tg.make("plane_energy")` and
  `tg.make("plane_sine")` still make each task by name (#420).
- **Unseeded `GymnasiumEnv` copies start in different worlds.** A first reset
  with no seed draws the episode key from `np_random`, where 0.9 gave every unseeded
  copy the same world. Pass `seed=` to the first reset to name one world
  (#413).
- **Seven aircraft-family references are re-frozen on the current plants.** The
  frozen references of `patrol`, `patrol_range_bearing`, `plane_energy`,
  `plane_sine`, `plane3d_circle`, `plane3d_figure8` and `plane3d_heading` are
  re-frozen, so a reference score on these tasks from 0.9 does not carry over:
  run the number again.
- **Fingerprints hash code differently.** Every task keeps the task's version
  number, but a fingerprint computed on 0.9 does not match the same task's
  fingerprint on 0.10.

### Changed
- **Breaking.** The process and energy v2 batch (audit of 2026-12-25). Upgrade
  note for each task below: scores, records and the frozen `-v1` numbers do not
  carry over; each scored task is re-recorded and frozen as `<task>-v2`, and
  target-gym 0.9.x keeps running the `-v1` IDs.
  - `cstr` is now `cstr-v10`, frozen as `TargetGym/cstr-v2`. The lab samples
    conversion and feed strength once a shift (8 h), held with the lab's noise;
    the observation gains the two readings as channels 5 and 6 (shape 5 to 7),
    and `info["measured_reward"]` reads production from those channels. A trip's restart
    solves established operation for the world the plant meets next, and the
    expert's valve loop holds the feed while the water reading is below range.
    The MPC on the observation saves +13.1 % [+4.9, +19.6] over the reference
    (cstr-v1: +14.1 % [+10.2, +17.7]).
  - `unstable_cstr` is now `unstable_cstr-v9`, frozen as
    `TargetGym/unstable_cstr-v2`: a trip's restart meets the running upset and
    the feed's wander now. The MPC's +83.0 % [+76.6, +89.1] is unchanged, as
    neither the MPC nor the reference trips.
  - `distillation` is now `distillation-v10`, frozen as
    `TargetGym/distillation-v2`: the reflux gives way at the
    drum's limits, so the condenser and column balances close and the bottoms
    never flow backwards. Before, the bottoms ran negative on a third of the
    flow box in the -20 % feed step and its charges turned into credits.
    The MPC on the observation saves +6.6 % [+6.5, +6.6] over the reference
    (distillation-v1: +6.6 % [+6.6, +6.7]).
  - `cement_kiln` is now `cement_kiln-v7`, frozen as
    `TargetGym/cement_kiln-v2`: the window end values the solids
    at the design holdup, so a speed drop on the last step earns nothing.
    Before, a 3 to 2 rpm drop there earned about EUR 314, 3.4 % of the
    expert's window. The MPC on the observation saves +12.3 % [+6.4, +17.6]
    over the reference; PPO +10.1 % [+5.3, +15.9] and SAC +7.3 % [+1.8,
    +13.2] beat it with no trip.
  - `compressor_surge` is now `compressor_surge-v6`: the surges that tripped
    the plant no longer trip the plant's restart, and the diversion term charges the
    metered flows.
  - `ph_neutralization` is now `ph_neutralization-v7`: `buffer_loss` drops
    the buffer's wander along with the buffer's flow, and the diversion term charges the
    influent and both valves, the flows the plant meters.
- **Breaking.** The aircraft v2 batch (audit of 2026-12-25). Upgrade note:
  scores and records on the versions below do not carry over. `plane` and
  `plane3d_racetrack`, the two scored aircraft tasks, are re-recorded and
  frozen as `<task>-v2`, and target-gym 0.9.x keeps running the `-v1` IDs.
  The MPC on the observation saves +0.3 % [+0.3, +0.4] on `TargetGym/plane-v2`
  (plane-v1: +0.3 % [+0.3, +0.4]) and +2.9 % [+2.6, +3.2] on
  `TargetGym/plane3d_racetrack-v2` (plane3d_racetrack-v1: +3.0 % [+2.7, +3.2]).
  - The airliner's TECS sets take the figures ArduPilot's flight test measures
    for each task's envelope at 73.5 t and 78 t, the trim pitch included
    (1.96, 2.05 and 4.74 deg); before, the expert engaged at a pitch of 0, and
    `plane` in still air left the held level by up to 37.6 m against RVSM's 19.8 m.
    The Hornet's set keeps the earlier values.
  - `plane-v9`, `plane_energy-v12` and `plane_sine-v8` command the schedule's
    airspeed at the altitude read, as the 3D aircraft do.
  - `plane_sine-v8` flies a 160 m sinusoid, where `-v7` flew 300 m: the 300 m
    sinusoid peaked at 7.85 m/s, a climb the airframe sustains only below
    about 6 000 m. `plane_sine-v8`'s `rho` and `c_hold` stay as measured on
    `-v7` until the MPC that measures both works again (issue #479).
  - `plane_energy-v12` and `plane3d_heading-v11` hold the ACS +-100 ft band,
    the two tasks' levels being below RVSM airspace, and `scoring.SPEC_BAND` reports
    the same band.
  - `plane3d_heading-v11`, `plane3d_circle-v8`, `plane3d_racetrack-v12` and
    `plane3d_figure8-v9` fly the A320-233's 34.1 m span, the span the aspect
    ratio uses. `plane3d_racetrack`'s reference holds 4 kt under the holding
    maximum, where 5 kt was kept before, re-derived by the no-exit rule.
  - `wake_surf-v5` flies FL310 to FL350, each sortie under the heavier
    aircraft's recommended maximum altitude.
  - `patrol-v8`, `patrol_range_bearing-v8` and `formation-v7` move with the
    scripted airliner lead's new TECS constants.
- `hvac` is now `hvac-v7`: the office keeps a working week. Saturday and
  Sunday are unoccupied and priced at the valley rate all day, as Spain's 2.0TD
  tariff prices weekends (CNMC Circular 3/2020, art. 7.3). The observation's
  price clock counts a weekend's valley hours on to Monday 08:00, so a
  controller reads the weekend coming from the current observation fields.
  Masking weekends raised hvac's suite room by +2.91 points [+2.09, +3.67] on
  fresh seeds 210 to 219, a test fixed before those runs. Upgrade note: hvac
  scores, records and the frozen `hvac-v1` numbers do not carry over; the task
  is re-recorded and frozen as `TargetGym/hvac-v2`, whose MPC on the observation
  saves +22.4 % [+14.3, +31.6] over the reference (hvac-v1: +20.5 %).
- **Breaking.** `transfer.evaluate`'s `saving` is now an estimate over the
  plant family, with a Student t interval on the plants' degrees of freedom
  (`mean`, `se`, `df`, `low`, `high`), where the saving was a `(saving,
  low, high)` tuple. Each plant's row gains `saving`, paired with the reference on that
  plant, and the report gains `saving_conditional`, `saving_median`,
  `saving_worst` and `trips` (the worst plant in that plant's worst
  scenario). Upgrade
  note: `saving, low, high = report["saving"]` becomes `s =
  report["saving"]` with `s.mean`, `s.low` and `s.high` (#439).
- **Breaking (recorded results).** Transfer v2 plants: an actuator error acts
  on the clipped command, the reactor's dilution and boration valves each
  have a dead band, a sensor lag is a first-order response, an integer field
  rounds to whole steps, the crane's dev plants carry the rigging, and
  unstable_cstr's pressure entry is left out. Every transfer record made
  before v2 reads stale, by name, until the v2 re-record, and a record now
  names the environment version the record ran on (#435, #440). Upgrade
  note: a hidden-plant number quoted from 0.9 does not carry over; run the
  number again on this version.

- `certified.gap(task, policy, scenario, plant=plant)` takes the plant by
  name, as `certified.value` does. The 0.9 form `gap(task, policy, plant,
  scenario)` still runs, with a DeprecationWarning.
- `certified.AUTO` is set from measured comparisons
  (`evidence/certified_compare`); `wind_turbine`'s default is now `"mc"`, so
  its value carries a standard error. Defaults also move on `plane`,
  `plane3d_racetrack`, `battery`, `boiler_drum`, `unstable_cstr`,
  `glass_furnace` and `ph_neutralization`'s bad_day. Upgrade note: a value
  on `method="auto"` for these tasks runs another estimator than in 0.9; pass
  the 0.9 method by name to reproduce a 0.9 number.
- RQMC values draw each replicate from its own block of seeds, so a suite's
  error comes from aligned per-replicate sums; RQMC numbers differ from 0.9's within
  the numbers' error.

- `certified` refuses calls it cannot answer correctly (ValueError): a
  `seed` outside `[0, certified.MAX_SEED]` (42 848, past which keys wrap at
  2^32), `start_value` on a task whose edge charge is credited, params with
  `continuing=False` in the state values and the `Evaluator`, a ratio
  over a denominator of 0, `start_value` with `charge=False`, and
  `sample(draws=)` given a log that holds fixed a reset draw the run uses.
- `certified.across` takes its `df` by Welch-Satterthwaite over the spread
  between plants and the shared noise, no longer the number of plants less
  one. Upgrade note: family intervals widen where the shared noise dominates
  on few blocks (a recorded family interval changes at its next re-record).
- `certified.differential` warns before the scored window's start, where a
  critic trained on the reward counts steps the state value leaves out.

- Fingerprints hash every name in a module's source and every nested field of
  the params, so a renamed constant or a moved nested parameter now moves the
  stamps that the module or the parameter feeds. Every task keeps the version
  number the task had: proof `digest-v2` (`scripts/prove_identity.py`) shows each
  task's traced programs and episodes bit-identical before and after the change,
  and all 26 tasks are re-stamped in place, with the proof named in each stamp
  note. The owner's amended freeze rule of 2026-12-25 allows this re-stamp. On
  `wind_turbine`, the expert's programs with traced params fail to trace on both
  trees, because the expert calls `np.exp` on the expert's params; the owner
  accepted the wind re-stamp with this caveat in the wind stamp note.

- `tg.make(task)` gives the heaviest scenario on a scored task, the scenario
  with the largest share of operating time; other tasks keep their default.
  `tg.list_scenarios(task)` gives the score's weights. `tg.score` returns
  `episodes` and `trip_split`, and `scorecard.trip_split` is public (#433).
- `learned.train`, and with it `scripts/record_v1.py <task> --lines ppo,sac`,
  follows the RL recipe: the environment is
  `target_gym.wrapper.make_training(task)`, gamma is `1 - 1/(10 T)` with T from rl-protocol section 6 (0.99 where the
  table has no T), and agent seeds run from 10 to 39. Ajax is pinned at 0.9.0
  in the `learning` group (#432).

### Added

- A v1 record's expert and MPC lines carry the fingerprint of the code each
  line ran (`"fingerprint"`). `v1.stale_lines` lists the lines whose code
  moved since the lines were recorded. The records check fails on such a
  line, and the results page shows the line as not current. An identity
  proof's re-stamp carries a line's fingerprint like any other stamp. The
  existing lines were stamped from the commits the lines were recorded at,
  carried through the three identity proofs on file
  (`evidence/line_stamps/`). Eight lines read stale: the MPC lines of distillation, hvac,
  overhead_crane, plane, reactor, unstable_cstr and wind_turbine, and
  wind_turbine's expert line.
- The transfer confirmation guards against honest slips, not a determined
  cheater (owner, 2026-12-28). `record_transfer.py claims` fixes the drand
  round itself, the first round more than a day after the claims are written;
  `beacon` needs the claims committed before the round is out and reads the
  first relay that answers; `confirm` runs offline (`--refetch` checks the
  stored round against a relay), refuses claims judged by changed
  confirmation code (the claims store its digest), and logs every attempt,
  a refusal included, in `confirmation/attempts.json`. A new attempt goes
  into `claims-2.json`, and the results list the earlier attempts. `study`
  and `merge` refuse unstamped runs without `--commit`.
- `transfer.randomized(task, level=1)` draws dev-split plants inside
  `jax.jit` and `jax.vmap`, for training on randomised plants while the test
  plants stay held out; the test split's figures are labelled exploratory
  until a fixed confirmation (#440).
- `transfer.evaluate` reports `shared`, the noise the plants share against
  the spread between them, and `saturated`, where three or more plants share
  one saving; `scripts/record_transfer.py claims`, `beacon` and `confirm`
  run the confirmation of the test split by claims judged with Holm's
  procedure on a seed from a public drand round (#444, #446).
- `tg.cite(task)`: what a result on a task cites, with the package version
  beside it. A frozen task gives its Gymnasium ID, as `v1.gym_id` gives it;
  any other task gives its development stamp, written `<task>-dev<N>`.
- `episodes={scenario: n}` in `certified.value`, `gap` and `Evaluator`.
- `certified.combine`, `certified.ratio` and `certified.across`: sums,
  ratios (a saving is `1 - ratio`) and family means over sampled plants, with
  aligned standard errors and degrees of freedom.
- `certified.joint_draws` and `certified.sample(..., draws=)`: one design
  run pairs with every plant under RQMC, plants that keep the reset reading
  included.
- `charge=False` in `certified.value_at`, `values_at` and `StateEvaluator`:
  the remaining scored cost without the edge charge, which a critic trained
  on the reward sees.
- `certified.across_parts(values)`: a family mean's error split into the
  spread between plants and the noise they share.
- `certified.episode_key(state)`: a key of the episode's own for a policy
  that draws action noise, read in the policy's `start`.
- `Value.weights`: the weights a suite gave its scenarios. Two suites that
  mix MC and RQMC scenarios (glass_furnace, battery) now pair scenario by
  scenario in `combine` and `ratio`, so their error is smaller and still
  valid.

- A frozen task whose tree moved is frozen as the task's next version with
  `scripts/freeze_v1.py <task> --next-version`, in
  `src/target_gym/data/v1/<task>-v<n>.json`. The new version retires the old
  one: `gymnasium.make` on the retired ID raises `target_gym.v1.TaskRetired`.
  The error names the new ID and the release line (for example target-gym 0.9.x)
  that still runs the old one. The retired manifest stays as the record of what
  the retired ID ran. `v1.frozen()` lists the current version of each task, and
  `v1.superseded()` lists the retired manifests.

### Removed

- `EnvSpec.expert_degraded` and `EnvSpec.mpc_degraded`, which were None on
  every registered task (#409).

### Fixed

- plane_sine's full-state MPC (`target_gym.plane.oracle`, the MPC
  `measure_hold` runs) smooths each site by the width recorded under the
  site's own name (issue 479). The widths file keeps the sites sorted, and
  `plane_step` reads the widths in `SITE_NAMES`' order. Since 481fee80 added
  `protection` last, every site from `separation` on took another site's
  width, and the surface rate limit's wide width all but froze the stick
  in the plan. The edit moves the oracle and MPC-line stamps of plane,
  plane_energy and plane_sine. plane's v1 MPC line never runs this model
  and takes an identity-proof re-stamp. The plan still drifts from the
  env with the right widths, through the protection site's width (issue
  479, open).
- `scorecard.host_episode`, and with it a host policy's `tg.score` line and
  `certified` value, runs each seed on the parameters `params_for_seed` makes
  for that seed, as the compiled runner does. On compressor_surge a host
  episode drew the machine over the whole range instead of in the seed's
  tenth, so a host policy's seed-set value did not match the compiled path
  seed by seed. No stored figure is edited here. The stored compressor_surge
  MPC line (`unscored_lines`, run on the host on seeds 200 to 203) predates
  the fix, and is recorded again below.
- compressor_surge's observation-only MPC line (`unscored_lines`) is recorded
  again on the fixed host path (64226138), the line's 12 episodes on bob
  (the owner's choice, 2026-12-29). J moves from 3.40857 to 3.40878 (+0.0002,
  about 0.003 of the line's se), and the saving stays -11.2 %, its interval
  now [-14.9, -6.7] (was [-15.3, -5.9]). Per scenario: normal 1.1168 to
  1.1183, slow_approach 11.5020 to 11.4976, fast_approach 12.7852 to 12.7804.
  No episode trips. The run also differs from the old one in host (bob, not
  flanders) and stack (JAX 0.6.2 on Python 3.13, not JAX 0.11.2 on Python
  3.12); the reference's J moves by under 1e-7, so the stack's share is small.
- `certified.value`, `sample` and `gap` on compressor_surge, under `mc` or
  `rqmc` without `seeds=`, draw each episode's machine over the whole range
  instead of in the seed's tenth (`params_for_seed`). A count off a multiple
  of ten weighed the first tenths more than the rest. Named seeds
  (`seeds=`, `seed_set`) keep the protocol's tenths. `scorecard.rollouts`
  takes `seed_params=False` to run every seed on the params as given.
  The published compressor_surge figures move: the reference's suite value
  by 0.67 se (3.11902 to 3.11969), fast_approach by 1.4 se (12.39525 to
  12.40866), with a larger se there (0.00974 to 0.01402), the strata's
  variance gain lost; normal and slow_approach are unchanged. The owner
  accepted the change and the regenerated `value_oracles.json` (2026-12-28).
- `certified.value`, `sample` and `Evaluator` refuse a count below one
  episode with a plain message; numpy's concatenation error surfaced before.
  `certified.sample` under `auto` runs the points of the task's pick without
  its refinement (`rqmc` for `rqmc+anti` or `rqmc+kl`); before, `sample`
  refused under its own default on hvac, distillation normal, plane_energy
  and compressor_surge normal. A refinement asked by name is refused naming
  the method to pass. The docs now say that `value` and an evaluator do not
  pair on common random numbers under MC, and what a sum or ratio mixing a
  seed-set value with an estimate means. `docs/value-oracle-costs.md` names
  plane3d_racetrack as the one plane3d task that credits the edge charge.
- `certified.Evaluator(method="seed_set")` is refused with a pointer to
  `value(..., method="seed_set")`, which runs the seed set; the docs said the
  evaluator ran the seed set when asked by name. The evaluator's refusal of an
  unknown method no longer lists `'seed_set'`. A `'+kl'` method off its tasks
  (`mc+kl`, or a task without slow noise) is refused naming the tasks where
  `'+kl'` runs (hvac). In `docs/certified-evaluation.md`, the compile and run
  times of cement_kiln, boiler_drum and the reactor and cstr's RQMC error
  spread now match `target_gym/data/value_oracles.json`. The wind_turbine
  seed-set claim, which no shipped data supports, is gone.
- A checkpointed host episode of a reference built from closures (cstr, hvac,
  battery, boiler_drum, ph_neutralization and glass_furnace) no longer crashes at
  the episode's first save. The reference's controller held the controller's step
  closure as a static field, so the save pickled the controller whole and failed.
  The save now keeps an unpicklable value through the value's parts, and the
  episode resumes bit-identical. A save that still holds something unpicklable raises
  `checkpoint.CannotSave`, naming the part that fails.
- `certified`'s refusals name what to pass: an unknown method lists every
  form `value` takes (`'mc'` or `'rqmc'`, with `'+anti'` or `'+kl'`,
  `'seed_set'`, `'auto'`), and an RQMC count that does not split into nets
  of 2^k names the smallest one above it that does. The `resample_noise`
  docstrings and docs say that the first action reads the given `obs` with
  the state's own noise, so a reading held across `t` can change inside its
  hold. The state-value cost table in `docs/certified-evaluation.md` now
  gives the cost page's measured figures and links to that page.
- `certified.value_at`, `values_at` and `StateEvaluator` with
  `resample_noise=True` now also draw a hidden plant's own noise operators
  afresh in each run: the plant's noise key, kept in the state's memory, is
  folded from each run's fresh `sensor_key`. Before, every run from a state
  shared that plant's noise path (the racetrack plants' GPS noise,
  boiler_drum's drum-level noise), against the documented contract. Values
  with the default `resample_noise=False` are unchanged.
- `transfer.evaluate` and `scripts/record_transfer.py` pair each hidden
  plant with the design model under RQMC when a plant's memory keeps the
  reset reading (every level-1 plant of cstr and overhead_crane failed);
  a policy run on the host runs the design and each plant once; and
  `transfer.evaluate` reports `saving_note` instead of failing when the
  reference costs exactly 0 on a plant (#441).

- An antithetic pair mirrors its first reading too, so a reading held across
  steps keeps one draw in both rollouts.
- A reset draw counts as observation-only only if moving it leaves the reset
  state unchanged; under RQMC a hidden plant pairs with the design model on
  the draws inert on both.

- `overhead_crane` renders its clip, and `env.save_video` works on it. Every
  environment now takes `save_video` from `RegistryExperts`, which no
  fingerprint hashes, so `overhead_crane-v1` is unchanged.
- `wind_turbine`'s oracle now keeps the overspeed supervisor under the supervisor's level in
  an extreme gust (#377). The oracle's limit row reads the supervisor's whole
  rule: the run-on look-ahead next to the speed-and-acceleration margin. The
  row's look-ahead sizes the design gust by the run's own turbulence intensity,
  where the planner's zeroed copy had assumed no gust could come. The plant
  and `wind_turbine-v1` are unchanged. The observation-only MPC line uses the
  same row, so wind's MPC line and wind's room move at the re-record that follows
  the record-digest migration, and the room is re-published then.
- `score_policy` reported `plane3d_racetrack`'s altitude band as RVSM's +-65 ft.
  The hold flies below RVSM airspace and has scored the ACS holding band of
  +-100 ft since `plane3d_racetrack-v8`, so the report now gives +-100 ft. The
  band is a report and moves no score or record.

## [0.9.0] - 2026-12-22 (beta)

0.9.0 is a beta, as 0.8.0 was. The scored suite grows from five tasks to eleven:
`glass_furnace`, `overhead_crane`, `plane3d_racetrack`, `plane`, `cement_kiln`
and `unstable_cstr` join `hvac`, `cstr`, `reactor`, `wind_turbine` and
`distillation`. The five tasks scored in 0.8.0 do not change: their plants,
scores, references and records are the ones 0.8.0 shipped, so a number quoted on
them still holds.

Hidden plants with a transfer record, and a certified value, now cover 23 of the
26 tasks, up from the five scored ones in 0.8.0. `first_order`, `formation` and
`wake_surf` are parked from that track, each with its reason on its page. Long
recording runs resume where they were killed.

Fourteen tasks outside the 0.8.0 suite change version, and two of them change
shape; the upgrade notes below list what breaks. What a scored
number can and cannot tell you is on
[Known limits](https://yannberthelot.github.io/TargetGym/latest/known-limits/).

### The scored suite

| Task | Gymnasium ID | Card | Room: the MPC on the observation, against the reference | In |
|---|---|---|---|---|
| `hvac` | `TargetGym/hvac-v1` | [hvac](https://yannberthelot.github.io/TargetGym/latest/cards/hvac/) | +20.5 % [+16.5, +24.4] | 0.8.0 |
| `cstr` | `TargetGym/cstr-v1` | [cstr](https://yannberthelot.github.io/TargetGym/latest/cards/cstr/) | +14.1 % [+10.2, +17.7] | 0.8.0 |
| `reactor` | `TargetGym/reactor-v1` | [reactor](https://yannberthelot.github.io/TargetGym/latest/cards/reactor/) | +68.6 % [+53.2, +71.7] | 0.8.0 |
| `wind_turbine` | `TargetGym/wind_turbine-v1` | [wind_turbine](https://yannberthelot.github.io/TargetGym/latest/cards/wind_turbine/) | +64.9 % [+53.1, +71.4] (seeds 200 to 203) | 0.8.0 |
| `distillation` | `TargetGym/distillation-v1` | [distillation](https://yannberthelot.github.io/TargetGym/latest/cards/distillation/) | +6.6 % [+6.6, +6.7] | 0.8.0 |
| `glass_furnace` | `TargetGym/glass_furnace-v1` | [glass_furnace](https://yannberthelot.github.io/TargetGym/latest/cards/glass_furnace/) | +2.4 % [+1.2, +3.5] | 0.9.0 |
| `overhead_crane` | `TargetGym/overhead_crane-v1` | [overhead_crane](https://yannberthelot.github.io/TargetGym/latest/cards/overhead_crane/) | +17.3 % [+13.5, +23.4] (seeds 200 to 203) | 0.9.0 |
| `plane3d_racetrack` | `TargetGym/plane3d_racetrack-v1` | [plane3d_racetrack](https://yannberthelot.github.io/TargetGym/latest/cards/plane3d_racetrack/) | +3.0 % [+2.7, +3.2] (seeds 200 to 203) | 0.9.0 |
| `plane` | `TargetGym/plane-v1` | [plane](https://yannberthelot.github.io/TargetGym/latest/cards/plane/) | +0.32 % [+0.26, +0.38] (seeds 200 to 203) | 0.9.0 |
| `cement_kiln` | `TargetGym/cement_kiln-v1` | [cement_kiln](https://yannberthelot.github.io/TargetGym/latest/cards/cement_kiln/) | +12.3 % [+6.3, +17.6] | 0.9.0 |
| `unstable_cstr` | `TargetGym/unstable_cstr-v1` | [unstable_cstr](https://yannberthelot.github.io/TargetGym/latest/cards/unstable_cstr/) | +83.0 % [+76.6, +89.1] (seeds 200 to 203), in kg of polymer | 0.9.0 |

The room is read as in 0.8.0: the saving over the frozen reference of an MPC
that reads only the observation, on the scoring seeds 200 to 209, or 200 to 203
of each scenario where the row says so, with a 95 % interval. It is an upper
bound on what a deployed controller would gain, since the MPC plans on the
task's own model. PPO and SAC, 30 runs each of about 200,000 steps, lose to the
reference on every frozen task but `cement_kiln`, where PPO saves 10.1 %
[+4.8, +16.0] with no trip.

### Upgrading from 0.8.0

0.9.0 breaks code and results written for 0.8.0 in the ways below. None of them
touches the five tasks scored in 0.8.0.

- **`tg.FLAGSHIP` names eleven tasks, not five.** Code that loops over it now
  runs the six new scored tasks too.
- **Fourteen tasks change version.** A number recorded on a 0.8.0 version does
  not describe its 0.9.0 version: run it again there. Two tasks change shape,
  and a policy trained on either must be rebuilt and retrained.

| Task | 0.8.0 | 0.9.0 | Observation | Action | Status in 0.9.0 | What changed |
|---|---|---|---|---|---|---|
| `glass_furnace` | v6 | v7 | (13,) to (16,) | (1,) to (4,) | scored, `TargetGym/glass_furnace-v1` | boost, port tilt and cullet share added; the gas's heating value read; CO2, electricity, cullet and crown wear priced |
| `patrol_range_bearing` | v6 | v7 | (21,) to (24,) | (3,) | Extra | the lead read over ADS-B In; observations 21 to 23 are its broadcast ground velocity |
| `cement_kiln` | v5 | v6 | (8,) | (2,) | scored, `TargetGym/cement_kiln-v1` | scored in euros; observation 7 is the day's free-lime limit |
| `unstable_cstr` | v7 | v8 | (3,) | (1,) | scored, `TargetGym/unstable_cstr-v1` | scored in kg of polymer |
| `plane` | v7 | v8 | (12,) | (2,) | scored, `TargetGym/plane-v1` | the A320-233 envelope chart, two mountain-wave scenarios, the window's end charge, the attitude loop's gain |
| `plane3d_racetrack` | v10 | v11 | (25,) | (3,) | scored, `TargetGym/plane3d_racetrack-v1` | the aircraft family's changes |
| `plane_energy` | v10 | v11 | (12,) | (2,) | under review | the A320-233 envelope chart, the attitude loop's gain; the expert levels off as AIM 4-4-10 asks |
| `plane_sine` | v6 | v7 | (12,) | (2,) | under review | the A320-233 envelope chart, the attitude loop's gain |
| `plane3d_heading` | v9 | v10 | (19,) | (3,) | under review | the aircraft family's changes |
| `plane3d_circle` | v6 | v7 | (17,) | (3,) | Extra | the aircraft family's changes |
| `plane3d_figure8` | v7 | v8 | (21,) | (3,) | Extra | the aircraft family's changes |
| `patrol` | v6 | v7 | (26,) | (3,) | Extra | the aircraft family's changes |
| `formation` | v5 | v6 | (74,) | (9,) | Extra | the aircraft family's changes |
| `wake_surf` | v3 | v4 | (26,) | (3,) | under review | the aircraft family's changes |

  The aircraft family's changes are in its section below, and each stamp's note
  in `src/target_gym/data/env_versions/` says what moved.
- **`compressor_surge`'s expert has new speed gains** and keeps its version
  (`compressor_surge-v5`): a number quoted for its expert or its frozen
  reference on 0.8.0 is out of date
 .
- **`overhead_crane` is new** in 0.9.0, so nothing of it breaks.

### glass_furnace joins the scored suite, frozen as `TargetGym/glass_furnace-v1` (2026-12-14)

- `glass_furnace` is a scored task (`tg.FLAGSHIP`), frozen on `glass_furnace-v7`.
  Its reference is the reference ladder's `cascade` rung, frozen in the package.
- Its v1 record holds five lines on seeds 200 to 209 of each scenario, all on
  Python 3.14.10 and JAX 0.11.2. The observation-only MPC, a particle filter on
  the plant under the library's planner, saves 2.4 % [+1.2, +3.5] over the
  reference with no trip. Doing nothing costs 58.7 % more, SAC 178 % more and
  PPO 612 % more. See its [card](docs/cards/glass_furnace.md).

Upgrade notes: `gymnasium.make("TargetGym/glass_furnace-v1")` gives the episode
its score runs. A change to the task now becomes `glass_furnace-v2` beside it.

### `glass_furnace-v7`

- **Breaking.** `glass_furnace-v7` replaces the `glass_furnace-v6` that 0.8.0
  shipped. The action has four entries: the fuel valve, the electric boost, the port
  tilt and the cullet share drawn from a silo. The observation has 16 channels, and
  channels 0 to 12 keep their indices. The bill adds CO2, electricity, the cullet
  credit and crown wear. The plant also sub-steps where its along-tank Courant
  number passes 1.
- **The gas's heating value is read.** Observation 15 is the net heating value from
  the plant's process gas chromatograph, in MJ/kg. A result arrives every 4 min and
  reports the sample taken at the start of its cycle, with a scatter of 0.025 %.
  Sources are in `glass_furnace/REALITY.md` section 1.
- **The reference reads it too.** Its balance holds the heat as STG's energy-based
  control does on glass furnaces: the gas set point is the energy set point divided
  by the measured heating value.
- **The reference is re-frozen on v7.** The ladder keeps the cascade, and its fining
  set point moves from 0.5645 to 0.5628. Every saving on this task is quoted against
  this new comparator.

Upgrade notes: a policy trained on v6 sees three more observations and three more
actions. Rescale and retrain it.

### Long recording runs resume where they were killed (2026-12-09)

Owner, 2026-12-09: "Can we make it default to have checkpoints to prevent data
loss on long runs?" Two reboots of bob lost about 258 job-hours of runs that
kept no checkpoint.

- `scripts/record_v1.py` resumes a killed run when the same command runs again,
  as labd's `checkpoint = true` asks. Each host episode in flight, such as an
  observation-only MPC window, saves itself in `.v1_checkpoints/` about every
  20 minutes and resumes from there, bit for bit. `--episodes` keeps the
  episodes this host already saved on the tree's parts and code, and runs them
  no more. `--no-checkpoints` keeps nothing.
- A PPO or SAC line trains in eighths of its budget and saves Ajax's training
  state after each (`learned.TrainingCheckpoint`), and resumes as the same run
  never interrupted. Trained in chunks, its weights differ from one call's at
  float32 rounding (Ajax 0.5.0), so `--no-checkpoints` trains in one call as
  before.
- `benchmark.run_policy`, `runners.one_episode`, `eval.run_episode` and
  `scorecard.host_episode` take a `checkpoint`
  (`target_gym.checkpoint.EpisodeCheckpoint`), and `run_policy` also returns
  the plant's last `state`. A policy's memory is saved from its own objects,
  so no policy changes, and no stamp moves.

### Added

- `overhead_crane` joins the scored suite as `TargetGym/overhead_crane-v1`: a
  30-ton bridge crane moving its load to a set-down spot and holding it within
  4 cm, steady enough to land, scored in dollars of crane time. The MPC on the
  observation saves 17.3 % [+13.5, +23.4] over the reference (S08's shaped move
  with the camera's swing damping) on seeds 200 to 203 of each scenario, with
  no trip; PPO and SAC lose to it. Its hidden plants carry the sway camera's
  delay on every split and the payload's rigging, a double pendulum, on the
  test split only. See its [card](docs/cards/overhead_crane.md). The crane
  has no clip yet, and `env.save_video` is missing on the crane: wiring the
  crane's renderer in changes the files that fingerprint `overhead_crane-v1`,
  so the clip comes with the task's next version.
- `overhead_crane` takes any integration setting (owner, 2026-12-14, "Open the
  crane to rk4_N"): `rk4_N` runs its own ramped RK4 with N substeps, and any
  other setting goes through `integrate_dynamics`. The default stays `rk4_5`,
  bit for bit the plant it was, so `overhead_crane-v2` is re-stamped in place
  (unreleased) and the reference re-frozen with the same law. The v1 record was
  run again on the re-stamped plant and the task frozen again: the expert, the
  MPC and doing nothing reproduce their lines bit for bit. PPO and SAC trained
  in checkpointed eighths this time, where the first record trained them in one
  call, and their lines moved with that: PPO from -17,582 % to -20,002 %, SAC
  from -2,630 % to -2,012 %. PPO trained again in one call on the new plant
  gives the first record's J, 0.0250479, exactly. A learned line reproduces bit
  for bit only on its own training path, in one call or in the same chunks; the
  records since 2026-12-09 stand as trained (owner, 2026-12-15, "Accept the
  rounding").

### `plane3d_racetrack` joins the scored suite, and the aircraft versions move up one

- `plane3d_racetrack` is scored and frozen as `TargetGym/plane3d_racetrack-v1`:
  an A320 holding over a fix on the least fuel a second, at its level within
  100 ft, on the pattern and under the maximum holding airspeed. Its reference
  is its shipped L1 guidance over TECS at green dot. The MPC on the observation
  saves 3.0 % [+2.7, +3.2] of the expert's fuel on seeds 200 to 203 of each
  scenario; PPO and SAC lose to it. See its
  [card](docs/cards/plane3d_racetrack.md).
- The 2D airliner flies Airbus's A320-233 envelope chart, with two
  mountain-wave scenarios on `plane` (PR 239), and the 3D A320 takes its fuel
  law while the Hornet keeps its figure (PR 251).
- **Breaking.** 0.8.0 shipped the aircraft family's plants before these
  changes, so their versions move up one: `plane-v8`, `plane_energy-v11`,
  `plane_sine-v7`, `plane3d_heading-v10`, `plane3d_circle-v7`,
  `plane3d_racetrack-v11`, `plane3d_figure8-v8`, `patrol-v7`,
  `patrol_range_bearing-v7`, `formation-v6` and `wake_surf-v4`. Each stamp's
  note in `data/env_versions/` says what moved.
- **Breaking.** `patrol_range_bearing`'s wingman reads the lead as ADS-B In
  does (owner, 2026-12-08, "Design on ADS-B too"), where 0.8.0 had a camera's
  range and TCAS's bearing: range, azimuth and elevation are worked out from
  the lead's reports, and observations 21 to 23 are the lead's broadcast ground
  velocity (x, y, up, in m/s). The observation goes from 21 to 24 entries.
- The attitude loop's pitch integral gain is re-tuned on the A320-233 airframe
  with its fuel law, by the inner loop's own recipe: `InnerLoop.Ki_theta` moves
  from 0.0637 to 0.0318 (owner, 2026-12-15, "Ship 0.0318 now"). The versions
  above carry it, re-stamped in place since none was released, and every
  aircraft reference is re-frozen with the same law. `plane-v1` and
  `plane3d_racetrack-v1` are recorded and frozen again on it, and the
  aircraft's unscored lines and transfer records are run again.

Upgrade notes: a number quoted on one of the 0.8.0 aircraft versions does not
carry over to its new version; run it again there. A policy trained on
`patrol_range_bearing` sees three more observations: rebuild and retrain it.

### plane joins the scored suite, frozen as `TargetGym/plane-v1` (2026-12-07)

The airliner's v1 build under the task protocol, on the owner's picks of
2026-12-06 and 2026-12-07.

- `plane` is a scored task (`tg.FLAGSHIP`). Its reference is its shipped
  expert, frozen in the package. Its tie is its measured noise floor, a
  relative gap of 2.9e-2, set by the severe-turbulence scenario alone
  (`data/charter/noise_floor/plane.json`); the card reads the room from the
  headline interval.
- Its v1 record holds five lines on seeds 200 to 209, all on Python 3.14.10 and
  JAX 0.11.2. The observation-only MPC, which moves the expert's level and
  speed set points within half their bands, saves 0.32 % [0.26 %, 0.38 %] over
  the reference on seeds 200 to 203 of each scenario. Doing nothing costs
  337 % more. PPO and SAC lose by orders of magnitude, PPO with 415 trips over
  its 30 runs. These are the record on the re-tuned attitude loop (2026-12-15).
- `plane`'s window ends with its flight energy charged or credited at the
  fuel it is worth (`stored_value`, both ways), and its actuators start at
  trim. Neither moves a step, reward or observation of the design model.
- `plane_energy`'s expert levels off as AIM 4-4-10 asks (at most 1,500 ft/min
  in the last 1,000 ft). `plane_energy` stays under review.
- `target_gym.oracles.aircraft_setpoint` is the aircraft family's
  observation-only MPC. `plane` has a hidden-plant catalogue
  (`transfer.catalogues.plane`), whose plants read the bands on the
  instruments' indicated values, and `certified.AUTO` gains plane: RQMC, with
  antithetic pairs on six of its nine scenarios.
- The plant has no drag rise high in the envelope, the task's documented
  deviation (plane/PHYSICS.md, D5). The cost index and four other prices are
  unsourced, accepted by the owner and listed on the card.

Upgrade notes: `gymnasium.make("TargetGym/plane-v1")` gives the episode its
score runs. A change to the task now becomes `plane-v2` beside it. Code that
loops over `tg.FLAGSHIP` now gets `plane` too. `score_policy`'s worked example
moved to `plane_energy`.

### cement_kiln on hidden plants, with a certified value (2026-12-07)

- `transfer.catalogue("cement_kiln")` lists eleven errors, each sourced or
  marked as ours: five readings' biases, the lab's free-lime delay, the coal
  feed's lag and, on test plants only, its dead band; the secondary air's and
  the hot meal's sourced spreads; and the hot meal 50 to 100 K hotter than the
  design's 800 C, held by `transfer.hidden.cement_kiln`.
- A hidden kiln is lined out where it can run: where its nominal coal would
  leave it past a trip (a cooler drawn near 800 C leaves over 5 % free lime),
  its reset lines it out at the coal that gives the design reset's free lime.
  Elsewhere its reset is the design's own.
- Its transfer record (`data/transfer/cement_kiln.json`) gives the
  reference's gap at the median plant: +25 % on dev and +33 % on test at level
  1, with no trip, and +59 % and +155 % at level 3, where the reference trips
  in 1 to 40 % of the episodes on 10 of the 16 plants (the task page says
  where).
- `certified.value` runs it on plain MC (`AUTO`): 1 % of the value in about
  50 episodes, with no trip in a census of 4,096.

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

### cement_kiln-v6: a score in euros on the day's free-lime limit (2026-12-05)

The owner un-paused the kiln for v1 (2026-12-05). 0.8.0 shipped `cement_kiln-v5`.
Breaking for `cement_kiln`:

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

### Hidden plants and a certified value for unstable_cstr (2026-12-08)

The lens program (owner, 2026-12-07): every task gets a hidden plant and a
cheap certified value, or is parked.

- `transfer.catalogue` covers `unstable_cstr`, with a page in
  `docs/transfer/` and a transfer record in `data/transfer/`. Every magnitude
  is sourced: the zone thermocouple's tolerance classes, a high-pressure
  probe's time constant (test only), the initiator pump's accuracy, the
  operating pressures of an autoclave line, and Caliani et al.'s mixing fit.
- Its documented deviation is a hidden environment, bit-identical to the
  design model at its defaults: Chan et al.'s mixed zone with a plug-flow tail
  and a recycle (D1), lined out at its own steady state at each reset.
- The reference passes the record's gates and no plant trips, but the median
  plant is off grade 7.1 % of the time at level 1 on dev against 0.8 % on the
  design, and over 90 % at level 3. A thermocouple bias past the 1 K band, and
  a tail of about 0.2 or more that the reference's frozen initiator bias
  quenches, set the gap.
- `certified.AUTO` measures `unstable_cstr` at `rqmc`.

### unstable_cstr joins the scored suite in kg of polymer, frozen as `TargetGym/unstable_cstr-v1` (2026-12-07)

The owner's picks of 2026-12-06 ("One more search, else kg"; item 5, "No
amendment, report the gap"). The task was Extra from 2026-11-15, since its room
was the value of a perfect state reading. On the operator's job, polymer on
grade, the observation-only MPC finds room that the observations reach.

- `unstable_cstr` is the sixth scored task (`tg.FLAGSHIP`), frozen as
  `TargetGym/unstable_cstr-v1`. Its reference is the reference ladder's
  `feedforward` rung, frozen in the package.
- Its score is in kg of polymer a step. Each second with the zone more than
  1 K from its setpoint loses the second's design production, 0.959 kg. A trip
  vents the reactor and loses a day of it, 82.9 t. No open price for off-grade
  LDPE was found, so the score counts kilograms, not money. The 1 K band is the
  project's own, bracketed by a patent (its `PHYSICS.md`, section 6).
- Every line was recorded on Python 3.14.10 and JAX 0.11.2. The
  observation-only MPC saves 83.0 % [76.6 %, 89.1 %] over the reference on seeds
  200 to 203 of each scenario, with no trip. Doing nothing, PPO and SAC cost far
  more than the reference and trip.
- Its noise floor is 0: the host `pid` slot and the jitted expert cost the same
  on every scoring seed.

Upgrade notes: `unstable_cstr`'s reward is now the kg of polymer lost a step,
and its reference, records and card are new. 0.8.0 shipped `unstable_cstr-v7`,
so the task is `unstable_cstr-v8`. Its charter-era records are superseded by the
v1 record.

### compressor_surge's expert re-tuned (2026-12-14)

- **Breaking (recorded results).** The speed loop's recipe no longer takes its
  gain from a runaway fit, so `compressor_surge`'s expert has new speed gains:
  `kp_speed` 0.094284 to 0.051091 and `ki_speed` 0.037217 to 0.016306 at level
  1, with the 0.5x and 2x files re-run the same way. The surge loop's gains and
  the plant do not move, so the task keeps its version.
- The frozen reference was frozen again with the same law, and the transfer
  record was run again with AUTO. The reference's design cost reads
  3.116 ± 0.0018 a step (was 3.111 ± 0.0065), its gaps move by 0.06 points at
  most, and both gates pass. The expert's design cost moves from 3.855 to 3.821.

Upgrade notes: a number quoted for `compressor_surge`'s expert or its frozen
reference on 0.8.0 is out of date; run it again. The task keeps its version,
`compressor_surge-v5`, since its plant does not move.

### Hidden plants and certified values for compressor_surge and ph_neutralization (2026-12-08)

The lens program (owner, 2026-12-07): every task gets a hidden plant and a
cheap certified value, or is parked.

- `transfer.catalogue` covers `compressor_surge` and `ph_neutralization`, each
  with a page in `docs/transfer/` and a transfer record in
  `data/transfer/`. Every magnitude is sourced: transmitter, flow-meter and
  electrode accuracies from vendor sheets and McMillan, valve dead bands, the
  compressor's cited valve dead time and surge-line ranges.
- Each has a documented deviation as a hidden environment, bit-identical to the
  design model at its defaults: the compressor's plenum at a share of its
  isentropic discharge temperature (D3), and pH's electrodes coated to a slower
  lag (D1).
- The reference passes the record's gates on both. Its median gap at level 3
  on the test plants is +12 % on the compressor and +2.9 % on pH, set by the
  test plants' valve dead bands. No plant trips.
- `certified.AUTO` measures `compressor_surge` at `rqmc+anti` on normal days
  and `rqmc` on the approaches, and `ph_neutralization` at `rqmc+anti`.
- `first_order` is parked from the transfer track under reason (a), with its
  measurement in its `PHYSICS.md`: no sourced error belongs to it as a plant.

Upgrade notes: none. No task's plant, score or reference changes, and no
fingerprint moves.

### boiler_drum, four_tank and battery on hidden plants, with certified values (2026-12-07)

The three Extra tasks get the transfer track and the certified evaluator.
They stay unscored.

- Each has a frozen reference, its charter's kept rung (`tg.make_reference`):
  the boiler's cascade, and a PI on four_tank and on the battery.
- Each has a sourced catalogue (`transfer.catalogue`) with one documented
  deviation in `transfer.hidden`. The boiler's feedwater runs up to 25.6 K
  colder, as with its HP heaters out. The four-tank pumps' gains move toward
  Johansson's second identification. The battery's capacity fades by up to 25
  points, within what a unit holding its contract both ways can lose.
- Each has a transfer record, and the gates pass on all three. The boiler's
  reference costs GBP 112 a year on the design model and GBP 590 to 1,260 at
  the median level-1 plant. four_tank's worst plant costs it up to 20 % more,
  and the battery's up to 18 % more at level 3. None trips at level 1.
- `certified.AUTO`: rqmc on the boiler and four_tank. On the battery,
  mirrored pairs on its price days and rqmc on the others. A census of 4,096
  episodes per scenario saw no trip.

## [0.8.0] - 2026-12-10 (beta)

0.8.0 is a beta, and the first release with a scored suite. A scored task is
frozen as `TargetGym/<task>-v1`: its plant, its score and its reference
controller are fixed in the package, and a task card says what the job is, what
each trade-off costs, and how each baseline did. The other tasks still run
through `tg.make` and ship registered, not scored: no result is published for
them.

Every one of the 25 tasks changed since 0.7.0, so no number recorded on 0.7.0
describes a task of 0.8.0. What a scored number can and cannot tell you is on
[Known limits](https://yannberthelot.github.io/TargetGym/latest/known-limits/).

### The scored suite

| Task | Gymnasium ID | Card | Room: the MPC on the observation, against the reference |
|---|---|---|---|
| `hvac` | `TargetGym/hvac-v1` | [hvac](https://yannberthelot.github.io/TargetGym/latest/cards/hvac/) | +20.5 % [+16.5, +24.4] |
| `cstr` | `TargetGym/cstr-v1` | [cstr](https://yannberthelot.github.io/TargetGym/latest/cards/cstr/) | +14.1 % [+10.2, +17.7] |
| `reactor` | `TargetGym/reactor-v1` | [reactor](https://yannberthelot.github.io/TargetGym/latest/cards/reactor/) | +68.6 % [+53.2, +71.7] |
| `wind_turbine` | `TargetGym/wind_turbine-v1` | [wind_turbine](https://yannberthelot.github.io/TargetGym/latest/cards/wind_turbine/) | +64.9 % [+53.1, +71.4] (seeds 200 to 203) |
| `distillation` | `TargetGym/distillation-v1` | [distillation](https://yannberthelot.github.io/TargetGym/latest/cards/distillation/) | +6.6 % [+6.6, +6.7] |

The room is the saving over the frozen reference of an MPC that reads only the
observation, on the scoring seeds 200 to 209, with a 95 % interval. It is an
upper bound on what a deployed controller would gain, since the MPC plans on the
task's own model. wind_turbine's MPC ran on seeds 200 to 203 of each scenario,
since a window takes it 5 to 11 h on one CPU. PPO and SAC, 30 runs each of
about 200,000 steps, lose to the reference on every frozen task; their lines
are on the cards.

- **`tg.FLAGSHIP`** names the scored tasks.
- **`gymnasium.make("TargetGym/<task>-v1")`** gives a frozen task's scored
  episode, on its heaviest scenario, or another with `scenario=`. Importing
  `target_gym` registers them.
- **`tg.score(name, policy)`** runs the comparison a scored number comes from:
  every scenario at its share of operating time, on the scoring seeds, with the
  frozen reference run beside the policy on the same seeds. It returns the
  saving over the reference (`saving`), its interval (`saving_ci`) and one row
  per scenario (`scenarios`), with the task's recorded baselines and room
  beside them (`lines`), as its card shows them. A list of policies is read as
  one per training run. It refuses a task outside the suite.
- **`tg.make_reference(name)`** is that reference, stepped as an expert is.
- **A frozen task does not change.** A change to it becomes `<task>-v2` beside
  it. The version stamps the environments carry (`hvac-v6`, `reactor-v10`) are
  development stamps that count code changes; cite the frozen ID.
- **Registered, not scored.** The other tasks have the same interface and ship
  their controllers. Each page says where the task stands: under review, Extra
  (kept, with its reason, never scored) or a test fixture. Their recorded rows
  stay in `src/target_gym/data/` and are no longer kept current.
  `tg.score_policy` compares a policy with a task's shipped expert on any task.

### Upgrading from 0.7.0

0.8.0 breaks code and results written for 0.7.0 in the ways below.

#### Every task changed

Each task's version went up, and most observation and action shapes changed.
Rebuild a policy on the new shapes and retrain it; a number published on 0.7.0
does not describe these tasks. The sources, and which figures are ours, are in
each task's `PHYSICS.md`.

| Task | 0.7.0 | 0.8.0 | Observation | Action | Status in 0.8.0 |
|---|---|---|---|---|---|
| `reactor` | v3 | v10 | (4,) to (16,) | (1,) to (3,) | scored, `TargetGym/reactor-v1` |
| `hvac` | v2 | v6 | (7,) to (12,) | (1,) | scored, `TargetGym/hvac-v1` |
| `cstr` | v3 | v8 | (3,) to (5,) | (1,) to (2,) | scored, `TargetGym/cstr-v1` |
| `wind_turbine` | v2 | v6 | (5,) to (8,) | (2,) | scored, `TargetGym/wind_turbine-v1` |
| `distillation` | v3 | v9 | (7,) to (8,) | (2,) | scored, `TargetGym/distillation-v1` |
| `ph_neutralization` | v2 | v6 | (3,) to (8,) | (1,) to (2,) | under review |
| `compressor_surge` | v2 | v5 | (7,) to (8,) | (2,) | under review |
| `glass_furnace` | v2 | v6 | (5,) to (13,) | (1,) | under review |
| `cement_kiln` | v3 | v5 | (8,) | (2,) | under review |
| `plane` | v2 | v7 | (10,) to (12,) | (2,) | under review |
| `plane_energy` | v4 | v10 | (10,) to (12,) | (2,) | under review |
| `plane_sine` | v2 | v6 | (10,) to (12,) | (2,) | under review |
| `plane3d_heading` | v4 | v9 | (15,) to (19,) | (3,) | under review |
| `plane3d_racetrack` | v4 | v10 | (21,) to (25,) | (3,) | under review |
| `wake_surf` | new | v3 | (26,) | (3,) | under review |
| `plane3d_circle` | v3 | v6 | (17,) | (3,) | Extra |
| `plane3d_figure8` | v4 | v7 | (21,) | (3,) | Extra |
| `patrol` | v3 | v6 | (26,) | (3,) | Extra |
| `patrol_range_bearing` | `patrol_bearing_only` v3 | v6 | (21,) | (3,) | Extra |
| `formation` | v2 | v5 | (74,) | (9,) | Extra |
| `boiler_drum` | v2 | v6 | (7,) to (12,) | (2,) | Extra |
| `four_tank` | v3 | v7 | (6,) | (2,) | Extra |
| `unstable_cstr` | v2 | v7 | (4,) to (3,) | (1,) | Extra |
| `battery` | v2 | v6 | (5,) to (17,) | (1,) | Extra |
| `first_order` | v3 | v5 | (2,) | (1,) | test fixture |

What changed on every task:

- **Observations come through noisy instruments**, with their scatter, digital
  steps, lags and dead times, and experts read them too. The reward, trips and
  the score stay on the true state, and oracles read the exact state.
  `sensor_noise_scale=0` removes the noise only; `base.true_obs(state, params)`
  gives the plant as it is. `info["measured_reward"]` is the cost a plant could
  compute from its own sensors, for a learner to train on.
- **Actuators have dynamics.** Each plant sets its actuators' rate limits and
  lags, so the output follows the command, and `info["applied_action"]` reports
  what the actuator did. `actuator_dead_band`, `actuator_stiction` and
  `action_noise` are opt-in defects, 0 by default.
- **A trip restarts the plant on the same window clock** and charges the
  restart's downtime, so every episode has the same length (`info["tripped"]`,
  `info["trip_cost"]`). Read `info["tripped"]` in any trajectory analysis.
- **`tg.make(name)` gives the scored configuration**, which for a scenario task
  is its heaviest scenario: `normal` for `ph_neutralization`,
  `compressor_surge`, `hvac` and `cstr`, `baseload` for the `reactor`. Every
  named scenario is `tg.make(name, scenario=...)`, and `tg.list_scenarios(name)`
  gives their shares of operating time. To run 0.7.0's defaults: pH's bad day is
  `scenario="bad_day"`; the compressor's wide load swings are
  `demand_range=(0.35, 0.95)`; the reactor's daily load follow is
  `scenario="edf_daily"`.
- **The scored tasks are charged in money or product**, from priced trade-offs
  listed on each card, where 0.7.0 charged a tracking error.

The largest single changes, by task:

- **`reactor`** has a steam generator, a core at a drawn point of its fuel
  cycle, and NUREG-1431's limits on axial offset, rod insertion and DNB. The
  action is `[rod demand, boron flow, turbine loading rate]`, every 30 s, and a
  policy with one output must be rebuilt. It is scored on 7-day continuing runs
  of four load scenarios, in US dollars of lost output and effluent.
- **`hvac`** heats an office through a concrete slab with a heat pump on a
  three-period tariff, scored in euros of electricity and of the occupants' work
  lost outside 21 to 26 C. The expert is an outdoor reset with indoor feedback.
- **`cstr`** is run for what it makes: two actions, cooling water and feed, the
  temperature held within 1 K by a cooling loop, and the feed cut when the
  cooling saturates. The concentration is no longer observed.
- **`wind_turbine`** reads the NREL 5 MW turbine's power curve from ROSCO's
  table, has a tower fore-aft mode and rate-limited torque, and is priced on
  lost production, tower and pitch fatigue at published costs. It was made
  certifiable before the release (2026-12-06): the certified-evaluation study
  found its expected cost decided by rare cascades of overspeed trips that the
  scoring seeds never drew.
  - A reset in a strong rotor wind balances the rotor at feather; it started at
    fine pitch and tripped again at every restart.
  - A trip keeps the turbine down for its 2 h restart, so a window holds at
    most one.
  - A smooth overspeed supervisor from about 1.10 times rated, reading the
    rotor in the free wind, feathers whatever the controller sends. Its level
    is the observation's eighth channel.
  - The reference, S1's baseline controller, was frozen again on the fixed
    plant: 6.13e-5 $ a step on the scoring seeds, with no trip. Every line was
    recorded again, and no line in the record trips.
  - CI holds doing nothing to its record on the stack that recorded it (the
    `own_stack` marker and job): its cost moves by up to 17 % between software
    stacks, so on CI's records stack it is held to its trips.

  Upgrade notes: `wind_turbine`'s observation gains a channel, the supervisor's
  level (7 to 8), and its dynamics and rewards change at every step the supervisor
  acts and at every reset in a strong wind. wind_turbine-v6 is re-stamped in place,
  since no release shipped it. The earlier v1 manifest and records are
  superseded.
- **`ph_neutralization`** has two actions, the base valve and a trim valve, a
  probe with 10 s of lag and 10 s of dead time, and a permit of pH 6 to 9.
- **`distillation`** has tray hydraulics, analysers that report a 5-minute-old
  sample every 5 minutes, and a 400-step episode.
- **`compressor_surge`** hides each episode's surge line up to 5 % right of the
  map's and charges valve wear.
- **`glass_furnace`** is a float melter scored on fuel and lost glass, with tank
  blocks that give off defects when they heat.
- **`cement_kiln`** steps its calcination exactly; its earlier step was far past
  what RK4 could follow.
- **The aircraft** fly a swept-wing A320 with a real tail and JSBSim's inertias,
  send 1 Hz bank and pitch demands to a fixed inner loop, trip on load factor,
  EAS, Mach and bank, and meet a rolling gust. `patrol`, `patrol_range_bearing`
  and `formation` fly an F/A-18 Hornet on NASA AFF's mission, in the lead's
  wake. `plane` and `plane3d_heading` charge fuel and time by a cost index, and
  `plane3d_heading` observes the heading flown.
- **`battery`** is a 4 h regulation window with rainflow cycle wear, and
  **`boiler_drum`** has rate-limited, lagged fuel and feedwater.

#### Experts, policies and scoring

- **The expert has one form, used like the environment:**
  `memory = expert.reset()` at each episode start, then
  `action, memory = expert.step(memory, obs)`, in a Python loop or under `jit`,
  `vmap` and `lax.scan`. `make_expert` returns an `Expert`. Its `.host()`,
  `.batched()`, `.act()` and `.init_state` still work and warn, and go in a
  later minor release.
- **Experts' gains are stored by noise level.**
  `make_expert(name, sensor_noise_scale=level)` takes the gains tuned at that
  level (0.5, 1 and 2 are stored) and raises for a level with none.
- **A policy reads the simulator's true state only when wrapped:**
  `tg.FullState(policy)`, with `policy(obs, state)`. Every other policy is
  called as `policy(obs)`, whatever its signature, and an unwrapped policy that
  needs two arguments is refused with a `TypeError`.
  `runners.baseline_policy(spec, "mpc")` returns a `FullState`.
- **`score_policy` takes the policy itself,** `score_policy(name, policy)`. The
  0.7.0 factory form, `score_policy(name, make_policy)`, still works and warns.
- **On a scored task, `score_policy` with its default arguments is
  `tg.score`.** Read `saving`, `saving_ci` and `scenarios` where you read
  `ratio`, `score` and `headroom`; pass `params` to keep the comparison with the
  shipped expert.
- **Elsewhere, `score_policy`'s numbers read the whole episode.** `ratio`,
  `win_rate` and `consumption_ratio` no longer drop the burn-in, so a trip in it
  counts. A seed within the task's tie tolerance is not a win
  (`charter.tie_tolerance`). On tasks charged in money or product the numbers
  read against a tracking hold are NaN. `beats_expert` is the verdict.
- **The shared PID filters its derivative,** `Kd s / (1 + T_f s)` with `T_f` a
  tenth of the derivative time. A loop built on `siso_pid`, `mimo_pid` or
  `pid_update` with `Kd` set returns different actions; no shipped expert uses
  one.
- **`suite.run_suite` runs the scored tasks** by default; name a task in
  `tasks` to run another. `suite.profile` counts a task's capability tags only
  if it is scored, and `"instability"`, `"inverse_response"` and
  `"multi_agent"` left `suite.AXES`. The capability profile page is out of the
  docs until it is rebuilt on the saving over the reference.

#### The environment's state and step

- **A state carries `sensor_key`, `actuator_held` and `sensor_history`.**
  `get_obs(state, params)` takes no key, so the same episode key gives every
  policy the same noise. A state built by hand needs none of them unless it has
  a batch axis, where `vmap` wants them batched too.
- `reward_terms` and `compute_reward_terms` take `tripped=None`, and
  `info["reward_terms"]` holds the terms of the state the reward was computed
  on, a trip's included.
- On `plane`, `plane3d`, `patrol` and `formation` an action past `[-1, 1]` acts
  as its bound, as on every other task.
- Through `make_gymnasium`, `info["last_state"]` is a plain dict of NumPy arrays.

#### Removed and renamed names

- `patrol_bearing_only` is `patrol_range_bearing`, and `PlanePatrolBearingOnly`
  is `PlanePatrolRangeBearing`: the task measures range. `tg.make` on the old
  name raises a `KeyError` naming the new one.
- The CasADi planners: `target_gym.experts.CasadiMPC`, `ShrinkingHorizonNLP`,
  `casadi_step_map`, the `IPOPT_*` and `NLP_*` constants, the per-task
  `FirstOrderCasadiMPC`, `PHCasadiMPC`, `UnstableCSTRCasadiMPC`,
  `ReactorCasadiMPC`, `HVACCasadiMPC` and `GlassFurnaceCasadiMPC`, and the step
  maps `cstr_step_map` and `four_tank_step_map`. Build an oracle with
  `tg.make_oracle(name)`; the solver is `target_gym.oracles`.
- Oracle internals that the shared solver replaced: `CompressorSurgeMPC`,
  `compressor_surge.experts_ipm`, the compressor's `stage_openings`, `preview`,
  `mpc_step`, `soft_min`, `surge_penalty` and `MPC_*` constants;
  `ScheduleFeedforward`, `BoilerDrumGradientMPC`, `WindTurbineNewtonPI` and
  `make_wind_turbine_gradient_mpc`; the unstable CSTR's `MPC_*` constants,
  `FALLBACK_STEP_BOUND_K`, `one_step_linearisation`, `terminal_weight` and
  `unstable_cstr_stage`; the pH plant's `q2_forecast`. Each task's
  `make_*_mpc(env, params)` takes no keyword arguments.
- `target_gym.interpolator`, `target_gym.runners.utils`,
  `utils.run_n_steps` and `utils.compute_episode_returns_vectorized`: use
  `target_gym.benchmark.run_policy` or `target_gym.eval.run_episode`.
- `hvac`: `HVACParams.T_out_design`, `hvac.env.stored_heat_cost`, and
  `hvac.env.stored_heat_price`, replaced by `shortfall_price`.
- The aircraft: `PlaneParams.I`, `PlaneParams3D.I`, `I_x` and
  `elevator_surface`, replaced by `pitch_gyration_radius`,
  `roll_gyration_radius` and the `tail_*`, `stabilizer_*` and
  `elevator_effectiveness` fields; `target_speed`, replaced by `target_cas` and
  `target_mach`.
- `reactor`: `ReactorParams.renewal_days` (a stream's core refuels at the end of
  its range, `refuels`) and `boron_delay_range` (the plant's `boron_delay`);
  `ReferenceParams.t_Kc`, `t_Ti`, `ff` and `dead_band`.
- `glass_furnace`: the params `initial_T_melt_offset`, `initial_T_work_offset`,
  `initial_T_regen_hot`, `initial_T_regen_cold` and `initial_m_batch`, and
  `GlassOracle`'s `replan_hours`.
- `charter.stop_seeds`, `charter.paired_interval` and the `STOP_*` constants:
  the scoring seeds are fixed.
- The reference ladder's rows moved from `scripts/ladder_rows/<task>.py` to
  `target_gym.reference.rows.<task>`, and `Cv`, `Inner`, `Limit`, `Valve`,
  `Row` and `corners` to `target_gym.reference.row`.

#### Dependencies

- **The `[mpc]` extra is gone**, with CasADi and do-mpc: every oracle runs on
  JAX, so `pip install target-gym` runs all of them. `[all]` installs `[render]`
  only, and pip warns about and ignores an `[mpc]` left in an install command.
- Python 3.14 is supported. gymnax's floor is 1.0.1, its first release that
  installs on 3.14, where it needs JAX 0.8.1 or later.

### Added

- `tg.score`, `tg.make_reference`, `tg.FLAGSHIP` and the `TargetGym/<task>-v1`
  Gymnasium IDs (above), and a task card per frozen task in `docs/cards/`.
- `tg.make(name, scenario=...)` and `tg.list_scenarios(name)`.
- `tg.make_stream(name)`, the task as a continuing plant for average-reward
  methods, also as `tg.make_gymnasium(name, stream=True)`
  ([Continuing tasks](https://yannberthelot.github.io/TargetGym/latest/continuing-tasks/)).
- `target_gym.scaled.ScaledEnv`, an optional training wrapper that maps each
  observation's documented range to [-1, 1] and divides the reward by a fixed
  constant per scored task; `scaled.raw_policy` scores a policy trained on it.
- `scoring.headline`: the weighted-mean saving, with a t interval for one
  policy and a two-level bootstrap over runs and seeds for an agent. Each scored
  task's noise floor is published, and `charter.VALIDATION_SEEDS` (300 to 349)
  is where agents choose checkpoints and hyperparameters, apart from the
  scoring seeds (200 to 209).
- `scoring.seed_scores`, one score per training seed for tests across trained
  agents such as AdaStop; `rl_results.record_result` takes each run's costs and
  seeds, and stamps `expert_fingerprint` so a retuned expert marks its runs
  stale.
- `score_policy` and `compare` report `beats_expert`, `expert_trips`,
  `policy_trips`, actuator `travel` and `reversals`, and the `off_spec` share.
- `target_gym.oracles`, one JAX interior-point solver that every planner runs
  on, with each record's convergence certificates; each frozen task's
  `oracle.observation_only_mpc`, the MPC on the observation that sets its room.
- The sensor model (`FieldReading`, `ChannelReading`, `@measured_obs`, with
  `dead_time`, `sampled` and `lag`) and the actuator stage (`base.actuate`),
  for writing a task.
- `integrate_dynamics(..., method="exp_N")`, an exponential step exact where
  the field is affine, `tables.smooth_table`, `utils.ou_decay` and
  `utils.stationary_innovation`.
- `target_gym.null_policies`, policies that do no real control, for reference
  rows.
- `target_gym.certified`, a policy's expected cost on a scored task with its
  standard error
  ([Certified evaluation](https://yannberthelot.github.io/TargetGym/latest/certified-evaluation/)).
  - `value` and `gap` give the value on the design model and the sim-to-real
    gap on a hidden plant, paired seed for seed.
  - `method="auto"` picks each task's measured best estimator: RQMC,
    antithetic pairs on distillation's normal days, hvac's weather in KL order,
    and wind_turbine's published seed set.
  - `Evaluator` and `StateEvaluator` compile once, then take new weights,
    seeds, states or a whole population per call without compiling, for
    metrics during training or targets inside it.
  - `value_at` and `values_at` give the value of a state.
  - Policies run on the host (an MPC solved in SciPy, a `tg.FullState`) work
    in `value` and `gap` with `"mc"` or `"seed_set"`, one episode at a time.
- `target_gym.transfer`, the zero-shot transfer track
  ([Transfer track](https://yannberthelot.github.io/TargetGym/latest/transfer-track/)).
  - Every scored task has hidden plants: dev and test splits, eight plants at
    each of levels 1 to 3.
  - The plants draw sourced sensor and actuator errors, parameter spreads, and
    documented deviations; a class of error appears only in the test split.
  - Each task's record (`data/transfer/<task>.json`) holds the reference, the
    expert and the null policies on every plant.
- `wake_surf`, an A320 surfing an A320's wake 3 km in trail.
- A `py.typed` marker, so type checkers read TargetGym's annotations.
- Docs: [Comparing an agent with the reference](https://yannberthelot.github.io/TargetGym/latest/comparing/),
  [Known limits](https://yannberthelot.github.io/TargetGym/latest/known-limits/), [Vision](https://yannberthelot.github.io/TargetGym/latest/vision/) and the
  [Task protocol](https://yannberthelot.github.io/TargetGym/latest/task-protocol/) a task meets before it is frozen.
- Each release gets a GitHub Release, with its CHANGELOG entry as notes and the
  files PyPI received.

### Changed

- **Every oracle runs on JAX**, on the shared solver, planning the episode's
  reward on the plant with its noise zeroed. Their recorded rows changed.
- **The docs no longer call the MPC an upper bound or the ceiling a limit:**
  both are achieved costs, and the MPC can lose to the reference.
- **The throughput benchmark** times gymnax's `step` with its auto-reset on the
  scored configuration, with a key per step, random actions and every output
  kept. [Throughput](https://yannberthelot.github.io/TargetGym/latest/performance/) is measured again on one named
  machine; the old method overstated the rate 1.6 to 19 times.
- **[The RL protocol](https://yannberthelot.github.io/TargetGym/latest/rl-protocol/) follows the scored suite:** train on
  `info["measured_reward"]`, 30 runs, choose on the validation seeds, and
  `gamma = 1 - 1/(10 T)` with each task's `T`.
- **The learning check reports and no longer gates.** It trains PPO through
  `target_gym.learned.train` and records the mean return beside the best
  constant action's and the expert's.

### Fixed

- `make_gymnasium` environments and `save_video` compile the task's step once.
  14 of the 25 tasks grew with every step, the reactor by 22 to 50 MB, until the
  process ran out of memory. `env.step` was never affected.
- `score_policy` raised `KeyError: 'tracking'` on the tasks charged on their
  job; a seed where neither side cost anything counted against the policy.
- On a step that tripped, `info["reward_terms"]` were the restarted plant's.
- Four disturbances (hvac's weather, the pH buffer flow, the kiln's raw-meal
  feed and the reactor's load wobble) decayed faster and spread wider than their
  stated rate and spread; they now keep `exp(-theta dt)` with the stationary
  innovation.
- The aircraft's air above the tropopause was not the standard atmosphere
  (density 2.9 % high and the airspeed schedule 17 % high at 12,000 m); one
  `plane.dynamics.standard_atmosphere` now serves them all.
- `plane3d_heading` gave the same heading at every clearance to a caller that
  kept one key.
- `gymnasium.utils.env_checker.check_env` passes on every task;
  `GymnasiumEnv` accepts scalar action bounds; `env.state_space()` works on
  every task.
- `cement_kiln.env.compute_next_state` defaulted to a different integrator from
  the registered plant.
- `certified`'s RQMC scripted the reset observation's sensor noise along with
  the reset, so a reading held over an interval (distillation's analysers,
  held 5 s) read one value at the reset and another from step 1. The reset now
  observes its own state, as every step does (a scoring stream now has
  `get_obs`). The transfer records of cstr, the reactor, distillation and hvac
  were recorded again: every value moved by under 1.4 standard errors and no
  gate changed. Antithetic pairs on distillation's normal days now refine RQMC
  275x, not 2 026x, since the reset's held reading is no longer paired; `auto`
  picks the same methods.
- On JAX 0.11, a certified MC value or `scorecard.rollouts` over many seeds
  spent most of its time compiling the join of the seeds' keys: 2048 episodes of
  distillation took 44 minutes, against 21 s on JAX 0.6. The keys are now
  joined on the host, to the same values.
- The discount table in `docs/rl-protocol.md` had three stale rows, and the
  docs misstated what `b / x` covers.

The development log this entry condenses, with each change's date and
decision, is the `[Unreleased]` section of this file at commit `e865db53`.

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
