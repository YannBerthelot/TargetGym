# Transfer track

A controller is designed on a model and then runs on a plant that differs from
it. Transmitters read a little high, valves stick, a heat-transfer coefficient
is not the textbook's, a reading arrives late. The transfer track measures how
much of a policy's performance survives that. You design on the simulator
`tg.make` gives you, the **design model**, and are scored, without retraining,
on **hidden plants** that differ from it the way real plants of the family
differ from their models.

It runs on the scored tasks: `hvac`, `cstr`, `reactor`, `wind_turbine`,
`distillation`, `glass_furnace`, `overhead_crane`, `plane3d_racetrack`, `plane`,
`cement_kiln` and `unstable_cstr`. Each value on it is a
[certified value](certified-evaluation.md), with its standard error; on a seed
set (wind_turbine's record) a value is exact for its episodes, its standard
error 0, and the spread across the seeds is kept beside it. Some tasks not
scored get hidden plants too, so a policy can be checked on them before they
are scored: `plane_energy`, `plane_sine`, `plane3d_heading`, `plane3d_circle`
and `plane3d_figure8`; `patrol` and `patrol_range_bearing`, on their shipped
experts frozen as their references; `compressor_surge` and
`ph_neutralization`, on references frozen from their charter's kept rung.
Three Extra tasks have hidden plants too, on references frozen from their
charter's kept rung: `boiler_drum`, `four_tank` and `battery`.

## Scoring your policy on hidden plants

One call scores a policy on a split's eight plants, beside the reference
controller on the same plants:

```python
# doc: records -- builds cstr's frozen reference and runs it beside the policy
import jax.numpy as jnp

from target_gym import transfer


def my_policy(obs):  # your controller: observation in, action out
    return jnp.zeros(2)


report = transfer.evaluate("cstr", my_policy, scenario="normal", method="mc", episodes=4)
print(f"median plant: {report['median']:.4f} a step, gap {report['gap_median']:+.4f}")
s = report["saving"]  # over the family of dev plants, with a 95 % t interval
print(f"saving over the reference: {s.mean:+.1%} [{s.low:+.1%}, {s.high:+.1%}]")
```

`my_policy` can be anything `certified.value` takes: `policy(obs) ->
action`, the experts' form (`reset`, `step`), or a mapping from scenario to
policy. A policy that keeps its own memory (`reset` and no `step`) runs on the
host, one episode at a time, and a host run takes `mc` or `seed_set` only:
with no `method` named and a record on another method, the policy runs on
`"auto"`, and `report["methods"]` gives the method each scenario ran. The
example runs one scenario on a few episodes to stay quick. Drop
`scenario`, `method` and `episodes` to score the whole suite, weighted by
operating time, on the task's transfer record's settings
(`data/transfer/<task>.json`: on most tasks 256 episodes a scenario):

```python
# doc: skip -- the whole suite on the record's settings, minutes on a laptop
report = transfer.evaluate("cstr", my_policy)               # dev plants, level 1
report = transfer.evaluate("cstr", my_policy, split="test", level=3)
```

A run is the policy on the design model and on each of the eight plants, in
every scenario: on cstr, 5 scenarios of 9 runs of 256 episodes. One design run
serves all eight plants, and the plants share one compilation. The
reference's values are read from the record when the record holds that split
and level, is not stale (`transfer.report.stale`) and was run on your call's
method, episodes, replicates and seed (a call naming none of the four takes the
record's): `report["reference_source"]` is then `"record"`. Otherwise the reference runs
too, on your call's settings, as in the example above (`reference="run"`
forces a fresh run, `reference=None` leaves the reference out). The reference always runs on
the method each scenario of your policy ran on, so the two pair on the same
points: a policy run on the host takes plain Monte Carlo, so on a task
recorded under RQMC the reference runs again on Monte Carlo rather than
being read from the record. A record keeps each split and level's design
run, the run each plant's gap at that split and level is paired with.

A policy wrapped in `FullState` reads the plant's true state, past every
instrument error a hidden plant carries, so `evaluate` refuses such a policy unless you
pass `oracle=True`; the report's `reads_state` then says so.

`transfer.evaluate` builds on two calls you can use on their own:

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified, transfer

policy = tg.make_reference("cstr")          # your policy goes here
plant_id = transfer.list_plants("cstr", split="dev", level=1)[0]
hidden = transfer.plant(plant_id)
gap = certified.gap("cstr", policy, "normal", plant=hidden, episodes=16, method="mc")
print(f"cost on the plant less on the model: {gap.mean:+.4f} +- {gap.se:.4f}")
```

`certified.gap` runs each episode on the plant and on the design model with the
same random numbers, so the difference is measured far more precisely than
either value alone. A gap mixes what the plant costs any controller with what
the policy loses on the plant. On wind_turbine's dev plants the tower is stiffer and
better damped than the model's, so every gap there is negative, whatever the
policy. Read a gap as the plant's difficulty, and compare controllers by each
controller's saving on the same plant.

`transfer.evaluate`'s report gives, per plant (`report["plants"]`), your
policy's value, your policy's gap to the design model, the reference's value
and gap, and your saving over the reference on that plant (`row["saving"]`):
one less your cost over the reference's, paired on the same random numbers,
with the saving's standard error and degrees of freedom. Over the plants the
report gives the saving four ways:

- `report["saving"]`, the headline: the mean over the plants with a 95 %
  Student t interval for the family of plants the split draws at that level
  (`mean`, `se`, `df`, `low`, `high`). The headline's error is the spread
  between the plants over the number of plants plus the Monte Carlo noise
  the plants share, since every plant runs the same seeds
  (`certified.across`). The degrees of freedom are Welch-Satterthwaite's for
  those two parts: 7 where the spread dominates, falling toward the blocks'
  degrees of freedom where the shared noise does. Where the plants share
  only part of the Monte Carlo noise, the headline interval can come out a few
  percent narrower than the conditional one below
  ([certified evaluation](certified-evaluation.md));
- `report["saving_conditional"]`: the same mean with the Monte Carlo error
  alone, for these eight plants (`certified.combine`);
- `report["saving_median"]`: the median plant's saving, with an interval
  between the second and seventh plants' savings that covers the family's
  median with probability 0.93;
- `report["saving_worst"]`: the lowest saving and the plant holding the
  lowest saving. The lowest of eight lies at or below the family's lower quartile with
  probability 0.9.

Each interval rests on an assumption the report checks. The t interval takes
the plants' savings as roughly normal over the family: `report["saturated"]`
is True where three or more plants share one saving (within 0.001), and
there the median plant's interval is the figure to read. The median and
worst-plant statements take the plants' estimates as independent, yet every
plant runs the same seeds: `report["shared"]["fraction"]` is the noise the
plants share against the spread between the plants
(`certified.across_parts`), and
`report["shared"]["flag"]` marks a fraction above 0.25, where the two
statements are approximate. A fraction from values without aligned blocks
is a bound (`report["shared"]["bound"]`).

The report also gives your value at the median plant and on the worst of the
eight (`report["median"]`, `report["worst"]`), the same two for the gap, the
mean trip rate, and the worst trip rate with the plant and scenario where the
worst rate occurs (`report["trips"]`). Where the reference costs exactly 0
on a plant, no saving over the reference is defined: that plant's saving and
the six figures over the plants (`saving`, `saving_conditional`,
`saving_median`, `saving_worst`, `shared`, `saturated`) are None, and
`report["saving_note"]` says why (boiler_drum's low_load, where the
reference often runs at no cost). Use `dev` plants to develop, and report `test` plants.

## Training on randomised plants

The eight dev plants are a fixed set to develop and choose on. To train a
policy across the errors a plant family carries, draw as many plants as you
like from the dev split's catalogue: `transfer.randomized` gives a plant
environment and a sampler that runs inside `jax.jit` and `jax.vmap`.

```python
import jax

from target_gym import transfer

env, sample, _ = transfer.randomized("cstr", level=1)
keys = jax.random.split(jax.random.PRNGKey(0), 64)
params = jax.vmap(sample)(keys)  # 64 fresh plants, spread as the dev plants
obs, state = jax.vmap(env.reset)(keys, params)
print(obs.shape)  # (64, observation size): one environment per plant
```

Each sample draws every dev entry at the level you name, by the law the dev
plants follow, so a sampled plant can land anywhere a dev plant could. An
error class only the test split carries is never drawn: a policy trained on
samples has seen none of the test plants' held-out errors, and the test
plants stay a fair report. `randomized(task, level, params=...)` perturbs a
scenario's params in place of the scored ones, as `make_plant` does.

## The plants

- **Levels.** Level `L`, 0 to 3, scales every error. Level 0 is the design
  model exactly; level 3 is the full sourced range. Its gap is 0 bit for bit
  on the locked stack (Python 3.11). On JAX 0.11 it is 0 to float32 rounding
  (a few ulps of an episode's cost), since the plants and the design compile
  as two programs. Report a curve over levels
  1 to 3 rather than one level.
- **Splits.** Each split holds eight plants per level, drawn from the split's seed:
  `dev` from 20261202, `test` from 1485577074. `test` also holds at least one
  kind of error `dev` lacks, so tuning to the `dev` plants does not carry over
  for free. On the reactor that class is the dead band of the dilution and
  boration valves (1, 5 and 8 % of each valve's stroke, sourced). In the v2
  record, where each valve has a band of the valve's own, the reference's
  test-plant median gap is +13.5 % at level 3, and +26.7 % on the worst
  plant. The fall from +212 % before v2 comes from the plant, not from the
  controller: before v2 one dead band sat on the signed command of both
  valves, so a zero command could hold a valve open by up to half the band,
  a standing dilution, while v2's `split_dead_band` closes each valve at a
  zero command. An ablation of the reference on the level-3 test plants
  (exploratory, 2026-12-27) gives the two v2 changes apart: the one band
  put back alone gives a median gap of +208 %, while v2's other change,
  actuators acting on the clipped command, left out alone gives +13.7 %,
  the same as v2 (+13.7 % on that run). The dead band is the whole of the
  fall.
- **The test plants are public, and held out by convention.** Both seeds are
  in the package, so anyone can rebuild every plant: the public seeds are what
  make a result reproducible. The seeds are not a secret. Tune and choose on `dev` only,
  report `test` once, and never let a policy read a plant's parameters.
- **What differs.** Each task's catalogue (`transfer.catalogue(task)`) lists the task's
  errors, each error with a magnitude per level and a source:
  - instrument and actuator errors: transmitter bias, drift, extra noise and
    delay; valve dead band, lag and rate limit;
  - parameter spreads: numbers the model fixes but real plants spread over
    a published range;
  - one or two documented deviations: physics the design model leaves out on
    purpose (the task's `PHYSICS.md` says which), present in the hidden plant.
    plane's, the drag rise high in the envelope, is named on plane's card and
    left out of plane's plants (owner, 2026-12-07); plane's plants read the bands on
    the instruments instead.

  The tables are on each task's page: [hvac](transfer/hvac.md),
  [cstr](transfer/cstr.md), [reactor](transfer/reactor.md),
  [wind_turbine](transfer/wind_turbine.md),
  [distillation](transfer/distillation.md),
  [glass_furnace](transfer/glass_furnace.md),
  [overhead_crane](transfer/overhead_crane.md),
  [plane3d_racetrack](transfer/plane3d_racetrack.md),
  [plane3d_heading](transfer/plane3d_heading.md),
  [plane3d_circle](transfer/plane3d_circle.md),
  [plane3d_figure8](transfer/plane3d_figure8.md), [plane](transfer/plane.md),
  [plane_energy](transfer/plane_energy.md), [plane_sine](transfer/plane_sine.md),
  [patrol](transfer/patrol.md),
  [patrol_range_bearing](transfer/patrol_range_bearing.md),
  [cement_kiln](transfer/cement_kiln.md),
  [unstable_cstr](transfer/unstable_cstr.md),
  [compressor_surge](transfer/compressor_surge.md) and
  [ph_neutralization](transfer/ph_neutralization.md), and of the Extra tasks
  [boiler_drum](transfer/boiler_drum.md), [four_tank](transfer/four_tank.md)
  and [battery](transfer/battery.md).
- **Same job.** A hidden plant keeps the task's observation and action spaces,
  the task's scenarios and score. Only the plant changes.
- **wind_turbine's record runs on MC.** From transfer v2 the record runs
  on the evaluator like every other task's, not on the task's 60 scoring
  seeds: `certified.AUTO` picks plain Monte Carlo for each of wind_turbine's
  6 scenarios, as the owner decided for the task (see
  [certified evaluation](certified-evaluation.md)), with 256 episodes a
  scenario. A gap's standard error is 0.05 to 1.02 % of the design value,
  under 1 % on 47 of the 48 plants, while a value's is 2.4 to 3.0 %: each gap
  compares the plant and the design model on the same episodes.
- **plane's record is on AUTO.** The evaluator picks each scenario's method
  (`certified.AUTO`, `rqmc+anti` on some of plane's scenarios and `rqmc` on
  the others), and the record stores the method each scenario ran on.
  `scripts/record_transfer.py` runs a "+" method's design model and plants in
  one compiled evaluator, paired on the same points.
- **Each page prints its record.** A catalogue page's "Record figures" section
  is generated from its record (`python scripts/record_transfer.py pages`) and
  says whether the record is stale: a record stores a fingerprint of the
  catalogue, the hidden plants' code, the operators every plant shares and the
  frozen reference it was run on, and the task's environment version
  (`transfer.report`), and a test fails when the tree no longer matches one.

## Open question: does the room survive on hidden plants?

On the design model, each scored task's observation-only MPC finds room over
the reference (the task's v1 record). The MPC plans on the design model, so a
hidden plant's errors reach the MPC unseen, and the study the track takes up
next asks how much of that room is left on the plants. One labd job runs one
MPC episode on one plant, scenario and seed:

```bash
python scripts/record_transfer.py episode glass_furnace --line mpc --split dev --level 1 --plant 0 --scenario normal --seed 200 --out DIR
python scripts/record_transfer.py study glass_furnace --line mpc --episodes DIR
```

`study` pairs each plant's MPC episodes with the reference's on the same
seeds (`--line reference` runs the reference's episodes) and writes
`data/transfer/studies/mpc/<task>.json`, labelled exploratory: each plant's
saving and the figures over the plants, as `transfer.evaluate` reports the
figures.
The first runs are glass_furnace's and the reactor's, on the level 1 dev
plants, once the v2 plants of both tasks are frozen.

## The test results are exploratory, for now

The plant definitions were revised after the first records were run, while
the test split was public and recorded:

- 2026-12-08 (`7b5e57ed`): each 3D aircraft plant starts on the level the plant's
  altimeter shows, after the climb or descent back to the true level cost the
  racetrack's reference 61 %;
- 2026-12-08 (`5500cd33`): plane3d_figure8's static-port lag delays all three
  height readings together, after a lag on the height alone cost about
  +27 000 %;
- 2026-12-25, transfer v2: actuator errors act on the clipped command, the
  reactor's dilution and boration valves each have a dead band, a sensor lag
  is a first-order response, an integer field rounds to whole steps, the
  crane's dev plants carry the rigging, and unstable_cstr's pressure entry is
  left out.

The first two revisions each lowered the reference's gap. So every test-split
figure recorded so far is exploratory. The confirmation below was fixed before
any of the confirmation's data existed (owner answers "Claims + Holm" and "drand beacon
round", 2026-12-26):

1. **Freeze the v2 plants and lines.** The catalogue, hidden-plant,
   operator, reference and environment parts the v2 records store
   (`transfer_parts`) are frozen, and so are the `expert` and `mpc` parts:
   the expert's code and stored gains, and the observation-only MPC's code
   (the planner, the task's builder, and the three functions of
   `scripts/record_v1.py` the MPC line runs: `mpc`, `_builder` and
   `scenario_params`), so neither line can be retuned once the test plants are public. Each run
   stamps the parts of the tree the run used, and the record keeps the
   runs' parts. `confirm` refuses claims whose stored parts differ from the
   current ones in anything but the test seed. After such a change, the
   test split is recorded again and the claims are made again as a new
   attempt (step 4); the attempt the change ended stays in the attempts'
   log. The test seed is data
   (`src/target_gym/data/transfer/confirmation/test_seed.json`), outside the
   operators' fingerprint, and a record part on the seed's own, so a record on
   another seed reads stale. Studies are checked for staleness as records are.
2. **Record v2 on the current test seed.** Every task records the expert
   beside the reference on the test split, at levels 1 to 3, and the
   observation-only MPC study adds a test split on glass_furnace and
   reactor. These figures stay exploratory.
3. **Review the test entries blind.** Before the claims, a fresh session,
   shown no transfer figure, reviews each test-only catalogue entry against
   the entry's sources, and the review's notes are committed with the claims. A review blind
   to the results is the check on how the test plants were defined.
4. **Fix the claims.** `python scripts/record_transfer.py claims` writes
   `src/target_gym/data/transfer/confirmation/claims.json`, or
   `claims-2.json`, `claims-3.json` and so on once an earlier attempt is
   committed. A claim says
   that one line's family saving over the reference is above 0 at one task
   and level (the expert line, and the MPC line on glass_furnace and
   reactor, whose figure is the plants' saving over the task's whole suite;
   the study's per-scenario figures stay reports). A claim is entered only
   where the current test plants' 95 % interval already lies above 0, at
   levels 1 to 3 (level 0 is the design model, the same on any seed). Every
   other figure stays a report. The claims also fix how the new test split
   runs: each record's method, episodes, replicates and seed, and each
   study cell's seeds, so the test cannot be run again on other seeds. The
   claims store a digest of the code that judges the claims
   (`confirmation.py`
   and `stats.py`, comments aside), so a fix to the test after the claims
   reads stale.
5. **Draw the new seed from a public beacon.** `claims` also fixes a drand
   round on the League of Entropy's quicknet chain: the first round
   published more than a day after the claims are written. Nobody knows a
   round's randomness before the round is published, so nobody sees the
   new seed while the claims can still change. The claims file is committed
   before that round is out. Once the round is out, `python
   scripts/record_transfer.py beacon` reads the round from the first of the
   two public relays the code names that answers, and checks that the
   randomness is SHA-256 of the round's signature. The command refuses
   uncommitted claims, claims changed since the claims' commit, and claims
   committed after the claims' round was out, when the new seed could already
   have been seen. The new seed is the first 32 bits of the randomness. The
   new seed replaces `TEST_SEED` in `test_seed.json`, and test is recorded
   once on the new seed; the claims file keeps the current seed and every
   test figure on the current seed.
6. **Judge the claims together.** `python scripts/record_transfer.py
   confirm` runs offline. The command refuses to judge when the tree has
   moved since the claims (step 1), when other code would judge the claims
   (step 4), when `TEST_SEED` is not the beacon's seed, when the claims
   file differs from the commit that fixed the claims, and when the claims
   are not what that commit's records and studies give. The records and
   studies on the new seed must have run on the fixed settings and seeds.
   Then `confirm` takes each claim's one-sided p-value from the claim's t
   on the new plants and applies Holm's procedure at a family-wise 0.05. A
   claim holds only if Holm rejects the claim's null. The seed comes from
   the stored round; `confirm --refetch` also checks the stored round's
   round, signature and randomness against a relay. The results go to
   `confirmation/results.json` (`results-2.json` for a second attempt) and
   are reported beside the exploratory figures.

Every attempt goes into `confirmation/attempts.json`: the claims file, the
round and the seed, written by `beacon`, and the result of each `confirm`,
a refusal included. The results of an attempt list the attempts before that
attempt, so a reader sees how many draws were made before the one reported.

`confirm` also checks the reference's median gap on the new test plants
against the current test plants' interval for the median (the second to
seventh plant, stored in the claims), as a calibration check, and writes
the check beside the results. For plants drawn alike, the interval holds
the family's median 93 % of the time (238 of 256), but a new draw of eight
plants has a median inside the interval only about 83 % of the time
(400,000 simulated pairs), so a miss is no evidence alone and the check
confirms nothing alone.

### What the confirmation guards against

The confirmation guards against involuntary leakage: honest mistakes that
let the test data shape the claims without anyone noticing. The confirmation
does not try to stop a determined cheater, who could, for instance, edit
the code or the records by hand. Each check below catches one such mistake:

- **Seeing the new test plants too early.** The round is fixed when the
  claims are written and published a day later, and `beacon` refuses claims
  committed after the round was out. The new plants exist only once the
  claims are fixed.
- **Tuning on the test split by accident.** The current test plants are
  public, and a line tuned on those plants inflates which claims get made,
  but the claims are judged on new plants that nobody could tune on. The
  expert and MPC parts are frozen with the plants (step 1), so a retune
  reads stale.
- **Running on stale code or records.** Every run stamps the parts of the
  run's tree, and `confirm` refuses records, studies or claims whose parts have
  moved since. Runs made before the stamps need the commit the runs' code
  came from (`--commit`).
- **Changing the test after the claims.** The claims' code digest makes a
  fix to the seed draw, the p-values or Holm's procedure read stale, so the
  claims are judged by the code the claims were made with.
- **Running the new split again on other seeds, or reusing a seed across
  studies.** The claims fix each record's settings and each study cell's
  seeds, and `confirm` refuses records and studies run otherwise.
- **Editing the claims after seeing data, without noticing.** `beacon` and
  `confirm` compare the claims file with the commit that fixed the claims,
  and `confirm` rebuilds the claims from that commit's records.
- **Losing track of earlier attempts.** A restart after a fix goes into a
  new claims file, and the attempts' log reports every earlier draw with
  the attempt's result.

The checks cost an honest user little: `beacon` needs one relay to answer,
and `confirm` needs the git history of the claims' commit and no network.

### Checking a confirmation

To check a confirmation without trusting our records, check out the commit
that sets `TEST_SEED` to the beacon's seed and re-record each claimed
task's test split with the settings stored in the claims file (`python
scripts/record_transfer.py run <task> --split test --level <level>`, with
the stored method, episodes, replicates and seed), then run `confirm`. A
rerun on the same JAX version and the same number of CPU threads should
repeat the records exactly. On another thread count, XLA may sum in another
order, so figures can differ by rounding; judge agreement against each
record's standard error, far larger than rounding. How far records on
different thread counts actually differ is an open check that we have not
measured yet.

## What it cannot tell you

- **Zero shot only.** The track scores a policy as designed. Real commissioning
  also tunes on the plant, from logged data or a few hours of tests. Those
  tracks come in a later version.
- **These errors, not every error.** A catalogue holds the errors its sources
  support, and a few it rests on weaker grounds: each page's record section
  counts the entries resting on a published figure for the case, on a weaker
  figure, and on our own estimate. A policy that survives the listed errors
  may still fail on an error no catalogue lists.
