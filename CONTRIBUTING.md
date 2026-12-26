# Contributing to TargetGym

Contributions are welcome: bug reports, new environments, better baselines,
or corrections to the physics. Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Setting up

```bash
git clone https://github.com/YannBerthelot/TargetGym.git
cd TargetGym
uv sync --group dev          # creates .venv with runtime, test and lint deps
uv run pre-commit install    # optional: runs the CI checks on each commit
```

## Running the checks

```bash
make ci          # everything CI runs: ruff, ruff format --check, docs, small and medium tests
make test        # small tests only, on 2 processes (`make test WORKERS=8` for more)
make test-all    # every tier, including the large closed-loop controller checks
make mypy        # type-check the enforced modules
make coverage    # small tests with their coverage
```

A plain `pytest` runs in one process. Each worker of
[pytest-xdist](https://pytest-xdist.readthedocs.io/) is a JAX process of
several GB, so ask for them by number (`-n 2`) and keep `-n auto` for a
machine with the memory: CI passes it. `tests/conftest.py` holds each worker
to one compute thread so they do not compete for cores, and forces a headless
SDL and matplotlib backend.

Note that `--durations` under `-n auto` reports wall time inflated by worker
contention. Profile with `-n0` before concluding a test is slow.

Tests come in three sizes, and [docs/testing.md](docs/testing.md) says which
one a new test belongs in. Unmarked tests are small: one process, nothing
written outside `tmp_path`, and the whole tier within 60 s on a laptop.
`@pytest.mark.medium` covers tests that start another process, write videos,
or compile an aircraft planner or tuner. `@pytest.mark.large` covers the
closed-loop controller contracts, which run on merges to `main` rather than on
every pull request. `@pytest.mark.records` is separate: those tests read the
recorded baselines and run in their own job.

CI runs the small tier against Python 3.11 to 3.14 in parallel, the medium tier
against 3.13 and 3.14 (both tiers count towards the coverage gate on 3.13), plus
a lint job, a docs job (`make ci-docs`), the records job and, on merges to
`main`, the large tier on one interpreter.
`uv.lock` puts 3.11 to 3.13 on JAX 0.6.2, the floor, and 3.14 on the newest
JAX that gymnax allows, so the columns test both ends of the JAX range.
If you add a dependency, check it resolves across that whole window --
`uv lock --check` is the quickest way to find out. Note that
`pygame` itself only ships wheels through 3.13, so on 3.14 the project pulls
`pygame-ce`, the maintained fork of the same code under the same import name.

The declared ranges are tested at both ends, not only at `uv.lock`: the
Compatibility workflow runs the small tier at the newest versions they allow
and with every direct dependency at its floor, weekly and on any change to
`pyproject.toml` or `uv.lock`. A pull request that changes the packaging also
runs the Package workflow, which installs the built wheel outside the
repository and runs the docs' examples and a smoke check per extra on it.

Releases are cut by the maintainer with the Release workflow, started by hand
with the version. It publishes only once the version's CHANGELOG entry is on
`main` and those gates have passed on that exact commit, then creates the
GitHub Release with that entry as its notes.

Two large tests need more memory than a hosted runner has, even alone (about
22.5 GB), so they carry the `oversize` marker, which CI leaves out. Before
starting the Release workflow, the maintainer runs them on `main`'s commit on a
machine with at least 24 GB of memory, and starts the release only if they
pass:

```bash
uv run pytest -q -n 0 -m oversize
```

## Style

`ruff` lints and formats (`ruff format`), both enforced in CI and configured in
`pyproject.toml`. `make format` applies both. The ruff rule set is deliberately narrow (real
defects, import errors and import ordering) so that anything it reports is
worth acting on; the reasoning for what is excluded is in `pyproject.toml`
next to the `select` list.

`mypy` runs over a deliberately small set of modules, the ones that pass
today, and CI enforces it. The rest of the tree does not pass, for a reason
recorded next to the config: the environments annotate `struct.dataclass`
fields as `float` while holding traced JAX `Array` values, which is the
ordinary flax idiom and produces hundreds of mismatches that are shorthand
rather than bugs. `make mypy-all` shows the whole picture; widen the enforced
list by making a module pass and adding it.

Coverage sits at 95%, enforced at 94 on CI's Python 3.13 column over the small
and medium tiers together. `make coverage` reports the small tier's share alone
and enforces nothing. The bar is a ratchet: raise it as coverage improves, never
lower it to make a red build green. Nothing is excluded from the measurement.
The tuners and the figure runner are things users run, so leaving them out would
measure a smaller library than the one that ships.

## Adding an environment

### Start with a tracer bullet

Register a new environment first, with the crudest dynamics that run, and refine
the physics afterwards. One state lagging toward the action is enough to start,
with no expert yet and a `baselines_note` that says so:

```bash
pytest tests/test_env_conformance.py -k <name> -m ""
```

That runs the whole battery from day one, so a mistake in the interface shows up
before any physics depends on it: spaces, the clock, keys, `jit` and `vmap`, the
Gymnasium view. A one-state plant of about 130 lines passed it in 5 s. Then refine
the dynamics behind that interface, with the battery green at each step.

The rest of the suite reads the registry too, so a task registered this way fails
elsewhere: 17 tests when this was tried on 2026-11-04. Read those as the list of
what the task still needs, and leave them for last, because each one records
something the physics decides: its exports, `PHYSICS.md`, its page in the docs, its
capability tags, a renderer, its reward documentation, a version stamp and a hold
row. Keep the work on a branch until they pass.

### What a finished environment holds

An environment lives in its own package under `src/target_gym/`, following the
shape of an existing one such as `src/target_gym/boiler_drum/`:

| file | holds |
|---|---|
| `env.py` | parameters, state, dynamics, reward, termination |
| `env_jax.py` | the gymnax `Environment` subclass |
| `param_units.json` | the unit of each parameter field, for the generated pages |
| `rendering.py` | a dashboard built on `target_gym.render_kit` |
| `PHYSICS.md` | the physics contract (see below) |

Then add an `EnvSpec` to `src/target_gym/registry.py`. That entry is what makes
the environment real to the rest of the repo: `tests/test_env_conformance.py`
parametrises **every** conformance test over the registry, so registering an
environment immediately subjects it to the shared contracts: determinism,
observation and action space agreement, disturbances that behave like
disturbances under a constant PRNG key, and a PID that beats the best constant
action. Most defects in a new environment surface there before you write a
single environment-specific test.

`EnvSpec`'s docstring documents each field. Three are easy to overlook:
`disturbance_fields` (state entries holding zero-mean noise, which the
conformance suite checks do not ratchet), `baselines_note` (why a PID or
MPC is absent, or what a shipped one really is, so a gap or a caveat is
documented rather than silent) and `gains_keys` (below).

The `state_space(params)` that each `env_jax.py` defines is a `Box` with one
entry per field of the state dataclass: a count of fields, not the size of the
state, since a field can hold an array. Nothing in the package reads
`state_space`; code that needs the state reads the state's fields.

### A task added after the 21

The 21 tasks registered before the new task families are pinned
(`tests/data/pinned_specs.json`). A task added after them follows the rules
below, which keep its recorded baselines valid. `tests/test_registry_rules.py`
checks each one, and checks the tuner row only for a task that ships a PID.

- **Append, never insert.** A task's position in `REGISTRY` is its benchmark
  seed index, and TargetFoundation derives seeds the same way, so the new
  `EnvSpec` goes at the end of `_SPECS`.
- **Controllers in the task's own package.** The expert goes in its
  `experts.py` and the oracle in its `oracle.py`. `experts/pid.py` and
  `experts/mpc.py` are in every task's expert and oracle fingerprint, so a
  controller added there would make every other task's records stale. Point
  the spec at the package's modules with the `module` argument,
  `make_pid=_pid("make_<name>_pid", module="target_gym.<package>.experts")`
  and `make_mpc=_mpc("make_<name>_mpc", module="target_gym.<package>.oracle")`.
  An oracle that reads expert code or gains declares them in `oracle_reads`
  and `oracle_gains_keys`. The version stamp leaves `experts*` and
  `oracle*` files out, so the package's other files import them only inside
  a function.
- **Declare imported physics.** Both fingerprints hash the task's own package.
  If its physics imports a module from another package, list that file in
  `fingerprint_sources`, relative to `src/target_gym` (`"pc_gym/cstr/env.py"`
  for `unstable_cstr`), so an edit there makes this task's records stale too.
  Apart from those files, the package imports only itself and the shared
  plumbing (`base`, `utils`, `integration`, `reward`). Its `experts*.py` and
  `oracle*.py` files may also import the shared controller modules `target_gym.experts`,
  `target_gym.experts.pid` and `target_gym.experts.mpc`. Its `rendering*.py`
  files are exempt and may import `target_gym.render_kit`, since no
  fingerprint covers rendering and a renderer cannot change a return.
- **Declare the gains your controllers read.** The expert fingerprint
  hashes the `pid_gains.json` entries whose key starts with the task's name
  and the entry named by `tuned_gains_key`. An expert that reads any other
  key lists it in `gains_keys`, and an oracle every key it reads in
  `oracle_gains_keys`, so a retune of that key makes this task's records
  stale. This one applies to the 21 too, and `tests/test_registry_rules.py`
  checks that every declared key exists. The version stamp hashes
  `pid_gains.json` not at all, so a new task's physics should not read it.
  Freeze such gains inside the package instead, as patrol's scripted lead
  holds the 3D heading expert's values it flies (`patrol/env.py`).
- **A name that is no prefix of another.** Gains keys are collected by name
  prefix, and names starting with `plane` or `patrol` are treated as aircraft.
  A new name must not start another registered name or start with one, and
  must not start with `plane` or `patrol`. A new aircraft task adds its name
  to those prefix lists instead (`runners._MEDIA_REALTIME_GROUPS` and the
  seed cap in `scripts/measure_hold.py`), as `formation` does.
- **Ships as `-v2` with its own `compute_reward_v1`.** The spec keeps the
  default `version=2`, and the package's `env.py` defines
  `compute_reward_v1`, which TargetFoundation looks up by that name.
- **A hold row.** Add the task to `PLANTS` in `scripts/measure_hold.py` and run
  `scripts/measure_hold.py --envs <name>`. Without a row in
  `src/target_gym/data/hold_measurements/<name>.json` the protocol gets a burn-in of
  0 and scores the approach as if it were the hold. The burn-in the protocol
  scores from (the row's, capped at half the episode) is part of the baseline
  fingerprint, so adding the row, or changing it in a way that moves that
  burn-in, makes the task's baseline and protocol records stale. Add the row
  before recording the baselines.
- **A tuner row.** If the task ships a PID, add it to `TUNERS` in
  `scripts/tune_pid.py`, which refuses a name that has no row there. The
  generic coordinate descent (`_tune_aircraft_search`) starts from the
  `DEFAULT_GAINS` of the package's `experts.py` when the gains file has no
  entry yet. A plain `make tuning` covers only the 21, so tune the new task by
  name, `make tuning-<name>`, before recording its baselines.

### Joining the scored suite

The scored suite is `charter.FLAGSHIP`, the one place where the suite's
membership is written. A task joins by appending the task's name there, on a line of the
name's own, and by one entry in each place that reads the set:

- the task's name in `ORDER` in `tests/test_flagship.py`;
- `extra=None` in the registry, with the task out of the Extra list in
  `tests/test_charter.py`;
- the task's name in `charter.EXPERT_REFERENCE` if the task's reference is
  the task's shipped expert; otherwise `tests/test_reference.py` reads the task as a ladder task.
  A task that joins `EXPERT_REFERENCE` also goes in the expected lists of the
  two tests in `tests/test_charter.py` that hard-code the tasks the recorder
  can run:
  `test_charter_tasks_are_the_ladder_rows_less_fixtures_plus_the_expert_references`
  and `test_charter_tasks_leave_out_extra_tasks`;
- what the task's ceiling reads in `charter.CEILING_READS`, with a few words
  of that reading in `NAMED` in `tests/test_ceiling_foresight.py`;
- the task's observation ranges in `scaled.SCALES`;
- the task's tags in `suite.CAPABILITIES`, and the tags' row in
  `docs/capability-profile.md`;
- the task's row in the discount table of `docs/rl-protocol.md`;
- the task's row in the README's scored suite (out of the table below that
  one), and the task's name in the list in `docs/index.md`;
- the task's status in the task's `PHYSICS.md`;
- the task's noise floor (`scripts/record_charter.py --noise-floor`), committed
  before anything of the task's v1 record runs: the record's scoring part holds the tie
  tolerance that the floor sets, so a line stamped without the floor is
  started afresh;
- a `TASK_LINE_SEEDS` entry in `scripts/record_v1.py` if more than 4 MPC seeds
  are picked;
- the task's v1 record and card (`scripts/record_v1.py`).

Then regenerate the pages with `scripts/generate_env_pages.py` and
`scripts/generate_env_reference.py`. The results page is built with the docs.

### The physics contract

Every environment carries a `PHYSICS.md` with a sourced parameter table,
published validation targets that tests assert, and quantified known
deviations. `docs/PHYSICS_METHODOLOGY.md` explains the approach; the short
version is that a test must assert an **emergent consequence** of the model,
not restate the formula the code already contains. A test that re-implements
`compute_next_state` and compares confirms only that you typed it twice.

Where the model knowingly departs from the literature, record it as a numbered
deviation in `PHYSICS.md` and, where it is quantifiable, pin it with a
`strict` xfail so that fixing it later fails loudly rather than passing
silently.

## Baselines

Environments ship a PID and, where tractable, an MPC, so a learned policy has
something real to beat. PID gains are tuned by `scripts/tune_pid.py` and cached
in `src/target_gym/data/pid_gains.json`. When the gradient-based MPC is unusable, as on the
cement kiln whose adjoint overflows through its transport delay, use the sampling
(CEM) MPC instead.

### Re-recording the baselines

How well each controller actually controls is measured once and committed,
not measured on every push: a full run takes hours, nearly all of it in the
MPCs, and the answer only moves when the physics, the controllers or their
gains do.

Each record has two parts, the expert's rows (the PID's returns and protocol
scores) and the oracle's (the MPC's), and each part has a fingerprint of its
own, so retuning an expert re-records only the PIDs, in minutes, and
rebuilding an oracle only the MPCs.

Only the scored suite's records are held current: the five tasks of
`target_gym.charter.FLAGSHIP`. The rows of a task outside it stay in the
repository, no page prints them, and neither the `records` check nor the
`re-record` label touches them. Name such a task with `--envs` to record it
by hand.

The easy way is to let CI do it. Add the `re-record` label to your pull
request: one job per stale environment records its stale parts on GitHub's
runners and commits the rows, the table and the pages to your branch, and the
checks run again on that commit. To check locally that a change left every
PID's returns alone, which takes under a minute and writes nothing:

```bash
uv run python scripts/record_baselines.py --pid-only
```

To record by hand instead:

```bash
uv run python scripts/record_baselines.py                  # everything
uv run python scripts/record_baselines.py --envs plane cstr # just these
uv run python scripts/record_baselines.py --part expert    # the PIDs' part only
uv run python scripts/record_baselines.py --part oracle    # the MPCs' part only
```

`--part` records that part's rows and keeps the other part's as recorded.

Each task's records are files of their own, `src/target_gym/data/<kind>/<task>.json`
(`target_gym.records`), so re-recording a task changes that task's files and
nothing another open pull request records. Each recording notes the CPU it ran
on; recordings on different CPUs differ in the last bits, so compare two of
them with `target_gym.records.same`, which allows 1 %, never with `==`.

The per-environment pages show those records, so regenerate them afterwards:

```bash
uv run python scripts/generate_env_pages.py
```

`make ci-docs` and the CI docs job fail while they are stale. The results
page and its charts are not committed: the docs build writes them from the
records (`docs/hooks.py`), so they cannot go stale.

Each part carries a fingerprint of what determined it. Both cover the
environment's non-controller modules, the shared physics, the parameter
values, the fixed settle and the burn-in the protocol scores from (the task's
row in `hold_measurements/`, capped at half the episode). The expert's adds
`experts/pid.py`, the task's `experts.py` and its gains; the oracle's adds
`experts/mpc.py`, the task's `oracle.py`, its noise fields, and whatever
expert code and gains the oracle still reads (`oracle_reads` and
`oracle_gains_keys` on its `EnvSpec`). The suite refuses to read a part whose
fingerprint no longer matches the tree. So if you change any of those, CI's
`records` check fails and names the parts that went stale; re-record them and
commit the result with the change that invalidated it.
The record checks run only in that job, so a failing test job always means a
real bug. To run them locally: `uv run pytest -m records`.
`src/target_gym/provenance.py` explains why the fingerprint is taken over source
rather than over behaviour, and what that trade buys.

The long-run protocol costs in `src/target_gym/data/protocol_results/` work
the same way. They are what the floor check in `tests/test_reward_contract.py`
compares each measured floor against, and their parts carry the same
fingerprints, so the same change that makes a baseline part stale makes its
row's part stale too. Re-run the protocol for the environments the test names,
with `--part expert` or `--part oracle` for one part:

```bash
uv run python scripts/evaluate_baselines.py --envs plane cstr
```

Two things to know before starting a run. It writes each environment's own
file, so runs recording different environments cannot clobber each other, but
two runs recording the same environment race, and the last one wins. And gains
changes invalidate records, so tune first, record second.

### The frozen references

`tg.make_reference(name)` builds a scored task's reference from
`src/target_gym/data/reference/<task>.json`: the kept rung's numbers, frozen
from the reference ladder. Freeze them again whenever the ladder would build
another rung, that is, whenever the charter's reference record goes stale. Run
it from a git checkout, since the exits it counts are on J2's seeds for the
commit:

```bash
uv run python scripts/reference_ladder.py --freeze
```

With no task named it freezes the scored suite (`charter.FLAGSHIP`): each
ladder task's kept rung, and the reactor's expert. `--tasks` and `--expert` name
others.

Each ladder task is one climb, then the kept rung on the scoring seeds twice:
as the ladder built it, and rebuilt from the file it is about to write. The
file is written only if the two cost the same on every seed. A file frozen on
another plant is refused by `make_reference`, and its `records` tests fail.

A re-freeze that changes a task's kept rung or one of its setpoints changes the
comparator every saving is quoted against, and the command says so. Announce it
in the CHANGELOG, per task, as a change of the comparator: the old and the new
rung and setpoints, and the reason (a plant fix, a recipe change, new seeds).

### Frozen scoring constants

What a score is measured against does not move with the controllers. Each
task's `e_floor`, `c_hold` and `rho_floor` are literals in its parameters. Its
fixed settle S, the window every controller's hold is scored after, is a constant
in `target_gym.eval.FIXED_SETTLE`, taken on 2026-11-03 from the slower of the
shipped expert's and oracle's measured settles. Its lead, the steps before each
move left out of every hold, is a constant in `target_gym.eval.FIXED_LEAD`. None
of them is
re-derived when an expert is retuned or an oracle rebuilt: a new controller is
scored against the same floors and in the same window as the one it replaces.
`scripts/measure_hold.py` still measures each controller's settle, lead and hold,
and `hold_measurements/` reports them; they are no longer read for S. Changing
one of these constants is a change to the task, made on its own and reviewed
as one.

## Documentation

`docs/` holds the guides; each environment's physics contract lives in a
`PHYSICS.md` beside its module. Two parts of it are checked rather than
trusted, by `tests/test_docs.py`:

- **Every runnable example in `docs/` is executed.** A fenced `python` block
  runs unless its first line is `# doc: skip`. If you change a signature, the
  docs fail with the code.
- **The environment pages are generated** from the registry:
  `docs/environments.md` by `scripts/generate_env_reference.py`, and the
  per-environment pages under `docs/environments/` by
  `scripts/generate_env_pages.py`. A page opens with the paragraph and the
  observation table of the `` ### Task: `name` `` block in the task's
  `PHYSICS.md`, so a new task needs one; the generator fails until every
  observation index has a row. Adding an environment or a baseline means
  regenerating both, and so does re-recording baselines, since the pages show
  the recorded numbers. The results page and its charts are generated too, by
  `scripts/generate_baseline_table.py` from `src/target_gym/data/`, but during
  the docs build (`docs/hooks.py`), so they are never committed and never
  stale; the README links its chart on the published site, since PyPI does
  not have the repository's files. `make ci-docs` runs the two generators with
  `--check` and then `mkdocs build --strict`, which fails on a
  dangling link, including one that resolves on GitHub but not on the built
  site, since anything outside `docs/` (a `PHYSICS.md` under `src/`,
  `CONTRIBUTING.md`) has to be linked absolutely.

  Action meanings on those pages are read out of each environment class's
  docstring, from a line like `Action (2,): [power, stick], raw in [-1, 1]`.
  Write one, or the page shows bounds with a blank meaning. The generator will
  not invent labels for you.

  The gallery mosaics come from `scripts/make_gallery_mosaic.py`, which builds
  its sets from the registry groups, so a new environment appears in its group's
  mosaic once it has a clip under `videos/`.

A new environment also needs a `PHYSICS.md`, and that is asserted too. The
README's claim that every environment carries one is backed by a test.

## Pull requests

Keep the physics and the code in one change: a dynamics edit that moves a
validation number should update `PHYSICS.md` in the same commit. Say in the
description what you measured, not only what you changed.
