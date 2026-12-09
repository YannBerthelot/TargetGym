# 0.8.0: certified values and hidden plants on the five scored tasks

The owner, 2026-12-02: "Let's prepare 0.8 with the evaluator and sim-to-real, so
all 5 MVP plants requires all those elements." The five are `hvac`, `cstr`,
`reactor`, `wind_turbine` and `distillation`. This page is the contract the
build sessions share. It follows the hidden-plants handover (2026-11-30), cut to
the owner's picks of 2026-12-02:

| Question | Pick |
|---|---|
| Model errors in the hidden plants | Generic instrument and actuator errors, each task's sourced parameter spreads, and one or two documented deviations per task |
| Tracks | Zero-shot only. Historian and commissioning come later |
| Lines recorded on hidden plants | The reference, the expert where it differs, and the null policies, each with a certified value. MPC, PPO and SAC: not measured |
| Build | Parallel sessions, one per package below |

## 1. What a user gets

- **A ground-truth value for any policy.** `target_gym.certified.value(task,
  policy)` returns V, the expectation of what `tg.score` averages over seeds,
  per scenario and weighted over the suite, with a standard error. It uses the
  method the certified-evaluation study found for the task (branch
  `study/certified-eval`, `docs/proposals/certified-evaluation.md` there):
  randomised QMC over the reset draws on cstr and the reactor, KL-ordered weather
  on hvac, plain Monte Carlo on distillation and on the fixed wind_turbine.
- **Hidden plants.** `target_gym.transfer.make_plant(task, split, index, level)`
  returns `(env, params)` with the task's observation and action spaces and its
  score. The plant differs from the shipped simulator (the design model) in the
  ways real plants of the family differ from their models.
- **The sim-to-real gap with an error bar.** `certified.gap(task, policy, plant)`
  is V on the plant minus V on the design model, on common random numbers, so
  its error bar is far smaller than either value's.

## 2. API (fixed here, so the sessions can build against it)

```python
# doc: skip -- illustrative, names an API sketch with no policy defined
from target_gym import certified, transfer

v = certified.value("cstr", policy)                  # Value(mean, se, episodes, method, scenarios)
v = certified.value("cstr", policy, scenario="feed_build_up", env=env, params=params)
plants = transfer.list_plants("cstr", split="dev", level=1)   # [PlantId(task, split, index, level)]
env, params = transfer.make_plant("cstr", "dev", 0, level=1)
g = certified.gap("cstr", policy, plants[0])         # Value of V(plant) - V(design)
table = transfer.catalogue("cstr")                   # [Entry(name, kind, magnitude by level, source)]
report = transfer.evaluate("cstr", policy, split="dev", level=1)
```

- `policy` takes the forms `tg.score` takes: `policy(obs) -> action`, or an
  object with `reset()` and `step(memory, obs)`.
- `Value.scenarios` maps each scenario to its own `Value`; `mean` and `se` are
  the weighted suite's.
- `transfer.evaluate` returns each plant's certified V and gap, the median and
  the worst decile (CVaR 10 %) over plants, the trip rate, and the saving over
  the reference on the same plants, `1 - V_policy / V_reference`, with its
  interval.

## 3. Hidden plants

- **Level** `L` in 0 to 3 scales every perturbation's magnitude. `L = 0` is the
  design model bit for bit, in both parameter modes (traced and constant).
- **Splits.** `dev` plants come from seed 20261202. `test` plants come from
  1485577074, drawn at random on the owner's pick (2026-12-02), and hold at
  least one perturbation class `dev` lacks. Eight plants a split and level.
  Both seeds are public (owner: "Public, held out by convention"): tune on
  `dev` only, report `test` once.
- **Generic errors** (all five), as pure JAX transforms around `step_env` and
  `get_obs`, with their memory in an extended state: actuator lag, rate limit,
  dead band; sensor bias, slow drift, extra noise, delay. Magnitudes per level
  come from the task's instrument and actuator data where it has them, else
  from a stated rationale, set before any controller runs on them.
- **Parameter spreads.** Each task's `ours.json` ranges that describe the plant
  (not prices or the job's definition, which the score fixes), plus sourced
  spreads of cited physics numbers where the catalogue session finds them.
- **Documented deviations,** one or two per task, as subclasses of the task's
  environment outside its package. Candidates from each `PHYSICS.md`:

| Task | Candidates |
|---|---|
| cstr | the external cooler's transport delay (D1); a fouled jacket UA held per plant |
| distillation | tray temperature moving with column pressure (D1) |
| reactor | the boronmeter's 20 min lag (D7, Areva US 8,489,338) |
| hvac | the slab's radiant share to the surfaces; heat-pump capacity moving with supply and brine temperature |
| wind_turbine | chosen on the wind session's fixed commit, sourced |

- Hidden parameters never appear in the observation (tested).
- **Draws.** A plant's `reset_env` makes exactly the design model's
  `jax.random` draws, in the same order. It keeps its own key in its state,
  `jax.random.fold_in(reset_key, c)`, and draws its own noise in `step_env`
  from that key. The step key reaches the inner env unchanged and may be `None`
  (the reactor's scored stream steps that way). This is what lets the
  evaluator script the reset for RQMC and pair design and plant episodes on
  common random numbers (tested on every plant).
- **Plants run where the design env runs:** in `scorecard.rollouts` and
  `scoring_runs.stream` (each takes `env=`), answering every attribute the
  design env has. `transfer.apply(plant_id, design_params)` layers a plant onto
  any design params: a scenario's, the reference's, the stream's.

## 4. Files, sessions and rules

| Package | Files | Who |
|---|---|---|
| Certified evaluator | `src/target_gym/certified.py`, `tests/certified/` | this session |
| Transfer core | `src/target_gym/transfer/{__init__,perturbations,plants,protocol}.py`, `tests/transfer/` (not `catalogues/`, `hidden/`) | transfer-core session |
| Catalogues | `src/target_gym/transfer/catalogues/<task>.py`, `src/target_gym/transfer/hidden/<task>.py`, their tests | catalogue session |
| Records and docs | `data/transfer/<task>.json`, `docs/transfer-track.md`, `docs/certified-evaluation.md`, each card's catalogue section, the CHANGELOG | this session, once the three merge |

- **Additive only.** Nothing in a task package, `base.py`, `reward.py`, the
  registry or a v1 manifest changes. `scripts/stale_records.py list` stays
  empty and `tests/test_v1_freeze.py` untouched. The new modules are in no
  fingerprint (`provenance._env_sources`); check that this holds.
- **Nothing tuned on results** (charter D1). Magnitudes and their sources go in
  the catalogue table before any controller is evaluated on them.
- **Tests first** (`~/.claude/TESTING.md`). On the Mac only named test files
  with `-n 0`. Anything over about 10 s goes to bob through labd.
- **Gates, reported and never tuned:** on level 1 `dev` plants the reference
  trips on at most 1 seed in 30, and no null policy beats it on the median plant.
- **Branches.** Each session branches from `s2r/integration`, commits locally
  and pushes nothing. This session merges them into `s2r/integration`, and then
  into `release/0.8.0-prep` on the owner's word.
- **wind_turbine** waits for the wind session's fixed and re-frozen commit. Its
  catalogue and records are built on that commit.

## 5. Size budgets

| Piece | Code | Tests |
|---|---|---|
| `certified.py` | 600 lines | 400 |
| Transfer core | 800 lines | 500 |
| One task's catalogue and hidden physics | 250 lines | 150 |
| Each docs page | 2 pages | |

## 6. Release label

All additive and in no fingerprint, so no frozen task moves and nothing breaks.
The CHANGELOG lists both under 0.8.0's "Added". The records in `data/transfer/`
are new files.
