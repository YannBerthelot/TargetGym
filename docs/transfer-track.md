# Transfer track

A controller is designed on a model and then runs on a plant that differs from
it. Transmitters read a little high, valves stick, a heat-transfer coefficient
is not the textbook's, a reading arrives late. The transfer track measures how
much of a policy's performance survives that. You design on the simulator
`tg.make` gives you, the **design model**, and are scored, without retraining,
on **hidden plants** that differ from it the way real plants of the family
differ from their models.

It runs on the six scored tasks: `hvac`, `cstr`, `reactor`, `wind_turbine`,
`distillation` and `plane`. Each value on it is a [certified value](certified-evaluation.md),
with its standard error. Tasks under review get hidden plants too, so a policy
can be checked on them before they are scored:
`plane_energy` and `plane_sine`.

## Scoring a policy on hidden plants

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified, transfer

policy = tg.make_reference("cstr")          # your policy goes here
plant_id = transfer.list_plants("cstr", split="dev", level=1)[0]
hidden = transfer.plant(plant_id)
gap = certified.gap("cstr", policy, hidden, "normal", episodes=16, method="mc")
print(f"cost on the plant less on the model: {gap.mean:+.4f} +- {gap.se:.4f}")
```

`certified.gap` runs each episode on the plant and on the design model with the
same random numbers, so the difference is measured far more precisely than
either value alone. A positive gap is cost the model error added.

To score a policy over a whole split, use `transfer.evaluate`:

```python
# doc: skip -- runs eight plants, minutes on a laptop
report = transfer.evaluate("cstr", policy, split="test", level=2)
report["median"], report["worst"]     # the policy's value: median plant, worst decile
report["gap_median"], report["saving"]
```

Per plant, it gives your policy's value, its gap to the design model and its
saving over the reference controller on the same plant. Over the plants, it
gives the median, the worst decile, the mean trip rate, and the saving on the
summed values with its interval. Use `dev` plants to develop, and report
`test` plants.

## The plants

- **Levels.** Level `L`, 0 to 3, scales every error. Level 0 is the design
  model exactly; level 3 is the full sourced range. Report a curve over levels
  1 to 3 rather than one level.
- **Splits.** Each split holds eight plants per level, drawn from its seed:
  `dev` from 20261202, `test` from 1485577074. `test` also holds at least one
  kind of error `dev` lacks, so tuning to the `dev` plants does not carry over
  for free. On the reactor that class is the boration valve's dead band (1, 5
  and 8 % of span, sourced), so its test plants cost much more than its dev
  plants: the reference's median gap is +77 % at level 3, and +360 % on the
  worst plant. That is by design, an error class held out from `dev`.
- **The test plants are public, and held out by convention.** Both seeds are
  in the package, so anyone can rebuild every plant: that is what makes a
  result reproducible. They are not a secret. Tune and choose on `dev` only,
  report `test` once, and never let a policy read a plant's parameters.
- **What differs.** Each task's catalogue (`transfer.catalogue(task)`) lists its
  errors, each with its magnitude per level and its source:
  - instrument and actuator errors: transmitter bias, drift, extra noise and
    delay; valve dead band, lag and rate limit;
  - parameter spreads: numbers the model fixes but real plants spread over
    a published range;
  - one or two documented deviations: physics the design model leaves out on
    purpose (its `PHYSICS.md` says which), present in the hidden plant.
    plane's, the drag rise high in the envelope, is named on its card and
    left out of its plants (owner, 2026-12-07); its plants read the bands on
    the instruments instead.

  The tables are on each task's page: [hvac](transfer/hvac.md),
  [cstr](transfer/cstr.md), [reactor](transfer/reactor.md),
  [wind_turbine](transfer/wind_turbine.md),
  [distillation](transfer/distillation.md), [plane](transfer/plane.md),
  [plane_energy](transfer/plane_energy.md) and [plane_sine](transfer/plane_sine.md).
- **Same job.** A hidden plant keeps the task's observation and action spaces,
  its scenarios and its score. Only the plant changes.
- **wind_turbine's record is on its seed set.** Its design and plant values
  are on the task's 60 scoring seeds (10 per scenario), exact for those
  episodes, so `se` is 0 and the record keeps each value's `sample_se`. Each
  gap is paired with the design on the same seeds, which is why a gap's
  `sample_se` is about 0.3 to 1 % of the design value while a value's is 6 %.
- **plane's record is on `rqmc`.** The evaluator picks `rqmc+anti` for most
  of plane's scenarios, but plant and design episodes are paired through
  `certified.sample`, which does not run the "+" methods yet.

## What it cannot tell you

- **Zero shot only.** 0.8.0 scores a policy as designed. Real commissioning
  also tunes on the plant, from logged data or a few hours of tests. Those
  tracks come in a later version.
- **These errors, not every error.** A catalogue holds the errors its sources
  support. A policy that survives them may still fail on an error no catalogue
  lists.
