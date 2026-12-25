# Distillation: the task card

Frozen as `TargetGym/distillation-v1` on 2026-12-02 at commit `e0e8f9531f` (development stamp distillation-dev9).

distillation-v1 was first frozen on 2026-11-30 on the default tie, 0.001. No release shipped that version, so on 2026-12-01 it was frozen again in place on the task's measured noise floor, 0.00227, and every line was recorded again (owner, 2026-12-01).

## The job

An operator runs a binary splitter, Skogestad's Column A with its drums, for what it sells: both products inside their quality zones, the distillate drawn as close to its spec as the analysers allow, at the least reboiler duty, against steps in the feed's rate and composition.

**The decision.** Every minute the agent sets the reflux, 1.85 to 3.11 kmol/min, and the boilup, 2.18 to 3.83 kmol/min. It reads the two product analysers, the stage-15 tray temperature, its own reflux and boilup, both specs and the metered feed rate; never the column's 39 inner compositions or the feed's composition, which no analyser reads.

## The score

The cost is in kmol of boilup, averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.700 | the design point held in its zones at least boilup |
| `feed_rate_step` | 0.100 | the feed rate steps 20 % up or down, metered |
| `feed_composition_step` | 0.100 | the feed composition steps 0.1, unmeasured |
| `both_steps` | 0.100 | both steps, at independent times, as Fig. 18 runs them |

## Baselines

The reference is the reference ladder's `cascade` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `b97a7e0450` (distillation-dev9). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 40 for a line on every seed (4 scenarios of 10 seeds) and of 1200 for PPO and SAC (30 runs on every seed).

| Baseline | J (kmol of boilup a step) | Saving | Interval | `normal` | `feed_rate_step` | `feed_composition_step` | `both_steps` | Trips |
|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 4.54 | -21.1 % | [-28.0 %, -14.2 %] | -3.2 % | -56.7 % | -61.4 % | -76.4 % | 0 |
| Expert (the frozen reference) | 3.748 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 3.499 | +6.6 % | [+6.6 %, +6.7 %] | +6.6 % | +6.5 % | +6.9 % | +6.7 % | 0 |
| PPO, 30 runs | 6.844 | -82.6 % | [-85.9 %, -78.7 %] | -83.6 % | -85.6 % | -73.3 % | -81.9 % | 0 |
| SAC, 30 runs | 9.406 | -151.0 % | [-165.7 %, -136.0 %] | -149.3 % | -158.9 % | -149.4 % | -157.3 % | 0 |

PPO trained 30 runs of 204,800 steps in 175.5 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 8707.7 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

Where the saving comes from: each cost term's mean a step, in kmol of boilup, each scenario weighted as J weights it (each cost term of the env's reward over the recorded runs: the expert's priced reference rows and the MPC line's 40 saved record episodes, seeds 200 to 209, run at commit 8a6589d5 and assembled at b97a7e04 on the machine that recorded the MPC line). Each column sums to its line's recorded J, to within 0.5 %.

| Term | Expert (the frozen reference) | MPC on the observation | Share of the saving |
|---|---|---|---|
| Boilup | 3.206 | 3.116 | +36.1 % |
| Distillate give-away past its spec | 0.1579 | 0.009963 | +59.4 % |
| Light key lost in the bottoms | 0.3845 | 0.3726 | +4.8 % |
| Distillate under spec, downgraded | 0 | 0.000505 | -0.2 % |
| Bottoms over spec, reprocessed | 0 | 2.4e-05 | -0.0 % |
| Total | 3.748 | 3.499 | +100.0 % |

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `recovery_price` | 100 | kmol of boilup a kmol | a kmol sold at the bottoms' price instead of the distillate's, the light key the bottoms carry away and the distillate's give-away past its spec, against the boilup that buys it back | Column A at distillate 2 $/mol, bottoms 1 $/mol and boilup about 0.01 $/mol for hydrocarbons: (2 - 1) / 0.01 (Jacobsen and Skogestad, Ind. Eng. Chem. Res. 51, 2012, Table 1, p. 2965; give-away as White, CEP March 2012, pp. 36-37) |
| `downgrade_price` | 8.4507 | kmol of boilup a kmol | a kmol of distillate under its spec, sold a grade down, against the purity that keeps it on spec | US contract propylene, polymer grade 35.50 and chemical grade 34.00 cents/lb in August and September 2025 (Argus Propylene, 3 October 2025, p. 2): 1.5 / 35.5 of the distillate's 2 $/mol, at 0.01 $/mol of boilup |
| `reprocess_price` | 3.206 | kmol of boilup a kmol | a kmol of bottoms over their spec, run through the column again at the nominal V/F: a binding product spec (Skogestad's Column A, Table 1) that the recorded expert never leaves and the MPC only briefly, charged 0.00002 kmol of boilup a step, so it trades almost nothing against another goal | ours, not sourced |

2 of 3 prices have a published source.
The rest stay unsourced (owner, picker 2026-11-29: the bottoms' second pass kept as a binding product spec).

## What it does not model

- A price for off-spec bottoms. The bottoms' spec is held as a product spec, charged a second pass at the nominal V/F; the recorded expert never goes off spec on the bottoms and the MPC only briefly, charged 0.00002 kmol of boilup a step, so the charge hardly trades one goal against another (owner, picker 2026-11-29).
- A charge at the window's end. With the state known, the plan draws about 1.4 kmol of purity down in the last 50 min, about 0.1 % of the score; the observation has no clock.
- Flooding, the column's hydraulic limit, which has no sourced kind; the feed's enthalpy, its pressure and the drums' level loops, held at their design.
- The shared estimator's two faults, worked around in this task's oracle until the reactor's record is frozen: it names no stage by a negative index, and it steps each minute on the minute before's metered feed, which biased the belief about 1e-4 for 100 min after a rate step.

## Hidden plants and certified values

- **Hidden plants.** [The distillation catalogue](../transfer/distillation.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("distillation", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("distillation", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/distillation-v1")
```
