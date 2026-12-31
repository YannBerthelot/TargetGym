# Distillation: the task card

Frozen as `TargetGym/distillation-v2` on 2026-12-30 at commit `db6b4edf20` (development stamp distillation-dev10).

TargetGym/distillation-v1 was first frozen on 2026-11-30 on the default tie, 0.001. No release shipped that version, so on 2026-12-01 it was frozen again in place on the task's measured noise floor, 0.00227, and every line was recorded again (owner, 2026-12-01).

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

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `7e76274af2` (distillation-dev10). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 3.711. The Trips column counts the episodes in which a line tripped at least once, of 40 for a line on every seed (4 scenarios of 10 seeds), of 16 for MPC on the observation (its 4 seeds) and of 1200 for PPO and SAC (30 runs on every seed).

| Baseline | J (kmol of boilup a step) | Saving | Interval | `normal` | `feed_rate_step` | `feed_composition_step` | `both_steps` | Trips |
|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 4.54 | -21.1 % | [-28.0 %, -14.2 %] | -3.2 % | -56.7 % | -61.4 % | -76.4 % | 0 |
| Expert (the frozen reference) | 3.748 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 3.468 (seeds 200 to 203) | +6.6 % | [+6.5 %, +6.6 %] | +6.6 % | +6.3 % | +6.7 % | +6.5 % | 0 |
| PPO, 30 runs | 7.381 | -96.9 % | [-116.2 %, -76.8 %] | -98.8 % | -91.0 % | -95.6 % | -90.6 % | 0 |
| SAC, 30 runs | 4.623 | -23.3 % | [-34.8 %, -12.9 %] | -22.8 % | -20.2 % | -30.7 % | -22.9 % | 0 |

PPO trained 30 runs of 204,800 steps in 334.4 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -96.9 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 18.1 times as far as the reference and changed direction 1.05 times as often.

SAC trained 30 runs of 204,800 steps in 16853.4 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -23.3 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 29.9 times as far as the reference and changed direction 2.23 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

Where the saving comes from: each cost term's mean a step, in kmol of boilup, each scenario weighted as J weights it (each cost term of the env's reward over the recorded runs: the MPC line's 16 saved record episodes, seeds 200 to 203, run at commit a1190af5, and the reference on the same windows through scorecard.host_episode, on the machine that recorded the MPC line). Each column sums to its line's recorded J, to within 0.5 %. Both columns are on seeds 200 to 203, the ones MPC on the observation ran on.

| Term | Expert (the frozen reference) | MPC on the observation | Share of the saving |
|---|---|---|---|
| Boilup | 3.175 | 3.087 | +36.4 % |
| Distillate give-away past its spec | 0.1553 | 0.01082 | +59.4 % |
| Light key lost in the bottoms | 0.3803 | 0.3701 | +4.2 % |
| Distillate under spec, downgraded | 0 | 0 | +0.0 % |
| Bottoms over spec, reprocessed | 0 | 0 | +0.0 % |
| Total | 3.711 | 3.468 | +100.0 % |

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `recovery_price` | 100 | kmol of boilup a kmol | a kmol sold at the bottoms' price instead of the distillate's, the light key the bottoms carry away and the distillate's give-away past its spec, against the boilup that buys it back | Column A at distillate 2 $/mol, bottoms 1 $/mol and boilup about 0.01 $/mol for hydrocarbons: (2 - 1) / 0.01 (Jacobsen and Skogestad, Ind. Eng. Chem. Res. 51, 2012, Table 1, p. 2965; give-away as White, CEP March 2012, pp. 36-37) |
| `downgrade_price` | 8.4507 | kmol of boilup a kmol | a kmol of distillate under its spec, sold a grade down, against the purity that keeps it on spec | US contract propylene, polymer grade 35.50 and chemical grade 34.00 cents/lb in August and September 2025 (Argus Propylene, 3 October 2025, p. 2): 1.5 / 35.5 of the distillate's 2 $/mol, at 0.01 $/mol of boilup |
| `reprocess_price` | 3.206 | kmol of boilup a kmol | a kmol of bottoms over their spec, run through the column again at the nominal V/F: a binding product spec (Skogestad's Column A, Table 1) that neither the recorded expert nor the MPC leaves on distillation-dev10's record (on TargetGym/distillation-v1's the MPC did briefly, charged 0.00002 kmol of boilup a step), so it trades almost nothing against another goal | ours, not sourced |

2 of 3 prices have a published source.
The rest stay unsourced (owner, picker 2026-11-29: the bottoms' second pass kept as a binding product spec).

## What it does not model

- A price for off-spec bottoms. The bottoms' spec is held as a product spec, charged a second pass at the nominal V/F; neither the recorded expert nor the MPC goes off spec on the bottoms on distillation-dev10's record (on TargetGym/distillation-v1's the MPC did briefly, charged 0.00002 kmol of boilup a step), so the charge hardly trades one goal against another (owner, picker 2026-11-29).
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

env = gymnasium.make("TargetGym/distillation-v2")
```
