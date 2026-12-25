# distillation to v1

One page against the nine items of the v1 task protocol (`docs/task-protocol.md`),
in the format of `docs/proposals/v1-task-pages.md`, written on 2026-11-28 by the
session that builds the task to v1. distillation replaces one of the two tasks
parked on item 5 (ph_neutralization, compressor_surge). Item 5 is measured first:
if no MPC on the observation beats the expert, the task is parked.

**Job.** An operator holds a binary splitter's two products inside their quality
zones at the least reboiler duty, against feed-rate and feed-composition steps
[D4, p. 5; D1, Fig. 18]. Every minute the agent sets the reflux and the boilup.
The column is Skogestad's Column A (41 stages, alpha 1.5) with D2's drums.

**Score.** kmol of boilup a step, over a fixed 400-minute episode, in four
scenarios (normal 0.7, feed_rate_step, feed_composition_step and both_steps at
0.1 each). On `int/amendment3`: boilup at 1, the light key the bottoms carry away
at 100 kmol a kmol [D8], and off-spec product of either stream at 3.206 kmol a
kmol, a second pass (ours, "no price was found"). Draft PR 228 prices the
distillate's give-away at the light key's price [D8; D10] and sells off-spec
distillate a grade down, 8.45 kmol a kmol [D9]; its off-spec bottoms keep the
second pass.

| Item | Status | Evidence |
|---|---|---|
| 1 | pass | `PHYSICS.md`, `REALITY.md` "The operator's job" [D4] |
| 2 | fail | The unit is real (boilup); the light-key price is sourced [D8]. The off-spec price is ours on int, and on PR 228 for the bottoms (`ours.json`): source it or drop it. End effect: the foresight plan's last 50 min draw purity down, 1.4 kmol on a 400-min episode, about 0.1 % of the score (review, section 3); to re-measure for a policy that cuts boilup at the end. |
| 3 | fail | The ladder's cascade on PR 219's row (SIMC from bump tests, feedforward on the metered feed, the stage-15 tray under the bottoms loop) is the cheapest rung (3.615 against feedforward 3.772, pi 3.923, decoupler 3.838; review, section 4), not frozen: no `data/reference/distillation.json`. The shipped `make_expert` sits on both spec edges and loses to doing nothing (4.920 against 3.706); the card names `tg.make_reference`. |
| 4 | fail | No v1 record. The charter record (2026-11-13) predates PR 219 and has no MPC line (`charter.MPC_NOT_MEASURED`). |
| 5 | n.m. | No observation-only MPC yet: this build's first step. The foresight ceiling: 1.019 [1.012, 1.026] over the reference on int's score, 1.056 [1.054, 1.059] on PR 228's (review, sections 4 and 9.6), on seeds 100 to 109. |
| 6 | pass, one gap | Figure: `test_distillation_reality.py::test_the_slowest_modes_are_the_published_ones` (194 min [D1]) and Fig. 5 and 18's steps. Tripping: nothing trips (the zones are priced, `::test_off_spec_product_is_priced_not_tripped`), so the check is empty, as on hvac. Expert over doing nothing: 3.615 against the hold's 3.706 on int's score, to re-measure on the frozen reference. Determinism, `jit`, `vmap`: `tests/test_env_conformance.py`. |
| 7 | n.m. | The slowest env per step (80 states, 16 RK4 substeps). To time per episode in a vmapped batch. |
| 8 | fail | No card, no Gymnasium ID. |
| 9 | fail | Not frozen. distillation is not in `charter.FLAGSHIP`, so `tg.score` refuses it. |

**Where the room is.** With the true state the planner loses nothing to a feed
step: the foresight plan never leaves a zone (review, section 3). The reference
holds each product inside its spec against analyser scatter (int, rule 22's two
sigmas, 0.0008) or against feed-composition steps it cannot see (PR 228, the
no-exit rule, 0.0021). The feed rate is metered and fed forward; the feed
composition is not measured. So the room an observation-only MPC can keep is the
part of that margin a model and the tray temperature buy back.

**Cheapest path.**
1. Item 5 first: `observation_only_mpc` in `oracle.py`, the shared planner fed the
   shared estimator. Probe it paired against a working freeze of the reference on
   the scoring seeds, on int's score and on PR 228's. The first probe (2026-11-29)
   held each product two of its stated spreads inside the spec, the reference's
   own rule on the belief's spread. That beat the reference on boilup and light
   key in every episode, but lost 7 to 29 off-spec minutes an episode: the score
   charges the whole flow for a breach of any size, and a 2-sigma hedge leaves
   the belief's ordinary excursions outside. The MPC now pays each product's off
   spec at the score's price times the belief's chance of it, and its filter
   steps each minute on the feed the meter reports for that minute (the first
   probe's filter used the minute before's, which biased it about 1e-4 for 100
   min after a rate step).
2. On go: the owner's word on PR 228 and the bottoms' off-spec price. Dropping the
   bottoms' term is not free: the MPC holds the bottoms on its spec (xB 0.0142
   against 0.0143), so without a charge the spec stops binding and the job
   changes. Then the reference frozen on the final tree; `record_v1.py`; the
   card; item 7 timed; distillation into the scored suite; `freeze_v1.py`.
