# Roadmap and known gaps

What is open, in the order the work is likely to land, and the gaps the suite
records rather than hides. The
[CHANGELOG](https://github.com/YannBerthelot/TargetGym/blob/main/CHANGELOG.md)
says what each release changed, the
[release plan](https://github.com/YannBerthelot/TargetGym/blob/main/docs/proposals/release-plan-to-1.0.md)
says what each release before 1.0 is for, and [Known limits](known-limits.md)
says what a 0.9.0 number cannot tell you.

**Where 0.9.0 stands.** Eleven tasks are scored. Each scored task is frozen
with a reference, baselines, a certified evaluator and a transfer record. The
other fifteen run the same way and are not scored yet.

## Left from the 0.9.0 plan

* [ ] **The room split** into what control can win and what information is
      worth. The split needs the full-state oracle's rows recorded on the
      current task versions.
* [ ] **The preliminary RL slice** at budgets up to 1e7 steps. The cards' PPO
      and SAC lines are about 200,000 steps each today.
* [ ] **A training wrapper that handles trips,** and a training recipe per
      task.
* [ ] **Sensitivity tables** from the family sweep.

## RL baselines

* [ ] **The full grid of the [RL protocol](rl-protocol.md).** Each scored
      task's card records PPO and SAC, 30 runs each with one set of
      hyperparameters; the grid adds the rest. Results go to
      `src/target_gym/data/rl_results.json` through
      `target_gym.rl_results.record_result`, under a fingerprint of the
      environment, so a result recorded before a reward or dynamics change is
      refused rather than quoted. Training runs outside this package
      ([rl-baselines.md](rl-baselines.md)).

      The grid runs last, after the tasks are frozen: a training run is the
      most expensive record the project makes and the easiest to invalidate.
      The compute plan is the TPU Research Cloud. The program grants Cloud TPUs
      for published research. The TPUs are free; boot disks, a storage bucket and
      egress are not, so the budget is 10 to 50 EUR a month with idle VMs
      deleted.

## Stronger model-based baselines

Scoped in [certainty-equivalence-study.md](certainty-equivalence-study.md).
"RL beats MPC" is a weak claim when the MPC plans on the mean disturbance. A
scenario MPC splits the gap into the value of accounting for uncertainty and
what is left for learning, and an oracle MPC given the disturbance in advance
gives the ceiling. The plants draw noise as `fold_in(key, state.time)`, so a
realisation is a pure function of key and time. The oracle arm is therefore
cheap on the JAX planners.

* [ ] **Distributional metrics:** violation rate and quantiles. The mean is
      where planning on the mean looks fine, and nothing reports a tail yet.
      Ten seeds is also thin for a tail.
* [ ] **An oracle arm on `SamplingMPC`,** passing the evaluation key through
      `experts.mpc.plan_params`. The arm's results must never reach
      `src/target_gym/data/baseline_returns.json`.
* [ ] **A scenario arm on `SamplingMPC`:** a vmap over K disturbance keys,
      then a choice between averaging the objective and a risk measure.
* [ ] **An asymmetric reward variant,** if the effect of an asymmetric cost is
      to be isolated. Every reward here is symmetric in the error. The cement
      kiln's free lime is the candidate: high lime is a quality rejection, low
      lime only wastes fuel. The variant needs a PHYSICS.md justification, a
      version bump and a re-record.
* [ ] **A check on the reactor's stochastic demand.** The demand is a drifting
      setpoint, not a zero-mean disturbance, so `disturbance_fields` rightly
      leaves the demand out, and nothing asserts the process yet.
* [ ] **An observation-augmentation wrapper,** if the action-queue hypothesis
      is to be tested. No observation carries past actions, against transport
      delays of up to 25 minutes on the kiln.

## Realism

* [ ] **Spatially varying wind** on the aircraft: microbursts and fields varying
      with position, not only with altitude.
* [ ] **Random orientations** on the circle and heading tasks.
* [ ] **Cullet ratio on the glass furnace** (deviation D4 in the furnace's PHYSICS.md).
      Cullet melts with about 2.5 % less energy per 10 % of the charge, and
      real plants see the ratio move by tens of percent. The ratio is a gain
      disturbance, the first in the suite: integral action cancels a load but
      not a gain error.
* [ ] **Transport delay on the aircraft, if warranted.** Throttle and elevator
      have first-order lags and no dead time, and a real turbofan's 5 to 8 s
      spool-up is flattered by a single lag. The aircraft is a fast plant
      given a slow task, so bandwidth may not bind. Measure before changing
      anything.
* [ ] **A measurable reason for the glass furnace's episode length.** The
      1600 steps rest on a crown response of 132 steps that the current
      physics no longer has: the open-loop step response does not settle on
      this timescale. Candidates are a number of setpoint segments, the
      reversal period, or a settling criterion measured on the closed loop.
      The recorded return stands, since the episode is a fixed 1600 steps
      either way.

## Tooling

* [ ] **Fingerprints scoped to the code a task reaches.** Each task's oracle
      and expert now live in the task's package, and each record part has a
      separate fingerprint. The shared cores, `experts/pid.py` and
      `experts/mpc.py`, are still hashed whole, so a change there marks every
      task's part stale. The fix is to hash only the definitions a task's
      controllers reach, transitively, plus module-level constants. A
      refactor proven identical can already keep the task's stamps
      ([task protocol](task-protocol.md), "Re-stamping a refactor in place").
* [ ] **Deviations backed by tests.** Each validation row names the test that
      asserts the row; deviations name nothing, and deviations are what
      drifted. Each ⚠️ or ❌ deviation should cite a test showing that the
      limitation still exists, so that a fix breaks the test. There are about
      sixty deviations across the contracts.
* [ ] **MPC error bands derived, not chosen.** Each MPC objective divides the
      tracking error by a band chosen per plant. Measured against the error
      the PID holds, the bands range from 0.1x (cement kiln) to 45x (glass
      furnace); only the reactor's band fits the reactor's loop. The band could instead be
      the error at which the log reward's tracking term halves, a function of
      `precision_floor` and the envelope, both already declared. The battery
      and the turbine first need the tracked error taken from the state, in
      physical units.

## Known gaps

* **Plane Patrol expert quality.** Both patrol variants ship a PID that
  completes about half of the evaluation seeds. Once the follower overshoots
  ahead of the slot while chasing a steeply descending lead, pursuit guidance
  commands a turn the bank loop cannot make, and the bank rings between the bank
  limits. No lateral gain clears the oscillation, so the guidance law needs
  energy management rather than more tuning.
* **The four-tank zero is fixed.** The real apparatus lets you move the
  multivariable zero across the imaginary axis by turning two valves. Here
  `gamma1` and `gamma2` are constants, so only the non-minimum-phase
  configuration is available.
* **CSTR target margin.** The bottom of the sampled setpoint band needs the
  coolant within a fraction of a kelvin of the coolant's limit: reachable, with almost no
  authority left for disturbance rejection.
