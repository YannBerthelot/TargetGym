# First-order system — model, provenance and validation

A **single first-order lag**. This is the only environment in the suite that is
not a physical plant, and the contract exists mostly to say so plainly.

Contract for `target_gym.pc_gym.first_order`. Method:
`docs/PHYSICS_METHODOLOGY.md`.

Status: ✅ validated · ⚠️ defensible but approximate · ❌ known deviation

---

## 1. Model and provenance

```
τ · dx/dt = K·u − x
```

**Provenance: adapted from [PC-gym](https://github.com/MaximilianB2/pc-gym).**

There is no physics to source here and nothing to derive. `K` and `τ` are not
measurements of anything — they are the two numbers that define a first-order
lag, and they were chosen for convenient dynamics rather than fitted to a
process. Every other `PHYSICS.md` in this repository validates a model against
published behaviour; this one validates that the analytic solution of a lag is
what the integrator produces, and is otherwise a statement of scope.

That is the honest framing, and it is worth stating because the environment
looks like the others in the registry, ships the same baselines, and appears in
the same gallery. It is a **conformance and sanity-check fixture**: if an
algorithm cannot solve this, the problem is the algorithm.

---

## 2. Validation targets

Everything here is checked against the closed-form solution
`x(t) = K·u·(1 − e^{−t/τ})`, not against a reference process.

| Quantity | Target | Model | |
|---|---|---|---|
| Step response reaches 63.2 % of final at t = τ | analytic | matches | ✅ |
| Settles to `K·u` | analytic | matches | ✅ |
| Time-constant resolution | ≥ 5 steps per τ | **10 steps** | ✅ |
| Episode covers settling | ≥ 4 τ | **150 steps = 15 τ** | ✅ |
| Every target reachable | required | `u = x/K` needs 0.5–1.5 of ±2.0 | ✅ |
| No overshoot from a step | first order cannot overshoot | none | ✅ |
| Monotone step response | required | yes | ✅ |

The reachability check is the one that earns its place: it is the same check
that the four-tank environment failed, and it costs nothing to assert here.

---

## 3. Parameter table

| Symbol | Value | Unit | Source | |
|---|---|---|---|---|
| `K` | 1.0 | – | PC-gym; a convenient gain, not a measurement | ⚠️ |
| `tau` | 0.5 | s | PC-gym; likewise | ⚠️ |
| `u_min`, `u_max` | −2.0, 2.0 | – | THIS REPO | ✅ |
| `x_min`, `x_max` | −3.0, 3.0 | – | THIS REPO | ✅ |
| `target_x_range` | (0.5, 1.5) | – | THIS REPO; reachable with 25 % input margin | ✅ |
| `delta_t` | 0.05 | s | 10 steps per time constant | ✅ |

---

## 4. Task design

### Task: `first_order`

Drive a single first-order lag to a target drawn at reset. It is the suite's
sanity check, not a physical plant: linear, fully observed, with no disturbance
and no way to trip, so it is the place to check a new algorithm or wrapper
against a known answer before moving on.

| obs | meaning |
|---|---|
| 0 | `x`, the system's output |
| 1 | target `x` |

**Reward** — the floor-normalised cost described in *Reward (version 2)*
below.

There is no disturbance, nothing hidden, and no irrecoverable state. The
terminal guard on `|x| > 3` is unreachable: `x` is first-order toward `K·u`,
which the action bounds cap at ±2, from a start inside ±0.5. This environment
cannot end early, so its `mpc_terminated_early` is always 0.

**The oracle.** The MPC slot is a problem definition, not a tuned
controller (docs/proposals/oracle-audit.md): the shared solver's oracle
(`target_gym.oracles`). Once every step (Cooper's sample time from the
horizon protocol, `data/oracle_horizons/first_order.json`), it plans P = 62
moves from the true state, fewer near the episode's end, and applies the
first. The plan maximises the episode reward over the horizon on the
environment's own dynamics. The input's clip is replaced by a bound on the
move, and the tracking term is written as (e / e_floor)^2, the reward itself
since e_tol is 0 and p is 2. The `|x| < 3` band is a hard limit on every
planned state, elastic at the trip cost per unit, and never binds. IPOPT's
algorithm solves it with exact Hessians to a scaled KKT error of 1e-8, or
stops at 150 iterations. A cold start puts every planned state at the
measured one and holds the input the reset records, a
later solve starts from the last plan shifted one step, and a warm solve that fails or hits the cap is solved again cold,
and one that still fails applies the last plan's next move. Every solve's certificate (KKT error,
iterations, violation, and the plan replayed on `step_env`) is summed into
the record.

The environment exists so that a new algorithm, wrapper or integration method
can be checked against something with a known answer before being pointed at a
kiln.

### The stream (docs/proposals/long-strata.md, S1)

A window starts off target and draws the target once. As a continuing plant
(`target_gym.stream`) the lag starts on its target (`start_on_target` 1), a
trip's restart puts it back on the target it is held to then (`restart_plant`),
and the target changes as events (`start_event`), each a fresh draw over
`target_x_range`. `scenarios.py` declares the one scenario, the window as scored
(weight 1), only to carry the rate: one change per 7.5 s window on average (480
an hour), ours, since this abstract plant has no plant hours. In a window
nothing changes and a scored window is bit-identical.

---

## 5. Known deviations

**❌ D1 — this is not a physical model.** No conservation law, no sourced
parameter, no regime of validity. Nothing about it should be read as evidence
that an algorithm will work on a real process.

**⚠️ D2 — nothing is hidden and nothing is stochastic.** Fully observed,
deterministic given the sampled setpoint, and linear. It shares none of the
properties — partial observability, irrecoverable states, non-minimum phase,
transport delay — that the rest of the suite exists to pose.

### Transfer track: parked, reason (a) (owner, 2026-12-07)

The lens program gives each task a hidden plant and a certified value, or parks
it. The owner parked first_order under reason (a), "Park under (a)": the job is
synthetic, so no sourced error belongs to it as a plant.

The probe that decided it (2026-12-07) stepped the shipped expert by hand, since
first_order has no frozen reference and never gets one. It ran 256 episodes on
paired keys against 8 plants per split at levels 1 to 3, with the two generic
classes that have a published spec:

- a transmitter bias at Rosemount 3051C's 0.04, 0.14 and 0.2 % of span;
- a valve dead band at 1, 5 and 8 % of the action's span, test only.

x has no unit and no instrument, so the transmitter needs a span the task does
not have. On the target range (1) the bias moves the expert's cost by +0.001 to
+0.006 % at the median dev plant; on the guard range (6), by +0.008 to +0.047 %.
The figure is set by the span chosen, by about 7 times. The dead band moves it by
+0.7, +3.4 and +5.6 % at levels 1 to 3 whatever the span, but it presumes a
valve, and D1 says the lag models none. No plant tripped.

What would un-park it: a physical plant behind the lag, with units, an
instrument range and an actuator, and a frozen reference. The owner has ruled out
the reference: first_order is `tests/test_reference.py`'s example of a task
with none.

---

## 6. Expert

A PI controller tuned by SIMC (Skogestad and Grimholt, "The SIMC method for
smooth PID controller tuning", 2012), the rule this textbook plant is taught
with. `scripts/tune_process_experts.py --envs first_order` derives the gains
and stores them in `src/target_gym/data/pid_gains.json`; the factory is
`make_first_order_pid_controller`.

- **Step test.** One run per training seed (100 to 109): in manual at the
  target, a baseline, then 0.1 in the raw action. The fit is k = 2.0 per unit raw
  action, tau1 = 0.50 s and no delay (measured). The band is 0.0067 and the step
  moves it 30 times. The 0.05 s sample adds half a step, theta = 0.025 s.
- **Settings.** SIMC with tau_c = theta, then N5 to N7 of
  `docs/proposals/expert-protocols-noise.md` on a dead band of 1 % of span. The
  filter reaches its cap, 0.02 s, so Kp = 2.77, Ki = 7.70 /s at level 1, and 4.99
  and 1.63 at levels 0.5 and 2.
- **Held-out check** (seeds 200 to 209). It holds 0.013 per step against a ceiling
  of 1 and never trips (`tests/pc_gym/test_expert_specs.py`).
- **Episode.** 150 steps (100 in v2), twice the 63 steps the PI takes to come
  within twice the level it holds.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `first_order` | 150 | 0.05 | 8 s | 1 in [-1, 1] | 2 | 5 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Reward (version 2)

`compute_reward = -(tracking + failure)`, see docs/reward-shaping.md.

| parameter | value | source |
| --- | --- | --- |
| `e_floor` | 6e-3 | documented minimum: a thousandth of the span. The test configuration has no disturbance and a fixed target, so the achievable hold error is zero -- the shipped MPC holds 0.0 after settling (`scripts/measure_hold.py`, 300 hold steps after a 30-step burn-in; PID 2e-6). |
| `e_tol` | 0 | no specification band on a generic plant |
| `tracking_exponent` | 2 | quadratic |
| `failure_cost` | 2e6 | twice the span's cost, (6 / 6e-3)^2 |
| `restart_steps` | 100 (5 s) | restart time priced into a trip, `restart_steps x failure_cost` (a generic loop's reset; provisional); where a plant engineer would get it: the plant's restart procedure |

`rho_floor_tracking` is the oracle's best hold for tracking -- the lowest per-seed
hold cost the reference controller demonstrated, in the reward's units, which
is 1 per term where the floor is that hold and less where the floor is clamped
at the instrument resolution -- and `rho_floor` the same with consumption
charged in full; `floor_is_documented_minimum` records whether `e_floor` is a
measured/certified floor or a resolution used as a scale, and where it is a
resolution on a deterministic plant both references are 0, since exact hold is
achievable there and the resolution only sets the unit;
`failure_cost` is the per-step cost of a tripped plant, above the largest tracking
cost the envelope can produce, and `restart_steps` the time a restart would take,
so a trip costs `restart_steps x failure_cost` (`reward.trip_cost`). A trip never
ends the window (`base.failure_kernel`): the step that leaves the envelope is
charged the trip cost, with tracking and running cost zeroed, and the plant
restarts at once as `reset_env` would, on the same clock. `terminated` stays
false unless `continuing = False`, which ends the episode on that step instead; `info["tripped"]` marks the event for the evaluator. `reward_version = 1` reconstructs the
capped log-scaled reward of the previous version (`precision_floor` and the
old weights are read only by it).

## Readings

This plant is an abstract lag, so **it has no real instrument**. Its one reading
is a convention, not a measurement (`docs/proposals/measurement-noise.md`).
`sensor_noise_scale = 0` gives the noise-free task. The setpoint stays exact.

| reading | sigma | step | instrument | status | source |
| --- | --- | --- | --- | --- | --- |
| `x` | 1.1e-3 | none | None: a smart transmitter's class, by analogy | Confirmed, as an analogy | [EJA530E](https://web-material3.yokogawa.com/GS01C31F01-01EN.pdf) |

The figure applies the transmitter's ±0.055 % of span, a 3-sigma conformance
figure, to the 6-unit span: 6 × 0.00055 / 3 = 1.1e-3. The proposal marks it
Confirmed because the transmitter's number holds, not because anything measures
this plant.

The expert reads these readings, and so does every tuner. The oracle plans and
acts on the true state, so it stays a full-state bound. `reward`, trips and the
score read the true state. `info["measured_reward"]` is the same cost on the
readings, with any trip taken from the true state, and a learner can train on
it.

A plant resting exactly on target pays 0.034 per step in measured reward,
`(1.1e-3 / 6e-3)^2`.

## Written exception to check 2

The credibility check on a sourced real figure has nothing to read here. The owner
accepted a class exception on 2026-11-06: no published figure could be found or opened
after two searches with a re-fetch check. The plan in docs/proposals/industrial-fixes.md
says what was tried.
