# Overhead crane: physics model, provenance and validation

Reference plant: the **30-ton bridge crane at Logan Aluminum** that Sorensen,
Fisch, Dickerson, Singhose and Glauser identified and fitted with anti-sway
control (IFAC World Congress 2008, [S08] in [REALITY.md](REALITY.md)). One
horizontal axis, the trolley's, with the rope length fixed during travel.

Contract for `target_gym.overhead_crane`. Method: `docs/PHYSICS_METHODOLOGY.md`.

## Status: scored, joined 2026-12-08

The owner picked the crane's build on 2026-12-08 from the sim-to-real specs
(`docs/proposals/new-tasks-specs.md`, page 5) and, after the room probe, its
three open choices: the expert is S08's published architecture, the shaped move
with the camera's swing damping; the off-centre pick weighs 0.1; and every
unsourced figure below is accepted as ours, listed on the card. It joined the
scored suite on its build branch, where its v1 record runs; its freeze lands
after the 0.8.0 tag.

## 1. Model

States: the trolley's position `x` and speed `v`, the drive's acceleration `a`,
the rope's angle `theta` from the vertical and its rate `omega`. The rope length
`L` and the set-down spot `target` are drawn at the reset and held.

**The drive** [S08, Fig. 3]. The operator's (or the agent's) speed reference
passes a saturator at 0.75 m/s and a rate limiter of slope 0.63 m/s^2, then a
heavily damped second-order block, damping 0.75 at 3.7 rad/s, that S08 fitted to
the crane's measured responses:

    v'' = w_d^2 (r - v) - 2 zeta_d w_d v'

The rate limiter is `base.actuate`'s `actuator_rate`, a share of the raw
action's span of 2 per second: 0.63 / (2 x 0.75) = 0.42. Within a decision the
reference ramps linearly from its last value to the new one, as the drive's ramp
generator moves it.

**The load**, a point mass on a rigid rope from the trolley:

    theta'' = -(g / L) sin theta - (a / L) cos theta - 2 zeta w_n theta'

with `w_n = sqrt(g / L)` and the hook's swing damping `zeta = 0.01` [S08]. RK4
at five substeps of 10 ms inside each 50 ms decision.

**Checks** (`tests/overhead_crane/test_overhead_crane_env.py`): a small swing
held still has the pendulum's period `2 pi sqrt(L / g)` to 0.01 s; with no
damping its energy is conserved to 1e-3 over 60 s; an accelerating trolley
leaves the load behind, within `2 a_max / g`.

## 2. Parameters

| field | value | source |
|---|---|---|
| `delta_t` | 0.05 s | ours |
| `max_steps_in_episode` | 1200 (60 s) | ours, over twice the expert's slowest landing |
| `v_max` | 0.75 m/s | [S08], the programmed top speed |
| `actuator_rate` | 0.42 (0.63 m/s^2) | [S08], the identified rate limiter |
| `drive_freq`, `drive_damping` | 3.7 rad/s, 0.75 | [S08], the identified drive |
| `damping_ratio` | 0.01 | [S08], the hook's swing |
| `rope` | 3 to 10 m | [S08], the cable lengths tested |
| `distance`, `x_start`, `rail` | 2 to 12 m, 1 m, 0 to 16 m | ours |
| `swing` | none; 0.05 to 0.2 m on an off-centre pick | ours |
| `band` | 4 cm | [S05], Hanford's need for remote positioning |
| `speed_band` | 2 cm/s, the trolley's | ours |
| `crane_hour` | $68,080 / 2 080 h | [BLS], the operator's median pay |
| `failure_cost` | 4.5459e-4 $, one step of crane time | [BLS], as `crane_hour` |
| `trip_distance` | 0.5 m, the hook from the trolley | ours |
| `restart_steps` | the window plus 5 min (1200 + 6000) | ours |

The drive's figures come from a 30-ton crane, larger than the 250 to 5 000 kg
Konecranes C-series class the spec first named; the owner accepted them as the
crane's on 2026-12-08.

## 3. Task design

### Task: `overhead_crane`

Move the load across the bay to its set-down spot and hold it there steady, so
the slinger can land it: every 50 ms the agent sets the trolley drive's speed
reference. Every step the load is not landed costs a step of the crane's time,
and a swing past 0.5 m or the end stop trips the move.

| obs | meaning |
|---|---|
| 0 | trolley position from the laser range sensor (m) |
| 1 | the drive's speed (m/s) |
| 2 | rope length from the hoist encoder (m) |
| 3 | rope angle from the sway camera (rad) |
| 4 | the set-down spot (m) |

**Why it is hard.** The load answers the trolley through a lightly damped
pendulum whose period, 3.5 to 6.3 s, is drawn with the rope. Moving fast
swings the load; a swing left at the end costs every step until it decays, and
at a damping of 0.01 it outlasts the window. The drive's ramp and its speed
loop sit between the command and the trolley. The swing's rate and the drive's
acceleration are hidden, and the camera reads the angle with noise.

**Score.** Dollars per move over the fixed 60 s window: every 50 ms step the
load is not landed costs one step of crane time, $68,080 a year over 2 080 hours
[BLS], $4.5459e-4 a step. Landed means the load's whole swing lies within 4 cm
of the spot [S05]: the trolley's offset plus the hook's swing amplitude,
`L sqrt(sin^2 theta + (cos theta omega / w_n)^2)` on the small swing's ellipse,
at most 4 cm, with the trolley under 2 cm/s (ours). A trip, the hook more than
0.5 m from the trolley or the trolley past an end stop, ends the move and
charges the rest of the window plus a 5 min recovery (ours), so tripping never
pays. The move then starts again from `x_start` to the same spot on the same
rope, the outside world a restart carries, with its pick drawn afresh. A load
still swinging at the window's end has paid every step it was out of the band,
so nothing at the end can be gamed.

**Scenarios** (`scenarios.py`, all ours): `long_move`, a 3 to 5 m rope over a
6 to 12 m move; `short_move`, a 6 to 10 m rope over 2 to 5 m; and `off_centre`,
any rope and move with the load already swinging 0.05 to 0.2 m from an
off-centre pick. Weights 0.45, 0.45 and 0.1 (owner, 2026-12-08). A 0.3 m start
tripped the shipped expert once in 4 096 episodes, at a 10 m rope (peak 0.498 m
of the 0.5 m trip), so the draw stops at 0.2 m.

## 4. Baselines

**The expert** (`experts.py`, `make_overhead_crane_expert`), S08's anti-sway
and positioning architecture as a written recipe:

1. a trapezoidal speed plan at 90 % of the top speed (ours) and 75 % of the
   drive's ramp, as Siemens sets a sway-controlled trolley ([SIE], P6);
2. a ZVD input shaper at the measured rope's period (Robertson, ACC 2008:
   residual sway under 5 % for frequency errors to 0.28);
3. a P loop on the trolley's position at a quarter of the speed loop's
   frequency (ours, the common cascade rule);
4. the camera's hook offset `L theta` fed back to the speed command, damping
   the swing at a ratio of 0.25 (ours, read off S08's Fig. 13, a swing damped
   in about two periods), the shaper then built for that damped mode.

**The MPC** (`oracle.py`) plans on the true model on the shared solver, the
landed indicator replaced by a surrogate the replay leaves out (the trolley's
distance, the swing's squared amplitude and the trolley's speed, each priced a
step of crane time per band). `observation_only_mpc` feeds it the shared
estimator's belief from the laser, the drive's speed and the camera.

**Probe** (2026-12-08, design plant with noise, seeds 200 to 203 paired with the
expert on the same seeds): the observation-only MPC saves 23.3 % [21.1, 25.5] on
long moves, 17.7 % [6.2, 29.1] on short ones and 21.0 % [12.0, 29.9] on
off-centre picks over the shipped expert, 21.0 % [16, 26] weighted. The v1
record gives the published figures.

## 5. Known deviations

- **D1, the payload on its rigging.** The model hangs the load at the rope's
  end. A real hook block carries the payload on slings below it, a double
  pendulum whose second mode a shaper at the rope's period does not target
  ([P229]). Held in `transfer/hidden/overhead_crane.py` (`RiggedCrane`), a
  test-only class of the hidden plants; at no rigging it is this model bit for
  bit.
- **D2, the drive's reversal switch.** S08's drive sends zero while a command
  reverses the travel above 0.038 m/s. Left out of the model and of the
  catalogue: its effect grows as the threshold shrinks.
- **D3, the sway measurement's delay.** The camera's angle is read with no
  delay here; S08's camera images every 70 ms, and Siemens gives 50 to 200 ms
  between set point and measured value [SIE]. The catalogue draws it as a delay
  on observation 3.
- **D4, hoisting and rope stretch.** The rope is fixed during travel; no
  scenario hoists.
- **D5, one axis.** The bridge's own travel and the trolley's skew are left
  out.

## Readings

The observation reports the trolley, the drive, the hoist and the sway camera
through their instruments (`docs/proposals/measurement-noise.md`); the target
is exact. `sensor_noise_scale = 0` gives the noise-free task, rounding
included.

| reading | sigma | step | instrument | source |
| --- | --- | --- | --- | --- |
| `x` | | 1.2 cm | Banner LT3 laser range sensor | [S08] |
| `v` | 0.002 m/s | | the drive's speed | ours |
| `L` | | 1 cm | the hoist's encoder | ours |
| `theta` | 0.001 rad | | the sway camera | ours |

## Unsourced, accepted by the owner on 2026-12-08

"Accept all, noted": the 50 ms decision; the landed rule's 2 cm/s trolley
speed; the 0.5 m trip and the 5 min recovery; the off-centre swing of 0.05 to
0.2 m and its 0.1 weight; the rail, the start point and the scenarios' moves and
ropes within S08's 3 to 10 m; the camera's angle noise and its latency, the
drive's speed noise and the hoist encoder's step; the expert's 90 % speed
margin, its position gain at a quarter of the speed loop's frequency and its
0.25 swing damping ratio; and the 30-ton crane's drive figures for a crane of
this class.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `overhead_crane` | 1200 | 0.05 | 60 s | 1 in [-1, 1] | 5 | 10 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->
